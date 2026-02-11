"""Context Forcing pipeline with Slow-Fast Memory for long-context video generation.

Implements the tri-partite KV cache from "Context Forcing: Consistent Autoregressive
Video Generation with Long Context" (arxiv:2602.06028). The memory is partitioned into:

  M = Sink ∪ SlowMemory ∪ FastMemory

- Attention Sink (N_s tokens): Initial tokens preserved for attention stability.
- Slow Memory (N_c tokens): Long-term buffer updated via surprisal-based consolidation.
- Fast Memory (N_l tokens): Rolling FIFO queue for immediate local context.

Surprisal consolidation promotes tokens from Fast Memory to Slow Memory when:
  cos_sim(k_t, k_{t-1}) < tau  (default tau=0.95)

This prioritizes temporal changes over static redundancy, enabling consistent
generation beyond 20 seconds.
"""

import logging
import os
import time
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from scope.core.config import get_model_file_path
from scope.core.pipelines.interface import Pipeline
from scope.core.pipelines.process import postprocess_chunk
from scope.core.pipelines.utils import validate_resolution
from scope.core.pipelines.wan2_1.components import WanDiffusionWrapper, WanTextEncoderWrapper
from scope.core.pipelines.wan2_1.vae import create_vae

from .schema import ContextForcingConfig

if TYPE_CHECKING:
    from scope.core.pipelines.base_schema import BasePipelineConfig

logger = logging.getLogger(__name__)

DEFAULT_DENOISING_STEPS = [1000, 750, 500, 250]
NUM_TRANSFORMER_BLOCKS = 30
NUM_HEADS = 12
HEAD_DIM = 128
CROSS_ATTN_SEQ_LEN = 512
VAE_SPATIAL_DOWNSAMPLE = 8
PATCH_SPATIAL_DOWNSAMPLE = 2
TOTAL_SPATIAL_DOWNSAMPLE = VAE_SPATIAL_DOWNSAMPLE * PATCH_SPATIAL_DOWNSAMPLE


def _import_causal_wan_model():
    sources = [
        "scope.core.pipelines.longlive.modules.causal_model",
        "scope.core.pipelines.streamdiffusionv2.modules.causal_model",
        "scope.core.pipelines.reward_forcing.modules.causal_model",
        "scope.core.pipelines.memflow.modules.causal_model",
        "scope.core.pipelines.krea_realtime_video.modules.causal_model",
    ]
    for module_path in sources:
        try:
            import importlib

            mod = importlib.import_module(module_path)
            return mod.CausalWanModel
        except (ImportError, AttributeError):
            continue
    raise ImportError("Could not import CausalWanModel from any Scope pipeline.")


class SlowFastMemory:
    """Tri-partite KV cache implementing the Slow-Fast Memory architecture.

    Partitions each transformer block's KV cache into three regions:

        [  Sink (N_s)  |  Slow Memory (N_c)  |  Fast Memory (N_l)  ]

    - Sink: First N_s token positions, never evicted.
    - Slow Memory: Up to N_c slots for high-surprisal keyframes.
    - Fast Memory: Rolling FIFO of the N_l most recent frames.

    Bounded positional encoding maps all tokens to positions in [0, N_s+N_c+N_l-1]
    regardless of actual generation step, preventing OOD positional embeddings.
    """

    def __init__(
        self,
        *,
        num_blocks: int,
        num_heads: int,
        head_dim: int,
        frame_seq_length: int,
        sink_size: int = 3,
        slow_memory_size: int = 12,
        fast_memory_size: int = 6,
        consolidation_threshold: float = 0.95,
        consolidation_interval: int = 2,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.frame_seq_length = frame_seq_length

        # Memory partition sizes (in frames)
        self.sink_size = sink_size
        self.slow_memory_size = slow_memory_size
        self.fast_memory_size = fast_memory_size
        self.total_memory_frames = sink_size + slow_memory_size + fast_memory_size

        # Consolidation parameters
        self.tau = consolidation_threshold
        self.consolidation_interval = consolidation_interval

        self.device = device
        self.dtype = dtype

        # Token-level sizes
        self.sink_tokens = sink_size * frame_seq_length
        self.slow_tokens = slow_memory_size * frame_seq_length
        self.fast_tokens = fast_memory_size * frame_seq_length
        self.total_tokens = self.total_memory_frames * frame_seq_length

        # Per-block KV storage
        self.kv_cache: list[dict] = []

        # Track how many frames are actually stored in each partition
        self.sink_fill = 0  # frames in sink (max: sink_size)
        self.slow_fill = 0  # frames in slow memory (max: slow_memory_size)
        self.fast_fill = 0  # frames in fast memory (max: fast_memory_size)

        # Track total frames generated for consolidation interval
        self.frames_generated = 0

        # Store the last key vector per block for surprisal computation.
        # Shape per block: [1, frame_seq_length, num_heads, head_dim]
        self.last_keys: list[torch.Tensor | None] = [None] * num_blocks

        self._allocate()

    def _allocate(self):
        """Allocate KV cache tensors for all transformer blocks."""
        self.kv_cache = []
        for _ in range(self.num_blocks):
            self.kv_cache.append(
                {
                    "k": torch.zeros(
                        [1, self.total_tokens, self.num_heads, self.head_dim],
                        dtype=self.dtype,
                        device=self.device,
                    ),
                    "v": torch.zeros(
                        [1, self.total_tokens, self.num_heads, self.head_dim],
                        dtype=self.dtype,
                        device=self.device,
                    ),
                    # global_end_index / local_end_index used by the underlying
                    # CausalWanModel attention to know how much of the cache is valid.
                    "global_end_index": torch.tensor(
                        [0], dtype=torch.long, device=self.device
                    ),
                    "local_end_index": torch.tensor(
                        [0], dtype=torch.long, device=self.device
                    ),
                }
            )
        self.sink_fill = 0
        self.slow_fill = 0
        self.fast_fill = 0
        self.frames_generated = 0
        self.last_keys = [None] * self.num_blocks

    def reset(self):
        """Reset the memory without reallocating."""
        for cache in self.kv_cache:
            cache["k"].zero_()
            cache["v"].zero_()
            cache["global_end_index"].fill_(0)
            cache["local_end_index"].fill_(0)
        self.sink_fill = 0
        self.slow_fill = 0
        self.fast_fill = 0
        self.frames_generated = 0
        self.last_keys = [None] * self.num_blocks

    @property
    def total_filled_tokens(self) -> int:
        """Total number of valid tokens across all partitions."""
        return (
            self.sink_fill + self.slow_fill + self.fast_fill
        ) * self.frame_seq_length

    def get_current_start(self) -> int:
        """Return the token offset for the next frame to be written.

        Under bounded positional encoding, positions are mapped to
        [0, total_memory_frames - 1]. The current write position depends
        on which partition the next frame lands in.
        """
        return self.total_filled_tokens

    def get_kv_cache_for_inference(self) -> list[dict]:
        """Return the KV cache list in the format expected by CausalWanModel.

        The underlying model reads global_end_index to know how many tokens
        are valid in the cache. We update this to reflect the compacted memory.
        """
        filled = self.total_filled_tokens
        for cache in self.kv_cache:
            cache["global_end_index"].fill_(filled)
            cache["local_end_index"].fill_(filled)
        return self.kv_cache

    def write_frame(self, block_idx: int, k: torch.Tensor, v: torch.Tensor):
        """Write a single frame's KV into the appropriate memory partition.

        This is called by the cache-clean context pass after denoising. The
        frame is first placed into the next available slot following the order:
        Sink → Fast Memory. Consolidation from Fast→Slow happens separately.

        Args:
            block_idx: Transformer block index.
            k: Key tensor [1, frame_seq_length, num_heads, head_dim].
            v: Value tensor [1, frame_seq_length, num_heads, head_dim].
        """
        seq_len = k.shape[1]
        assert seq_len == self.frame_seq_length

        if self.sink_fill < self.sink_size:
            # Still filling the sink
            start = self.sink_fill * self.frame_seq_length
            end = start + seq_len
            self.kv_cache[block_idx]["k"][:, start:end] = k
            self.kv_cache[block_idx]["v"][:, start:end] = v
        else:
            # Write into fast memory (FIFO)
            fast_start_offset = (
                self.sink_size + self.slow_fill
            ) * self.frame_seq_length
            if self.fast_fill < self.fast_memory_size:
                # Still space in fast memory
                start = fast_start_offset + self.fast_fill * self.frame_seq_length
            else:
                # Fast memory is full — shift left by one frame, write at end
                fast_base = fast_start_offset
                fast_end = fast_base + self.fast_tokens
                # Shift all fast memory frames left by one frame
                self.kv_cache[block_idx]["k"][:, fast_base : fast_end - seq_len] = (
                    self.kv_cache[block_idx]["k"][
                        :, fast_base + seq_len : fast_end
                    ].clone()
                )
                self.kv_cache[block_idx]["v"][:, fast_base : fast_end - seq_len] = (
                    self.kv_cache[block_idx]["v"][
                        :, fast_base + seq_len : fast_end
                    ].clone()
                )
                start = fast_end - seq_len

            self.kv_cache[block_idx]["k"][:, start : start + seq_len] = k
            self.kv_cache[block_idx]["v"][:, start : start + seq_len] = v

        # Store last key for surprisal computation
        self.last_keys[block_idx] = k.clone()

    def commit_frame(self):
        """Advance frame counters after all blocks have written for this frame.

        Call this once per frame after write_frame has been called for every
        transformer block.
        """
        if self.sink_fill < self.sink_size:
            self.sink_fill += 1
        elif self.fast_fill < self.fast_memory_size:
            self.fast_fill += 1
        # else: fast_fill stays at max (FIFO shift already happened in write_frame)

        self.frames_generated += 1

    def maybe_consolidate(self):
        """Run surprisal-based consolidation from Fast Memory to Slow Memory.

        Evaluated every `consolidation_interval` frames. For each frame in
        Fast Memory, compute cosine similarity of its keys with the preceding
        frame's keys. If sim < tau, promote the frame to Slow Memory.

        When Slow Memory is full, the oldest entries are evicted (FIFO).
        """
        if self.frames_generated % self.consolidation_interval != 0:
            return
        if self.fast_fill == 0 or self.sink_fill < self.sink_size:
            return

        # We check the oldest frame in fast memory for consolidation.
        # Per the paper, upon consolidation "only the first latent is retained"
        # to extend context — we consolidate the oldest fast memory frame.
        block0 = self.kv_cache[0]  # Use block 0 for similarity computation
        fast_base = (self.sink_size + self.slow_fill) * self.frame_seq_length

        # Get the oldest fast memory frame's keys
        oldest_k = block0["k"][:, fast_base : fast_base + self.frame_seq_length]

        # Get the preceding frame's keys for comparison
        if self.slow_fill > 0:
            # Compare with the newest slow memory frame
            slow_end = (self.sink_size + self.slow_fill) * self.frame_seq_length
            prev_k = block0["k"][
                :, slow_end - self.frame_seq_length : slow_end
            ]
        elif self.sink_fill > 0:
            # Compare with the last sink frame
            sink_end = self.sink_fill * self.frame_seq_length
            prev_k = block0["k"][
                :, sink_end - self.frame_seq_length : sink_end
            ]
        else:
            return

        # Compute mean cosine similarity across all tokens in the frame
        sim = F.cosine_similarity(
            oldest_k.reshape(-1, self.head_dim),
            prev_k.reshape(-1, self.head_dim),
            dim=-1,
        ).mean()

        if sim.item() < self.tau:
            # Consolidate: promote oldest fast frame to slow memory
            self._promote_to_slow_memory()

    def _promote_to_slow_memory(self):
        """Move the oldest Fast Memory frame into Slow Memory.

        If Slow Memory is full, evict its oldest entry first (shift left).
        Then insert the fast frame at the end of Slow Memory and shift
        Fast Memory left.
        """
        for cache in self.kv_cache:
            fast_base = (self.sink_size + self.slow_fill) * self.frame_seq_length
            fast_frame_k = cache["k"][
                :, fast_base : fast_base + self.frame_seq_length
            ].clone()
            fast_frame_v = cache["v"][
                :, fast_base : fast_base + self.frame_seq_length
            ].clone()

            if self.slow_fill >= self.slow_memory_size:
                # Slow memory full: evict oldest slow frame (shift left)
                slow_base = self.sink_size * self.frame_seq_length
                slow_end = slow_base + self.slow_tokens
                cache["k"][:, slow_base : slow_end - self.frame_seq_length] = cache[
                    "k"
                ][:, slow_base + self.frame_seq_length : slow_end].clone()
                cache["v"][:, slow_base : slow_end - self.frame_seq_length] = cache[
                    "v"
                ][:, slow_base + self.frame_seq_length : slow_end].clone()
                # Write promoted frame at end of slow memory
                write_pos = slow_end - self.frame_seq_length
            else:
                # Space available: need to shift fast memory right to make room
                # Actually, slow memory grows into the space before fast memory.
                # We insert at the current slow_fill position.
                write_pos = (
                    self.sink_size + self.slow_fill
                ) * self.frame_seq_length

            # Before writing, we need to shift fast memory to account for the
            # promoted frame being removed from the front of fast memory.
            new_fast_base = write_pos + self.frame_seq_length
            fast_end = fast_base + self.fast_fill * self.frame_seq_length
            remaining_fast = self.fast_fill - 1
            if remaining_fast > 0:
                remaining_k = cache["k"][
                    :,
                    fast_base + self.frame_seq_length : fast_end,
                ].clone()
                remaining_v = cache["v"][
                    :,
                    fast_base + self.frame_seq_length : fast_end,
                ].clone()
                cache["k"][
                    :,
                    new_fast_base : new_fast_base
                    + remaining_fast * self.frame_seq_length,
                ] = remaining_k
                cache["v"][
                    :,
                    new_fast_base : new_fast_base
                    + remaining_fast * self.frame_seq_length,
                ] = remaining_v

            # Write promoted frame into slow memory
            cache["k"][:, write_pos : write_pos + self.frame_seq_length] = fast_frame_k
            cache["v"][:, write_pos : write_pos + self.frame_seq_length] = fast_frame_v

        # Update counters
        self.fast_fill -= 1
        if self.slow_fill < self.slow_memory_size:
            self.slow_fill += 1
        # If slow was already full, slow_fill stays the same (we evicted + added)


class ContextForcingPipeline(Pipeline):
    """Context Forcing pipeline with Slow-Fast Memory for long video generation.

    Based on the Wan2.1-T2V-1.3B backbone, this pipeline replaces the standard
    FIFO KV cache with the tri-partite Slow-Fast Memory architecture from the
    Context Forcing paper (arxiv:2602.06028).
    """

    @classmethod
    def get_config_class(cls) -> type["BasePipelineConfig"]:
        return ContextForcingConfig

    def __init__(self, config, quantization=None, device=None, dtype=torch.bfloat16):
        CausalWanModel = _import_causal_wan_model()
        validate_resolution(
            height=config.height,
            width=config.width,
            scale_factor=TOTAL_SPATIAL_DOWNSAMPLE,
        )

        model_dir = getattr(config, "model_dir", None)
        if model_dir is None:
            model_dir = str(get_model_file_path("Wan2.1-T2V-1.3B").parent)

        # TODO: Replace with Context Forcing checkpoint when released
        # Currently using Causal Forcing weights as a compatible starting point
        # since both are built on Wan2.1-T2V-1.3B.
        cf_ckpt_path = self._resolve_checkpoint_path(config)

        start = time.time()
        generator = WanDiffusionWrapper(
            CausalWanModel,
            model_name="Wan2.1-T2V-1.3B",
            model_dir=model_dir,
            generator_path=cf_ckpt_path,
            generator_model_name="generator_ema",
            timestep_shift=5.0,
            sink_size=0,  # We handle sink tokens in SlowFastMemory
        )
        generator = generator.to(device=device, dtype=dtype)
        logger.info("Loaded Context Forcing generator in %.3fs", time.time() - start)

        start = time.time()
        text_encoder = WanTextEncoderWrapper(
            model_name="Wan2.1-T2V-1.3B", model_dir=model_dir
        )
        text_encoder = text_encoder.to(device=device)
        logger.info("Loaded text encoder in %.3fs", time.time() - start)

        vae_type = getattr(config, "vae_type", "wan")
        start = time.time()
        vae = create_vae(
            model_dir=model_dir, model_name="Wan2.1-T2V-1.3B", vae_type=vae_type
        )
        vae = vae.to(device=device, dtype=dtype)
        logger.info("Loaded VAE (type=%s) in %.3fs", vae_type, time.time() - start)

        self.scheduler = generator.get_scheduler()
        denoising_steps = getattr(config, "denoising_steps", DEFAULT_DENOISING_STEPS)
        self.denoising_step_list = self._warp_denoising_steps(
            torch.tensor(denoising_steps, dtype=torch.long)
        )

        self.generator = generator
        self.text_encoder = text_encoder
        self.vae = vae
        self.device = device
        self.dtype = dtype
        self.height = config.height
        self.width = config.width
        self.height_latent = config.height // VAE_SPATIAL_DOWNSAMPLE
        self.width_latent = config.width // VAE_SPATIAL_DOWNSAMPLE
        self.frame_seq_length = (config.height // TOTAL_SPATIAL_DOWNSAMPLE) * (
            config.width // TOTAL_SPATIAL_DOWNSAMPLE
        )
        self.num_frame_per_block = 1

        # Slow-Fast Memory config
        self.sink_size = config.sink_size
        self.slow_memory_size = config.slow_memory_size
        self.fast_memory_size = config.fast_memory_size
        self.consolidation_threshold = config.consolidation_threshold
        self.consolidation_interval = config.consolidation_interval

        self.memory: SlowFastMemory | None = None
        self.crossattn_cache: list[dict] | None = None
        self.current_start_frame = 0
        self.conditional_dict = None
        self._current_prompt = None

    def _resolve_checkpoint_path(self, config) -> str:
        # TODO: Replace with Context Forcing checkpoint when released
        generator_path = getattr(config, "generator_path", None)
        if generator_path is not None:
            return generator_path
        cf_model_dir = str(get_model_file_path("Causal-Forcing"))
        return os.path.join(cf_model_dir, "framewise", "causal_forcing.pt")

    def _warp_denoising_steps(self, steps):
        timesteps = torch.cat(
            (
                self.scheduler.timesteps.cpu(),
                torch.tensor([0.0], dtype=torch.float32),
            )
        )
        return timesteps[1000 - steps]

    def _initialize_memory(self):
        """Create the Slow-Fast Memory and cross-attention caches."""
        self.memory = SlowFastMemory(
            num_blocks=NUM_TRANSFORMER_BLOCKS,
            num_heads=NUM_HEADS,
            head_dim=HEAD_DIM,
            frame_seq_length=self.frame_seq_length,
            sink_size=self.sink_size,
            slow_memory_size=self.slow_memory_size,
            fast_memory_size=self.fast_memory_size,
            consolidation_threshold=self.consolidation_threshold,
            consolidation_interval=self.consolidation_interval,
            device=self.device,
            dtype=self.dtype,
        )
        self.crossattn_cache = [
            {
                "k": torch.zeros(
                    [1, CROSS_ATTN_SEQ_LEN, NUM_HEADS, HEAD_DIM],
                    dtype=self.dtype,
                    device=self.device,
                ),
                "v": torch.zeros(
                    [1, CROSS_ATTN_SEQ_LEN, NUM_HEADS, HEAD_DIM],
                    dtype=self.dtype,
                    device=self.device,
                ),
                "is_init": False,
            }
            for _ in range(NUM_TRANSFORMER_BLOCKS)
        ]
        self.current_start_frame = 0

    def _reset_memory(self):
        """Reset all caches without reallocating."""
        if self.memory is not None:
            self.memory.reset()
        if self.crossattn_cache is not None:
            for cache in self.crossattn_cache:
                cache["is_init"] = False
        if hasattr(self.vae, "model") and hasattr(self.vae.model, "clear_cache"):
            self.vae.model.clear_cache()
        self.current_start_frame = 0

    def __call__(self, **kwargs) -> dict:
        init_cache = kwargs.get("init_cache", False)
        prompts = kwargs.get("prompts")

        if self.memory is None:
            self._initialize_memory()
        elif init_cache:
            self._reset_memory()

        if prompts and len(prompts) > 0:
            first_prompt = prompts[0]
            new_prompt = (
                first_prompt["text"] if isinstance(first_prompt, dict) else first_prompt
            )
            if new_prompt != self._current_prompt:
                self.conditional_dict = self.text_encoder(text_prompts=[new_prompt])
                self._current_prompt = new_prompt

        if self.conditional_dict is None:
            self.conditional_dict = self.text_encoder(text_prompts=[""])

        denoised = self._denoise_block()
        self._cache_clean_context(denoised)

        # Run surprisal-based consolidation
        self.memory.maybe_consolidate()

        self.current_start_frame += self.num_frame_per_block
        video = self.vae.decode_to_pixel(denoised, use_cache=True)
        return {"video": postprocess_chunk(video)}

    def _denoise_block(self):
        """Multi-step denoising of one frame block using the Slow-Fast Memory."""
        noisy_input = torch.randn(
            [1, self.num_frame_per_block, 16, self.height_latent, self.width_latent],
            device=self.device,
            dtype=self.dtype,
        )

        # Under bounded positional encoding, current_start maps to the
        # position right after all filled memory tokens.
        current_start = self.memory.get_current_start()
        kv_cache = self.memory.get_kv_cache_for_inference()
        denoised_pred = None

        for i, current_timestep in enumerate(self.denoising_step_list):
            timestep = (
                torch.ones(
                    [1, self.num_frame_per_block],
                    device=self.device,
                    dtype=torch.int64,
                )
                * current_timestep
            )
            _, denoised_pred = self.generator(
                noisy_image_or_video=noisy_input,
                conditional_dict=self.conditional_dict,
                timestep=timestep,
                kv_cache=kv_cache,
                crossattn_cache=self.crossattn_cache,
                current_start=current_start,
            )
            if i < len(self.denoising_step_list) - 1:
                next_timestep = self.denoising_step_list[i + 1]
                noisy_input = self.scheduler.add_noise(
                    denoised_pred.flatten(0, 1),
                    torch.randn_like(denoised_pred.flatten(0, 1)),
                    next_timestep
                    * torch.ones(
                        [self.num_frame_per_block],
                        device=self.device,
                        dtype=torch.long,
                    ),
                ).unflatten(0, denoised_pred.shape[:2])

        return denoised_pred

    def _cache_clean_context(self, denoised):
        """Run a clean context pass (t=0) and write KV into Slow-Fast Memory.

        After denoising, we do one forward pass at timestep=0 to get the
        "clean" KV representations, then store them in the appropriate
        memory partition.
        """
        context_timestep = torch.zeros(
            [1, self.num_frame_per_block], device=self.device, dtype=torch.int64
        )
        current_start = self.memory.get_current_start()
        kv_cache = self.memory.get_kv_cache_for_inference()

        self.generator(
            noisy_image_or_video=denoised,
            conditional_dict=self.conditional_dict,
            timestep=context_timestep,
            kv_cache=kv_cache,
            crossattn_cache=self.crossattn_cache,
            current_start=current_start,
        )

        # The generator wrote into kv_cache at position current_start.
        # Extract what was written and commit it through SlowFastMemory.
        # Note: The generator already wrote directly into our memory's backing
        # tensors (kv_cache references the same tensors). We just need to
        # advance the memory's internal bookkeeping.
        self.memory.commit_frame()
