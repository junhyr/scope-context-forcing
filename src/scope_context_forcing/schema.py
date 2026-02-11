"""Configuration schema for Context Forcing pipeline."""

from typing import ClassVar

from pydantic import Field

from scope.core.pipelines.artifacts import Artifact, HuggingfaceRepoArtifact
from scope.core.pipelines.base_schema import (
    BasePipelineConfig,
    ModeDefaults,
    ui_field_config,
)
from scope.core.pipelines.common_artifacts import (
    LIGHTTAE_ARTIFACT,
    LIGHTVAE_ARTIFACT,
    TAE_ARTIFACT,
    UMT5_ENCODER_ARTIFACT,
    WAN_1_3B_ARTIFACT,
)
from scope.core.pipelines.utils import VaeType


class ContextForcingConfig(BasePipelineConfig):
    pipeline_id = "context-forcing"
    pipeline_name = "Context Forcing"
    pipeline_description = (
        "An autoregressive video diffusion model from TIGER-AI-Lab (U Waterloo). "
        "Trained using Context Forcing on Wan2.1 1.3B with a Slow-Fast Memory "
        "architecture that partitions the KV cache into Attention Sink, Slow Memory, "
        "and Fast Memory for consistent generation beyond 20 seconds. Uses surprisal-based "
        "consolidation to preserve high-entropy keyframes in long-term memory."
    )
    docs_url = "https://github.com/TIGER-AI-Lab/Context-Forcing"
    estimated_vram_gb = 20.0

    artifacts: ClassVar[list[Artifact]] = [
        WAN_1_3B_ARTIFACT,
        UMT5_ENCODER_ARTIFACT,
        LIGHTVAE_ARTIFACT,
        TAE_ARTIFACT,
        LIGHTTAE_ARTIFACT,
        # TODO: Replace with Context Forcing checkpoint when released
        # The official repo (TIGER-AI-Lab/Context-Forcing) has not yet published
        # weights. Using Causal Forcing weights as a compatible starting point
        # since both are built on Wan2.1-T2V-1.3B.
        HuggingfaceRepoArtifact(
            repo_id="zhuhz22/Causal-Forcing",
            files=["framewise/causal_forcing.pt"],
        ),
    ]

    supports_cache_management = True
    supports_quantization = True
    min_dimension = 16

    vae_type: VaeType = Field(
        default=VaeType.WAN,
        description="VAE type to use.",
        json_schema_extra=ui_field_config(order=1, is_load_param=True, label="VAE"),
    )
    height: int = Field(
        default=480,
        ge=1,
        description="Output height in pixels",
        json_schema_extra=ui_field_config(
            order=2, component="resolution", is_load_param=True
        ),
    )
    width: int = Field(
        default=832,
        ge=1,
        description="Output width in pixels",
        json_schema_extra=ui_field_config(
            order=2, component="resolution", is_load_param=True
        ),
    )
    base_seed: int = Field(
        default=42,
        ge=0,
        description="Base random seed",
        json_schema_extra=ui_field_config(
            order=3, is_load_param=True, label="Seed"
        ),
    )
    manage_cache: bool = Field(
        default=True,
        description="Enable automatic cache management",
        json_schema_extra=ui_field_config(
            order=4, component="cache", is_load_param=True
        ),
    )
    denoising_steps: list[int] = Field(
        default=[1000, 750, 500, 250],
        description="Denoising step schedule",
        json_schema_extra=ui_field_config(
            order=5, component="denoising_steps", is_load_param=True
        ),
    )
    quantization: None = Field(
        default=None,
        description="Quantization method.",
        json_schema_extra=ui_field_config(
            order=6, component="quantization", is_load_param=True
        ),
    )

    # --- Slow-Fast Memory parameters ---
    sink_size: int = Field(
        default=3,
        ge=1,
        description=(
            "Attention Sink size (N_s). Number of initial token positions "
            "preserved for attention stability."
        ),
        json_schema_extra=ui_field_config(order=10, is_load_param=True, label="Sink Size"),
    )
    slow_memory_size: int = Field(
        default=12,
        ge=1,
        description=(
            "Slow Memory capacity (N_c). Long-term buffer that stores "
            "high-entropy keyframes via surprisal-based consolidation."
        ),
        json_schema_extra=ui_field_config(
            order=11, is_load_param=True, label="Slow Memory"
        ),
    )
    fast_memory_size: int = Field(
        default=6,
        ge=1,
        description=(
            "Fast Memory capacity (N_l). Rolling FIFO queue for "
            "immediate local context."
        ),
        json_schema_extra=ui_field_config(
            order=12, is_load_param=True, label="Fast Memory"
        ),
    )
    consolidation_threshold: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description=(
            "Surprisal consolidation threshold (tau). Tokens with "
            "cosine similarity to their predecessor below this value "
            "are consolidated into Slow Memory."
        ),
        json_schema_extra=ui_field_config(
            order=13, is_load_param=True, label="Consolidation Tau"
        ),
    )
    consolidation_interval: int = Field(
        default=2,
        ge=1,
        description=(
            "How often (in chunks) to evaluate surprisal-based "
            "consolidation from Fast Memory to Slow Memory."
        ),
        json_schema_extra=ui_field_config(
            order=14, is_load_param=True, label="Consolidation Interval"
        ),
    )

    modes = {"text": ModeDefaults(default=True)}
