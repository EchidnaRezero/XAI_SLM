"""Model adapters for XAI_SLM."""

from .base import (
    BaseModelAdapter,
    ForwardResult,
    HookConfig,
    MaskRegion,
    PatchSpec,
    ProjectionResult,
    TokenSpan,
    TokenizationResult,
    VisionAttnResult,
)
from .moss_qwen35 import MossQwen35Adapter
from .vlm_qwen import QwenVLMAdapter, mask_image_regions

__all__ = [
    "BaseModelAdapter",
    "ForwardResult",
    "HookConfig",
    "MaskRegion",
    "MossQwen35Adapter",
    "PatchSpec",
    "ProjectionResult",
    "QwenVLMAdapter",
    "TokenSpan",
    "TokenizationResult",
    "VisionAttnResult",
    "mask_image_regions",
]
