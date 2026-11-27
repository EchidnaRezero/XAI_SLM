"""Core XAI/MI diagnostic modules."""

from .causal_patch import (
    ActivationPatchResult,
    AttentionFlowResult,
    CausalPatchResult,
    GradInputResult,
    compute_grad_input_attribution,
    extract_token_attention,
    run_activation_patching,
    run_causal_patch,
)
from .trajectory import (
    LogitLensStep,
    ProjectorGainSummary,
    SubwordDecomposition,
    TrajectoryResult,
    run_trajectory,
    run_trajectory_batch,
)
from .vision_grounding import (
    PhraseGroundingResult,
    VisionGroundingResult,
    run_vision_grounding,
    run_vision_grounding_batch,
)

__all__ = [
    "ActivationPatchResult",
    "AttentionFlowResult",
    "CausalPatchResult",
    "GradInputResult",
    "LogitLensStep",
    "PhraseGroundingResult",
    "ProjectorGainSummary",
    "SubwordDecomposition",
    "TrajectoryResult",
    "VisionGroundingResult",
    "compute_grad_input_attribution",
    "extract_token_attention",
    "run_activation_patching",
    "run_causal_patch",
    "run_trajectory",
    "run_trajectory_batch",
    "run_vision_grounding",
    "run_vision_grounding_batch",
]
