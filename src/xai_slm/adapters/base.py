"""Base model adapter interface and shared data structures for XAI_SLM."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class TokenSpan:
    """Character-to-token alignment for a single token."""

    index: int
    token: str
    token_id: int
    start_char: int
    end_char: int


@dataclass
class TokenizationResult:
    """Tokenized text together with character span offsets."""

    text: str
    tokens: list[str]
    token_ids: list[int]
    spans: list[TokenSpan]

    def find_phrase_token_indices(self, phrase: str) -> list[int]:
        """Return token indices overlapping the first occurrence of ``phrase``."""
        if not phrase:
            return []
        start = self.text.find(phrase)
        if start == -1:
            start = self.text.lower().find(phrase.lower())
        if start == -1:
            return []
        end = start + len(phrase)
        return [
            span.index
            for span in self.spans
            if span.end_char > start and span.start_char < end
        ]


@dataclass(frozen=True)
class PatchSpec:
    """Activation patching specification for a single (layer, token) site."""

    layer: int
    token_idx: int | Sequence[int]
    value: np.ndarray


@dataclass
class HookConfig:
    """Configuration for collecting activations, attentions, gradients, or patching."""

    layers: Sequence[int] | None = None
    collect_hidden: bool = True
    collect_attn: bool = False
    collect_logits: bool = False
    patches: Sequence[PatchSpec] = field(default_factory=tuple)
    enable_grad_input: bool = False
    grad_target_token_idx: int | None = None
    grad_target_fn: Callable[[Any], Any] | None = None


@dataclass
class ForwardResult:
    """Outputs collected from ``forward_with_hooks``."""

    tokenization: TokenizationResult
    hidden_states: dict[int, np.ndarray] = field(default_factory=dict)
    attentions: dict[int, np.ndarray] = field(default_factory=dict)
    logits: np.ndarray | None = None
    input_embeds: np.ndarray | None = None
    input_grads: np.ndarray | None = None


@dataclass
class ProjectionResult:
    """DiT text projector pass-through outputs and gain metrics."""

    projected: np.ndarray
    input_norms: np.ndarray
    output_norms: np.ndarray
    pass_through_gain: np.ndarray


@dataclass(frozen=True)
class MaskRegion:
    """Image region specification for Visual Knockout masking.

    Supports either a bounding box ``bbox=(x1, y1, x2, y2)`` (normalized [0, 1] if
    ``normalized=True`` else pixel coordinates) or explicit vision patch coordinates
    ``patch_coords=[(row, col), ...]`` on ``grid_shape=(grid_h, grid_w)``.
    """

    bbox: tuple[float, float, float, float] | None = None
    normalized: bool = True
    patch_coords: tuple[tuple[int, int], ...] = ()
    grid_shape: tuple[int, int] | None = None
    fill_mode: str = "mean"


@dataclass
class VisionAttnResult:
    """Output of ``generate_with_vision_attn`` for VLM grounding diagnostics."""

    prompt: str
    generated_text: str
    generated_tokens: list[str]
    generated_token_ids: list[int]
    generated_token_probs: np.ndarray
    vision_attn_maps: np.ndarray
    grid_shape: tuple[int, int]
    spans: list[TokenSpan]

    def find_phrase_token_indices(self, phrase: str) -> list[int]:
        """Return generated-token indices overlapping the first occurrence of ``phrase``."""
        tok_res = TokenizationResult(
            text=self.generated_text,
            tokens=self.generated_tokens,
            token_ids=self.generated_token_ids,
            spans=self.spans,
        )
        return tok_res.find_phrase_token_indices(phrase)


class BaseModelAdapter(ABC):
    """Common interface isolating model-specific internals from XAI/MI modules."""

    @property
    @abstractmethod
    def num_layers(self) -> int:
        """Number of transformer layers exposed by this adapter."""

    @abstractmethod
    def tokenize_with_spans(self, text: str) -> TokenizationResult:
        """Tokenize ``text`` and return token strings, ids, and character spans."""

    @abstractmethod
    def forward_with_hooks(
        self,
        text: str,
        image: Any = None,
        hook_cfg: HookConfig | None = None,
    ) -> ForwardResult:
        """Run a forward pass collecting requested activations/attentions/grads."""

    def project_to_dit(self, hidden_states: np.ndarray) -> ProjectionResult:
        """Project TE hidden states through the DiT text projector (DiT TE only)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement project_to_dit()."
        )

    def generate_with_vision_attn(
        self,
        image: Any,
        prompt: str,
        **kwargs: Any,
    ) -> Any:
        """Generate caption tokens with vision patch attentions (VLM only)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement generate_with_vision_attn()."
        )

    def unembed_logits(self, hidden_state: np.ndarray) -> np.ndarray:
        """Project a hidden state vector or sequence to vocabulary logits (Logit Lens)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement unembed_logits()."
        )

    def decode_token_id(self, token_id: int) -> str:
        """Decode a single vocabulary id to a human-readable token string."""
        return str(token_id)
