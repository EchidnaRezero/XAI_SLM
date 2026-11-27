"""Module 2 — Token-to-Token Attention Flow, Activation Patching, and Gradient x Input."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..adapters.base import BaseModelAdapter, ForwardResult, HookConfig, PatchSpec


@dataclass
class AttentionFlowResult:
    """Aggregated Token x Token attention matrix and top attended sources."""

    tokens: list[str]
    layers_used: list[int]
    head_agg: str
    token_token_matrix: np.ndarray
    target_top_sources: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "layers_used": self.layers_used,
            "head_agg": self.head_agg,
            "token_token_matrix": np.round(self.token_token_matrix, 6).tolist(),
            "target_top_sources": self.target_top_sources,
        }


@dataclass
class ActivationPatchResult:
    """Layer x Token Activation Patching recovery matrix and summary."""

    clean_text: str
    corrupted_text: str
    tokens: list[str]
    layers: list[int]
    clean_score: float
    corrupted_score: float
    patched_scores: np.ndarray
    recovery_matrix: np.ndarray
    best_site: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean_text": self.clean_text,
            "corrupted_text": self.corrupted_text,
            "tokens": self.tokens,
            "layers": self.layers,
            "clean_score": round(float(self.clean_score), 6),
            "corrupted_score": round(float(self.corrupted_score), 6),
            "patched_scores": np.round(self.patched_scores, 6).tolist(),
            "recovery_matrix": np.round(self.recovery_matrix, 6).tolist(),
            "best_site": self.best_site,
        }


@dataclass
class GradInputResult:
    """Gradient x Input token attribution and Template Sink candidate detection."""

    tokens: list[str]
    raw_scores: np.ndarray
    normalized_scores: np.ndarray
    attention_mass: np.ndarray | None = None
    sink_candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "raw_scores": [round(float(v), 6) for v in self.raw_scores],
            "normalized_scores": [round(float(v), 6) for v in self.normalized_scores],
            "attention_mass": (
                [round(float(v), 6) for v in self.attention_mass]
                if self.attention_mass is not None
                else None
            ),
            "sink_candidates": self.sink_candidates,
        }


@dataclass
class CausalPatchResult:
    """Combined output of Module 2."""

    attention_flow: AttentionFlowResult | None = None
    activation_patch: ActivationPatchResult | None = None
    grad_input: GradInputResult | None = None
    attn_heatmap_path: str | None = None
    patch_heatmap_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attention_flow": (
                self.attention_flow.to_dict() if self.attention_flow is not None else None
            ),
            "activation_patch": (
                self.activation_patch.to_dict() if self.activation_patch is not None else None
            ),
            "grad_input": (
                self.grad_input.to_dict() if self.grad_input is not None else None
            ),
            "attn_heatmap_path": self.attn_heatmap_path,
            "patch_heatmap_path": self.patch_heatmap_path,
        }


def extract_token_attention(
    adapter: BaseModelAdapter,
    text: str,
    layers: Sequence[int] | None = None,
    head_agg: str = "mean",
    target_phrases: Sequence[str] | None = None,
    top_k_sources: int = 5,
) -> AttentionFlowResult:
    """Extract and aggregate Token x Token attention weights across selected layers/heads."""
    selected_layers = (
        list(range(adapter.num_layers))
        if layers is None
        else [int(l) for l in layers]
    )
    fwd = adapter.forward_with_hooks(
        text,
        hook_cfg=HookConfig(
            layers=selected_layers,
            collect_hidden=False,
            collect_attn=True,
            collect_logits=False,
        ),
    )
    tok_res = fwd.tokenization
    used_layers = [l for l in selected_layers if l in fwd.attentions]
    if not used_layers:
        raise RuntimeError(
            "Adapter did not return any attention matrices for the requested layers."
        )

    per_layer_mats: list[np.ndarray] = []
    for layer in used_layers:
        attn = np.asarray(fwd.attentions[layer], dtype=np.float32)
        if attn.ndim == 3:
            # (num_heads, T, T) -> aggregate heads
            if head_agg == "max":
                mat = attn.max(axis=0)
            elif head_agg == "mean":
                mat = attn.mean(axis=0)
            else:
                raise ValueError(f"Unsupported head_agg '{head_agg}'; use 'mean' or 'max'.")
        elif attn.ndim == 2:
            mat = attn
        else:
            raise ValueError(f"Unexpected attention shape {attn.shape} at layer {layer}.")
        per_layer_mats.append(mat)

    token_token = np.mean(np.stack(per_layer_mats, axis=0), axis=0)

    target_top_sources: dict[str, list[dict[str, Any]]] = {}
    if target_phrases:
        for phrase in target_phrases:
            indices = tok_res.find_phrase_token_indices(phrase)
            if not indices:
                continue
            row_profile = token_token[indices].mean(axis=0)
            k = min(top_k_sources, len(tok_res.tokens))
            top_src = np.argsort(row_profile)[::-1][:k]
            target_top_sources[phrase] = [
                {
                    "token_idx": int(src_idx),
                    "token": tok_res.tokens[int(src_idx)],
                    "weight": round(float(row_profile[int(src_idx)]), 6),
                }
                for src_idx in top_src
            ]

    return AttentionFlowResult(
        tokens=tok_res.tokens,
        layers_used=used_layers,
        head_agg=head_agg,
        token_token_matrix=token_token,
        target_top_sources=target_top_sources,
    )


def run_activation_patching(
    adapter: BaseModelAdapter,
    clean_text: str,
    corrupted_text: str,
    score_fn: Callable[[ForwardResult], float],
    layers: Sequence[int] | None = None,
    token_indices: Sequence[int] | None = None,
    collect_logits: bool = False,
    eps: float = 1e-8,
) -> ActivationPatchResult:
    """Perform (layer, token) Activation Patching from clean_text into corrupted_text."""
    selected_layers = (
        list(range(adapter.num_layers))
        if layers is None
        else [int(l) for l in layers]
    )
    base_cfg = HookConfig(
        layers=None,
        collect_hidden=True,
        collect_attn=False,
        collect_logits=collect_logits,
    )
    clean_fwd = adapter.forward_with_hooks(clean_text, hook_cfg=base_cfg)
    corrupted_fwd = adapter.forward_with_hooks(corrupted_text, hook_cfg=base_cfg)

    clean_tokens = clean_fwd.tokenization.tokens
    corrupted_tokens = corrupted_fwd.tokenization.tokens
    common_len = min(len(clean_tokens), len(corrupted_tokens))

    if token_indices is None:
        eval_tokens = list(range(common_len))
    else:
        eval_tokens = [int(i) for i in token_indices if 0 <= int(i) < common_len]

    clean_score = float(score_fn(clean_fwd))
    corrupted_score = float(score_fn(corrupted_fwd))
    denom = clean_score - corrupted_score

    patched_scores = np.full((len(selected_layers), len(eval_tokens)), corrupted_score, dtype=np.float32)
    recovery = np.zeros((len(selected_layers), len(eval_tokens)), dtype=np.float32)

    for row_idx, layer in enumerate(selected_layers):
        clean_layer_hidden = clean_fwd.hidden_states[layer]
        for col_idx, tidx in enumerate(eval_tokens):
            patch = PatchSpec(
                layer=layer,
                token_idx=tidx,
                value=clean_layer_hidden[tidx],
            )
            patched_fwd = adapter.forward_with_hooks(
                corrupted_text,
                hook_cfg=HookConfig(
                    layers=None,
                    collect_hidden=True,
                    collect_attn=False,
                    collect_logits=collect_logits,
                    patches=(patch,),
                ),
            )
            p_score = float(score_fn(patched_fwd))
            patched_scores[row_idx, col_idx] = p_score
            if abs(denom) > eps:
                recovery[row_idx, col_idx] = (p_score - corrupted_score) / denom
            else:
                recovery[row_idx, col_idx] = 0.0

    best_flat = int(np.argmax(recovery)) if recovery.size > 0 else 0
    best_r, best_c = divmod(best_flat, max(len(eval_tokens), 1))
    best_layer = selected_layers[best_r] if selected_layers else -1
    best_tidx = eval_tokens[best_c] if eval_tokens else -1
    best_token = corrupted_tokens[best_tidx] if 0 <= best_tidx < len(corrupted_tokens) else ""
    best_rec = float(recovery[best_r, best_c]) if recovery.size > 0 else 0.0

    return ActivationPatchResult(
        clean_text=clean_text,
        corrupted_text=corrupted_text,
        tokens=[corrupted_tokens[i] for i in eval_tokens],
        layers=selected_layers,
        clean_score=clean_score,
        corrupted_score=corrupted_score,
        patched_scores=patched_scores,
        recovery_matrix=recovery,
        best_site={
            "layer": best_layer,
            "token_idx": best_tidx,
            "token": best_token,
            "recovery": round(best_rec, 6),
        },
    )


def compute_grad_input_attribution(
    adapter: BaseModelAdapter,
    text: str,
    target_token_idx: int | None = None,
    grad_target_fn: Callable[[Any], Any] | None = None,
    attention_matrix: np.ndarray | None = None,
    sink_attn_threshold: float = 0.15,
    sink_grad_threshold: float = 0.05,
    eps: float = 1e-8,
) -> GradInputResult:
    """Compute Gradient x Input attribution per token and flag high-attention/low-grad Sink tokens."""
    fwd = adapter.forward_with_hooks(
        text,
        hook_cfg=HookConfig(
            layers=None,
            collect_hidden=False,
            collect_attn=False,
            collect_logits=False,
            enable_grad_input=True,
            grad_target_token_idx=target_token_idx,
            grad_target_fn=grad_target_fn,
        ),
    )
    if fwd.input_embeds is None or fwd.input_grads is None:
        raise RuntimeError(
            "Adapter did not populate input_embeds and input_grads when enable_grad_input=True."
        )

    embeds = np.asarray(fwd.input_embeds, dtype=np.float32)
    grads = np.asarray(fwd.input_grads, dtype=np.float32)
    if embeds.shape != grads.shape:
        raise ValueError(
            f"Shape mismatch between input_embeds {embeds.shape} and input_grads {grads.shape}."
        )

    # L2 norm of element-wise (grad * input) per token
    raw_scores = np.linalg.norm(grads * embeds, axis=-1)
    total = float(np.sum(raw_scores))
    normalized = raw_scores / max(total, eps)

    attn_mass: np.ndarray | None = None
    sink_candidates: list[dict[str, Any]] = []
    if attention_matrix is not None:
        mat = np.asarray(attention_matrix, dtype=np.float32)
        col_mass = mat.mean(axis=0)
        col_sum = float(np.sum(col_mass))
        attn_mass = col_mass / max(col_sum, eps)
        for idx, tok in enumerate(fwd.tokenization.tokens):
            if idx < len(attn_mass) and attn_mass[idx] >= sink_attn_threshold and normalized[idx] <= sink_grad_threshold:
                sink_candidates.append(
                    {
                        "token_idx": idx,
                        "token": tok,
                        "attention_mass": round(float(attn_mass[idx]), 6),
                        "grad_input_share": round(float(normalized[idx]), 6),
                    }
                )

    return GradInputResult(
        tokens=fwd.tokenization.tokens,
        raw_scores=raw_scores,
        normalized_scores=normalized,
        attention_mass=attn_mass,
        sink_candidates=sink_candidates,
    )


def run_causal_patch(
    adapter: BaseModelAdapter,
    clean_text: str,
    corrupted_text: str | None = None,
    score_fn: Callable[[ForwardResult], float] | None = None,
    layers: Sequence[int] | None = None,
    target_phrases: Sequence[str] | None = None,
    compute_grad_input: bool = True,
    grad_target_token_idx: int | None = None,
    no_viz: bool = False,
    output_dir: str | Path | None = None,
) -> CausalPatchResult:
    """Unified entry point for Module 2 (Token Attention + Activation Patching + Grad x Input)."""
    attn_flow = extract_token_attention(
        adapter=adapter,
        text=corrupted_text or clean_text,
        layers=layers,
        target_phrases=target_phrases,
    )

    patch_res: ActivationPatchResult | None = None
    if corrupted_text is not None and score_fn is not None:
        patch_res = run_activation_patching(
            adapter=adapter,
            clean_text=clean_text,
            corrupted_text=corrupted_text,
            score_fn=score_fn,
            layers=layers,
        )

    grad_res: GradInputResult | None = None
    if compute_grad_input:
        grad_res = compute_grad_input_attribution(
            adapter=adapter,
            text=corrupted_text or clean_text,
            target_token_idx=grad_target_token_idx,
            attention_matrix=attn_flow.token_token_matrix,
        )

    attn_path: str | None = None
    patch_path: str | None = None
    if not no_viz and output_dir is not None:
        from ..viz.heatmaps import (
            render_layer_token_heatmap,
            render_token_token_heatmap,
        )

        out_root = Path(output_dir)
        attn_saved = render_token_token_heatmap(
            matrix=attn_flow.token_token_matrix,
            tokens=attn_flow.tokens,
            output_path=out_root / "causal_token_token_attention.png",
            title="Token x Token Attention Flow",
            value_label="attention",
        )
        attn_path = str(attn_saved)

        if patch_res is not None:
            patch_saved = render_layer_token_heatmap(
                matrix=patch_res.recovery_matrix,
                tokens=patch_res.tokens,
                layers=patch_res.layers,
                output_path=out_root / "causal_layer_token_patching.png",
                title="Layer x Token Activation Patching Recovery",
                value_label="recovery",
            )
            patch_path = str(patch_saved)

    return CausalPatchResult(
        attention_flow=attn_flow,
        activation_patch=patch_res,
        grad_input=grad_res,
        attn_heatmap_path=attn_path,
        patch_heatmap_path=patch_path,
    )
