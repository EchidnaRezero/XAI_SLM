"""Module 1 — Layer-wise Concept Trajectory, Logit Lens, and Projector Pass-Through Gain."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..adapters.base import BaseModelAdapter, HookConfig


def _cosine_similarity_matrix(hidden: np.ndarray, prototype: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute cosine similarity between each row of ``hidden`` (T, D) and ``prototype`` (D,)."""
    h = np.asarray(hidden, dtype=np.float32)
    p = np.asarray(prototype, dtype=np.float32).reshape(-1)
    h_norm = np.linalg.norm(h, axis=-1)
    p_norm = float(np.linalg.norm(p))
    denom = np.maximum(h_norm * max(p_norm, eps), eps)
    return (h @ p) / denom


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


@dataclass
class SubwordDecomposition:
    """Subword tokenization breakdown for a target phrase."""

    phrase: str
    token_indices: list[int]
    tokens: list[str]
    subword_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase": self.phrase,
            "token_indices": self.token_indices,
            "tokens": self.tokens,
            "subword_count": self.subword_count,
        }


@dataclass
class LogitLensStep:
    """Top-k decoded vocabulary predictions for a single layer."""

    layer: int
    top_tokens: list[tuple[str, float]]
    top_token_ids: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "top_tokens": [
                {"token": tok, "prob": round(float(prob), 6)}
                for tok, prob in self.top_tokens
            ],
            "top_token_ids": self.top_token_ids,
        }


@dataclass
class ProjectorGainSummary:
    """DiT text projector pass-through gain metrics."""

    token_input_norms: np.ndarray
    token_output_norms: np.ndarray
    token_gains: np.ndarray
    phrase_mean_gain: dict[str, float] = field(default_factory=dict)
    phrase_mean_output_norm: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_input_norms": [round(float(v), 6) for v in self.token_input_norms],
            "token_output_norms": [round(float(v), 6) for v in self.token_output_norms],
            "token_gains": [round(float(v), 6) for v in self.token_gains],
            "phrase_mean_gain": {k: round(float(v), 6) for k, v in self.phrase_mean_gain.items()},
            "phrase_mean_output_norm": {
                k: round(float(v), 6) for k, v in self.phrase_mean_output_norm.items()
            },
        }


@dataclass
class TrajectoryResult:
    """Full output of Module 1 (Layer-wise Concept Trajectory)."""

    text: str
    tokens: list[str]
    layers: list[int]
    subword_decompositions: list[SubwordDecomposition]
    concept_similarities: dict[str, np.ndarray]
    drift_matrix: np.ndarray
    drift_metric_name: str
    phrase_trajectories: dict[str, dict[str, list[float]]]
    logit_lens: dict[str, list[LogitLensStep]]
    projector_gain: ProjectorGainSummary | None = None
    heatmap_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "tokens": self.tokens,
            "layers": self.layers,
            "subword_decompositions": [s.to_dict() for s in self.subword_decompositions],
            "drift_metric_name": self.drift_metric_name,
            "drift_matrix": np.round(self.drift_matrix, 6).tolist(),
            "concept_similarities": {
                k: np.round(v, 6).tolist() for k, v in self.concept_similarities.items()
            },
            "phrase_trajectories": {
                phrase: {
                    cname: [round(float(val), 6) for val in vals]
                    for cname, vals in curves.items()
                }
                for phrase, curves in self.phrase_trajectories.items()
            },
            "logit_lens": {
                phrase: [step.to_dict() for step in steps]
                for phrase, steps in self.logit_lens.items()
            },
            "projector_gain": (
                self.projector_gain.to_dict() if self.projector_gain is not None else None
            ),
            "heatmap_path": self.heatmap_path,
        }


def _resolve_concept_vectors(
    adapter: BaseModelAdapter,
    layers: Sequence[int],
    concept_vectors: Mapping[str, np.ndarray | Mapping[int, np.ndarray]] | None,
    concept_prompts: Mapping[str, str] | None,
) -> dict[str, dict[int, np.ndarray]]:
    """Build per-layer concept prototype vectors from explicit vectors or reference prompts."""
    resolved: dict[str, dict[int, np.ndarray]] = {}

    if concept_vectors:
        for name, vec_or_map in concept_vectors.items():
            if isinstance(vec_or_map, Mapping):
                resolved[name] = {
                    int(layer): np.asarray(vec, dtype=np.float32)
                    for layer, vec in vec_or_map.items()
                }
            else:
                vec = np.asarray(vec_or_map, dtype=np.float32)
                resolved[name] = {int(layer): vec for layer in layers}

    if concept_prompts:
        cfg = HookConfig(layers=list(layers), collect_hidden=True, collect_attn=False)
        for name, prompt in concept_prompts.items():
            if name in resolved:
                continue
            fwd = adapter.forward_with_hooks(prompt, hook_cfg=cfg)
            resolved[name] = {
                int(layer): fwd.hidden_states[layer].mean(axis=0)
                for layer in layers
                if layer in fwd.hidden_states
            }

    return resolved


def run_trajectory(
    adapter: BaseModelAdapter,
    text: str,
    target_phrases: Sequence[str] | None = None,
    concept_vectors: Mapping[str, np.ndarray | Mapping[int, np.ndarray]] | None = None,
    concept_prompts: Mapping[str, str] | None = None,
    intended_concept: str | None = None,
    prior_concept: str | None = None,
    layers: Sequence[int] | None = None,
    top_k_logit_lens: int = 5,
    include_projector: bool = True,
    no_viz: bool = False,
    output_dir: str | Path | None = None,
) -> TrajectoryResult:
    """Run Module 1: subword decomposition, layer-wise concept trajectory, Logit Lens, and projector gain."""
    selected_layers = (
        list(range(adapter.num_layers))
        if layers is None
        else [int(l) for l in layers]
    )

    fwd = adapter.forward_with_hooks(
        text,
        hook_cfg=HookConfig(
            layers=selected_layers,
            collect_hidden=True,
            collect_attn=False,
            collect_logits=False,
        ),
    )
    tok_res = fwd.tokenization
    ordered_layers = [l for l in selected_layers if l in fwd.hidden_states]
    num_layers = len(ordered_layers)
    num_tokens = len(tok_res.tokens)

    # 1. Subword decomposition
    phrases = list(target_phrases) if target_phrases else []
    subword_decomps: list[SubwordDecomposition] = []
    for phrase in phrases:
        indices = tok_res.find_phrase_token_indices(phrase)
        subword_decomps.append(
            SubwordDecomposition(
                phrase=phrase,
                token_indices=indices,
                tokens=[tok_res.tokens[i] for i in indices],
                subword_count=len(indices),
            )
        )

    # 2. Layer-wise concept similarities
    per_layer_concepts = _resolve_concept_vectors(
        adapter=adapter,
        layers=ordered_layers,
        concept_vectors=concept_vectors,
        concept_prompts=concept_prompts,
    )
    concept_sims: dict[str, np.ndarray] = {}
    for cname, layer_map in per_layer_concepts.items():
        mat = np.zeros((num_layers, num_tokens), dtype=np.float32)
        for row_idx, layer in enumerate(ordered_layers):
            proto = layer_map.get(layer)
            if proto is not None:
                mat[row_idx] = _cosine_similarity_matrix(fwd.hidden_states[layer], proto)
        concept_sims[cname] = mat

    # Determine primary Layer x Token drift matrix
    if prior_concept and intended_concept and prior_concept in concept_sims and intended_concept in concept_sims:
        drift_matrix = concept_sims[prior_concept] - concept_sims[intended_concept]
        drift_metric_name = f"drift({prior_concept} - {intended_concept})"
    elif intended_concept and intended_concept in concept_sims:
        drift_matrix = concept_sims[intended_concept]
        drift_metric_name = f"sim({intended_concept})"
    elif concept_sims:
        first_name = next(iter(concept_sims))
        drift_matrix = concept_sims[first_name]
        drift_metric_name = f"sim({first_name})"
    else:
        # Fallback: layer-to-layer cosine drift relative to first layer L0
        drift_matrix = np.zeros((num_layers, num_tokens), dtype=np.float32)
        base_h = fwd.hidden_states[ordered_layers[0]]
        base_norm = np.maximum(np.linalg.norm(base_h, axis=-1), 1e-8)
        for row_idx, layer in enumerate(ordered_layers):
            cur_h = fwd.hidden_states[layer]
            cur_norm = np.maximum(np.linalg.norm(cur_h, axis=-1), 1e-8)
            cos = np.sum(cur_h * base_h, axis=-1) / (cur_norm * base_norm)
            drift_matrix[row_idx] = 1.0 - cos
        drift_metric_name = "cosine_drift_from_L0"

    # Phrase-level trajectory aggregation
    phrase_trajectories: dict[str, dict[str, list[float]]] = {}
    for decomp in subword_decomps:
        if not decomp.token_indices:
            continue
        curves: dict[str, list[float]] = {}
        for cname, mat in concept_sims.items():
            curves[cname] = [float(v) for v in mat[:, decomp.token_indices].mean(axis=1)]
        curves["drift"] = [float(v) for v in drift_matrix[:, decomp.token_indices].mean(axis=1)]
        phrase_trajectories[decomp.phrase] = curves

    # 3. Logit Lens Top-k words per layer for target phrases (or last token if no phrases)
    logit_lens: dict[str, list[LogitLensStep]] = {}
    lens_targets: list[tuple[str, list[int]]] = [
        (d.phrase, d.token_indices) for d in subword_decomps if d.token_indices
    ]
    if not lens_targets and num_tokens > 0:
        lens_targets = [(tok_res.tokens[-1], [num_tokens - 1])]

    if top_k_logit_lens > 0:
        for label, indices in lens_targets:
            steps: list[LogitLensStep] = []
            try:
                for layer in ordered_layers:
                    rep = fwd.hidden_states[layer][indices].mean(axis=0)
                    logits = np.asarray(adapter.unembed_logits(rep), dtype=np.float32).reshape(-1)
                    probs = _softmax(logits)
                    k = min(top_k_logit_lens, logits.shape[0])
                    top_ids = np.argsort(logits)[::-1][:k].tolist()
                    top_tokens = [
                        (adapter.decode_token_id(int(tid)), float(probs[tid]))
                        for tid in top_ids
                    ]
                    steps.append(
                        LogitLensStep(layer=layer, top_tokens=top_tokens, top_token_ids=top_ids)
                    )
                logit_lens[label] = steps
            except (NotImplementedError, RuntimeError):
                break

    # 4. Projector Pass-Through Gain
    proj_summary: ProjectorGainSummary | None = None
    if include_projector and ordered_layers:
        last_hidden = fwd.hidden_states[ordered_layers[-1]]
        try:
            proj = adapter.project_to_dit(last_hidden)
            phrase_mean_gain: dict[str, float] = {}
            phrase_mean_norm: dict[str, float] = {}
            for decomp in subword_decomps:
                if decomp.token_indices:
                    phrase_mean_gain[decomp.phrase] = float(
                        proj.pass_through_gain[decomp.token_indices].mean()
                    )
                    phrase_mean_norm[decomp.phrase] = float(
                        proj.output_norms[decomp.token_indices].mean()
                    )
            proj_summary = ProjectorGainSummary(
                token_input_norms=proj.input_norms,
                token_output_norms=proj.output_norms,
                token_gains=proj.pass_through_gain,
                phrase_mean_gain=phrase_mean_gain,
                phrase_mean_output_norm=phrase_mean_norm,
            )
        except (NotImplementedError, RuntimeError):
            proj_summary = None

    # 5. Optional visualization (skipped when no_viz=True)
    heatmap_path: str | None = None
    if not no_viz and output_dir is not None:
        from ..viz.heatmaps import render_layer_token_heatmap

        out_path = Path(output_dir) / "trajectory_layer_token_heatmap.png"
        saved = render_layer_token_heatmap(
            matrix=drift_matrix,
            tokens=tok_res.tokens,
            layers=ordered_layers,
            output_path=out_path,
            title=f"Layer x Token Trajectory ({drift_metric_name})",
            value_label=drift_metric_name,
        )
        heatmap_path = str(saved)

    return TrajectoryResult(
        text=text,
        tokens=tok_res.tokens,
        layers=ordered_layers,
        subword_decompositions=subword_decomps,
        concept_similarities=concept_sims,
        drift_matrix=drift_matrix,
        drift_metric_name=drift_metric_name,
        phrase_trajectories=phrase_trajectories,
        logit_lens=logit_lens,
        projector_gain=proj_summary,
        heatmap_path=heatmap_path,
    )


def run_trajectory_batch(
    adapter: BaseModelAdapter,
    texts: Sequence[str],
    target_phrases_per_text: Sequence[Sequence[str]] | None = None,
    concept_vectors: Mapping[str, np.ndarray | Mapping[int, np.ndarray]] | None = None,
    concept_prompts: Mapping[str, str] | None = None,
    intended_concept: str | None = None,
    prior_concept: str | None = None,
    layers: Sequence[int] | None = None,
    top_k_logit_lens: int = 3,
    include_projector: bool = True,
    no_viz: bool = True,
    output_json_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fast ``--no-viz`` batch screening mode returning/exporting JSON-serializable records."""
    records: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        phrases = (
            target_phrases_per_text[idx]
            if target_phrases_per_text is not None and idx < len(target_phrases_per_text)
            else None
        )
        res = run_trajectory(
            adapter=adapter,
            text=text,
            target_phrases=phrases,
            concept_vectors=concept_vectors,
            concept_prompts=concept_prompts,
            intended_concept=intended_concept,
            prior_concept=prior_concept,
            layers=layers,
            top_k_logit_lens=top_k_logit_lens,
            include_projector=include_projector,
            no_viz=no_viz,
            output_dir=None,
        )
        records.append(res.to_dict())

    if output_json_path is not None:
        from ..viz.report import export_json_report

        export_json_report({"count": len(records), "items": records}, output_json_path)

    return records
