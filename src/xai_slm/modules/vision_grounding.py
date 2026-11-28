"""Module 3 — VLM Vision-Text Grounding & Visual Knockout Hallucination Audit."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..adapters.base import BaseModelAdapter, MaskRegion, VisionAttnResult


_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "in", "on", "at",
        "of", "to", "for", "with", "and", "or", "by", "from", "as", "it", "this", "that",
    }
)


def _auto_extract_phrases(text: str, max_phrases: int = 8) -> list[str]:
    """Extract simple content-word phrases when caller does not supply target_phrases."""
    words = re.findall(r"[A-Za-z0-9_]+", text)
    seen: set[str] = set()
    phrases: list[str] = []
    for w in words:
        low = w.lower()
        if low in _STOPWORDS or len(low) < 2 or low in seen:
            continue
        seen.add(low)
        phrases.append(w)
        if len(phrases) >= max_phrases:
            break
    return phrases


def _select_top_patches(
    spatial_map: np.ndarray,
    top_k_patches: int = 2,
) -> list[tuple[int, int]]:
    """Select the top-k highest-attention (row, col) patch coordinates."""
    flat = spatial_map.reshape(-1)
    k = min(max(int(top_k_patches), 1), flat.size)
    top_flat = np.argsort(flat)[::-1][:k]
    grid_w = spatial_map.shape[1]
    return [(int(idx // grid_w), int(idx % grid_w)) for idx in top_flat]


def _patches_to_normalized_bbox(
    patch_coords: Sequence[tuple[int, int]],
    grid_shape: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Convert patch coordinates to an enclosing normalized (x1, y1, x2, y2) bbox."""
    grid_h, grid_w = grid_shape
    rows = [r for r, _ in patch_coords]
    cols = [c for _, c in patch_coords]
    y1 = min(rows) / max(grid_h, 1)
    y2 = (max(rows) + 1) / max(grid_h, 1)
    x1 = min(cols) / max(grid_w, 1)
    x2 = (max(cols) + 1) / max(grid_w, 1)
    return (float(x1), float(y1), float(x2), float(y2))


@dataclass
class PhraseGroundingResult:
    """Grounding & Visual Knockout verdict for a single phrase in a VLM caption."""

    phrase: str
    token_indices: list[int]
    spatial_attn_map: np.ndarray
    peak_patch: tuple[int, int]
    knockout_patches: list[tuple[int, int]]
    knockout_bbox: tuple[float, float, float, float]
    prob_before: float
    prob_after: float
    prob_drop: float
    relative_drop: float
    present_after: bool
    masked_caption: str
    label: str  # "grounded" | "hallucinated"
    heatmap_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "phrase": self.phrase,
            "token_indices": self.token_indices,
            "spatial_attn_map": np.round(self.spatial_attn_map, 6).tolist(),
            "peak_patch": list(self.peak_patch),
            "knockout_patches": [list(p) for p in self.knockout_patches],
            "knockout_bbox": [round(float(v), 4) for v in self.knockout_bbox],
            "prob_before": round(float(self.prob_before), 6),
            "prob_after": round(float(self.prob_after), 6),
            "prob_drop": round(float(self.prob_drop), 6),
            "relative_drop": round(float(self.relative_drop), 6),
            "present_after": self.present_after,
            "masked_caption": self.masked_caption,
            "label": self.label,
            "heatmap_path": self.heatmap_path,
        }


@dataclass
class VisionGroundingResult:
    """Full output of Module 3 (Vision-Text Grounding & Visual Knockout)."""

    prompt: str
    generated_text: str
    grid_shape: tuple[int, int]
    phrases: list[PhraseGroundingResult] = field(default_factory=list)
    grounded_count: int = 0
    hallucinated_count: int = 0
    hallucination_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "generated_text": self.generated_text,
            "grid_shape": list(self.grid_shape),
            "grounded_count": self.grounded_count,
            "hallucinated_count": self.hallucinated_count,
            "hallucination_rate": round(float(self.hallucination_rate), 6),
            "phrases": [p.to_dict() for p in self.phrases],
        }


def _phrase_prob_from_result(res: VisionAttnResult, phrase: str) -> tuple[bool, float]:
    """Return (is_present, mean_token_prob) for ``phrase`` in a VisionAttnResult."""
    indices = res.find_phrase_token_indices(phrase)
    if not indices:
        return False, 0.0
    probs = [
        float(res.generated_token_probs[i])
        for i in indices
        if 0 <= i < len(res.generated_token_probs)
    ]
    return True, float(np.mean(probs)) if probs else 0.0


def run_vision_grounding(
    adapter: BaseModelAdapter,
    image: Any,
    prompt: str,
    target_phrases: Sequence[str] | None = None,
    phrase_bboxes: Mapping[str, tuple[float, float, float, float]] | None = None,
    max_new_tokens: int = 32,
    max_phrases: int = 8,
    top_k_patches: int = 2,
    drop_threshold: float = 0.25,
    fill_mode: str = "mean",
    no_viz: bool = False,
    output_dir: str | Path | None = None,
    eps: float = 1e-8,
) -> VisionGroundingResult:
    """Run Module 3: Vision -> Text spatial attention aggregation + Visual Knockout."""
    base_res: VisionAttnResult = adapter.generate_with_vision_attn(
        image=image,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )

    if target_phrases is not None:
        phrases = list(target_phrases)[:max_phrases] if max_phrases > 0 else list(target_phrases)
    else:
        phrases = _auto_extract_phrases(base_res.generated_text, max_phrases=max_phrases)

    phrase_results: list[PhraseGroundingResult] = []
    for idx, phrase in enumerate(phrases):
        tok_indices = base_res.find_phrase_token_indices(phrase)
        if not tok_indices:
            continue

        # Aggregate 2D vision attention maps across the phrase's generated tokens
        spatial_map = base_res.vision_attn_maps[tok_indices].mean(axis=0).astype(np.float32)
        peak_flat = int(np.argmax(spatial_map))
        peak_patch = (
            int(peak_flat // base_res.grid_shape[1]),
            int(peak_flat % base_res.grid_shape[1]),
        )

        # Build Visual Knockout region (explicit BBox if provided, else top-k attended patches)
        if phrase_bboxes and phrase in phrase_bboxes:
            bbox = phrase_bboxes[phrase]
            knockout_patches = _select_top_patches(spatial_map, top_k_patches=top_k_patches)
            region = MaskRegion(bbox=bbox, normalized=True, fill_mode=fill_mode)
        else:
            knockout_patches = _select_top_patches(spatial_map, top_k_patches=top_k_patches)
            bbox = _patches_to_normalized_bbox(knockout_patches, base_res.grid_shape)
            region = MaskRegion(
                patch_coords=tuple(knockout_patches),
                grid_shape=base_res.grid_shape,
                fill_mode=fill_mode,
            )

        _, prob_before = _phrase_prob_from_result(base_res, phrase)

        # Visual Knockout re-inference with masked region
        masked_res: VisionAttnResult = adapter.generate_with_vision_attn(
            image=image,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            mask_regions=(region,),
        )
        present_after, prob_after = _phrase_prob_from_result(masked_res, phrase)
        prob_drop = prob_before - prob_after
        relative_drop = prob_drop / max(prob_before, eps)

        # Grounded if phrase disappears after masking OR probability drops by >= drop_threshold
        is_grounded = (not present_after) or (relative_drop >= drop_threshold)
        label = "grounded" if is_grounded else "hallucinated"

        heatmap_path: str | None = None
        if not no_viz and output_dir is not None:
            from ..viz.heatmaps import render_image_spatial_heatmap

            safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", phrase).strip("_") or f"phrase_{idx}"
            out_path = Path(output_dir) / f"grounding_spatial_{idx:02d}_{safe_slug}.png"
            saved = render_image_spatial_heatmap(
                image=image,
                spatial_map=spatial_map,
                output_path=out_path,
                title=f"Vision Grounding: '{phrase}' [{label.upper()}]",
                mask_boxes=[bbox],
            )
            heatmap_path = str(saved)

        phrase_results.append(
            PhraseGroundingResult(
                phrase=phrase,
                token_indices=tok_indices,
                spatial_attn_map=spatial_map,
                peak_patch=peak_patch,
                knockout_patches=knockout_patches,
                knockout_bbox=bbox,
                prob_before=prob_before,
                prob_after=prob_after,
                prob_drop=prob_drop,
                relative_drop=relative_drop,
                present_after=present_after,
                masked_caption=masked_res.generated_text,
                label=label,
                heatmap_path=heatmap_path,
            )
        )

    grounded_count = sum(1 for p in phrase_results if p.label == "grounded")
    hallucinated_count = sum(1 for p in phrase_results if p.label == "hallucinated")
    total = len(phrase_results)
    hallucination_rate = hallucinated_count / total if total > 0 else 0.0

    return VisionGroundingResult(
        prompt=prompt,
        generated_text=base_res.generated_text,
        grid_shape=base_res.grid_shape,
        phrases=phrase_results,
        grounded_count=grounded_count,
        hallucinated_count=hallucinated_count,
        hallucination_rate=hallucination_rate,
    )


def run_vision_grounding_batch(
    adapter: BaseModelAdapter,
    items: Sequence[Mapping[str, Any]],
    max_new_tokens: int = 32,
    max_phrases: int = 8,
    top_k_patches: int = 2,
    drop_threshold: float = 0.25,
    no_viz: bool = True,
    output_json_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fast ``--no-viz`` batch grounding/hallucination scoring returning JSON records.

    Each element of ``items`` must contain ``image`` and ``prompt``, and may optionally
    contain ``id``, ``target_phrases``, and ``phrase_bboxes``.
    """
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        res = run_vision_grounding(
            adapter=adapter,
            image=item["image"],
            prompt=item["prompt"],
            target_phrases=item.get("target_phrases"),
            phrase_bboxes=item.get("phrase_bboxes"),
            max_new_tokens=max_new_tokens,
            max_phrases=max_phrases,
            top_k_patches=top_k_patches,
            drop_threshold=drop_threshold,
            no_viz=no_viz,
            output_dir=None,
        )
        rec = res.to_dict()
        rec["id"] = item.get("id", f"item_{idx:04d}")
        records.append(rec)

    if output_json_path is not None:
        from ..viz.report import export_json_report

        export_json_report({"count": len(records), "items": records}, output_json_path)

    return records
