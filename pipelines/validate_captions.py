"""Consumer pipeline for bulk caption screening (--no-viz) and outlier deep inspection (--viz).

Imports core diagnostic modules from ``xai_slm`` without embedding dataset-specific
rules. Supports:
  - Stage 1: Vocabulary / trigger / format pre-validation against a Frozen DiT TE.
  - Stage 4: Full-dataset ``--no-viz`` screening + automatic ``--viz`` deep inspection
    for the worst ``outlier_fraction`` (default 10%) of captions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# Ensure src/ is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from xai_slm.adapters.base import BaseModelAdapter, ForwardResult
from xai_slm.modules.causal_patch import run_causal_patch
from xai_slm.modules.trajectory import run_trajectory
from xai_slm.modules.vision_grounding import run_vision_grounding
from xai_slm.viz.report import export_json_report, export_markdown_report


@dataclass
class CaptionItem:
    """Single caption record to screen."""

    id: str
    caption: str
    target_phrases: list[str] = field(default_factory=list)
    clean_caption: str | None = None
    image: Any | None = None
    image_path: str | None = None
    vlm_prompt: str = "Describe the image."


@dataclass
class ScreeningConfig:
    """Thresholds and options for bulk screening and outlier selection."""

    concept_prompts: dict[str, str] = field(default_factory=dict)
    concept_vectors: dict[str, Any] = field(default_factory=dict)
    intended_concept: str | None = None
    prior_concept: str | None = None
    outlier_fraction: float = 0.10
    min_projector_gain: float = 0.50
    max_subword_ratio: float = 2.5
    max_hallucination_rate: float = 0.25
    top_k_logit_lens: int = 3
    include_projector: bool = True
    viz_outliers: bool = True


def _load_caption_items(input_path: str | Path) -> list[CaptionItem]:
    path = Path(input_path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        raw_items = parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed

    items: list[CaptionItem] = []
    for idx, rec in enumerate(raw_items):
        items.append(
            CaptionItem(
                id=str(rec.get("id", f"cap_{idx:05d}")),
                caption=str(rec["caption"]),
                target_phrases=list(rec.get("target_phrases") or []),
                clean_caption=rec.get("clean_caption"),
                image_path=rec.get("image_path"),
                vlm_prompt=str(rec.get("vlm_prompt", "Describe the image.")),
            )
        )
    return items


def _load_image_if_needed(item: CaptionItem) -> Any | None:
    if item.image is not None:
        return item.image
    if item.image_path:
        from PIL import Image

        return Image.open(item.image_path).convert("RGB")
    return None


def _compute_health_score(
    traj_dict: dict[str, Any],
    grounding_dict: dict[str, Any] | None,
    cfg: ScreeningConfig,
) -> tuple[float, list[str]]:
    """Compute a scalar health score (higher is better) and list of triggered flags."""
    flags: list[str] = []
    score = 1.0

    # 1. Subword fragmentation check
    decomps = traj_dict.get("subword_decompositions") or []
    if decomps:
        max_subwords = max(int(d["subword_count"]) for d in decomps)
        if max_subwords > cfg.max_subword_ratio:
            flags.append(f"high_subword_split:{max_subwords}")
            score -= 0.15 * (max_subwords - cfg.max_subword_ratio)

    # 2. Projector pass-through gain check
    proj = traj_dict.get("projector_gain")
    if proj:
        phrase_gains = list((proj.get("phrase_mean_gain") or {}).values())
        token_gains = proj.get("token_gains") or []
        min_gain = min(phrase_gains) if phrase_gains else (min(token_gains) if token_gains else 1.0)
        if min_gain < cfg.min_projector_gain:
            flags.append(f"low_projector_gain:{min_gain:.3f}")
            score -= (cfg.min_projector_gain - min_gain)

    # 3. Mean drift penalty (higher positive drift -> lower health)
    drift_mat = traj_dict.get("drift_matrix") or []
    if drift_mat:
        last_layer_vals = drift_mat[-1]
        mean_drift = sum(last_layer_vals) / max(len(last_layer_vals), 1)
        score -= 0.25 * max(0.0, mean_drift)

    # 4. VLM hallucination rate check
    if grounding_dict is not None:
        h_rate = float(grounding_dict.get("hallucination_rate", 0.0))
        if h_rate > cfg.max_hallucination_rate:
            flags.append(f"high_hallucination_rate:{h_rate:.2f}")
            score -= h_rate

    return round(float(score), 6), flags


def validate_caption_dataset(
    items: Sequence[CaptionItem],
    te_adapter: BaseModelAdapter,
    output_dir: str | Path,
    cfg: ScreeningConfig | None = None,
    vlm_adapter: BaseModelAdapter | None = None,
    patch_score_fn: Callable[[ForwardResult], float] | None = None,
) -> dict[str, Any]:
    """Run Pass 1 (--no-viz) screening over all captions and Pass 2 (--viz) on outliers."""
    config = cfg or ScreeningConfig()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    screened: list[dict[str, Any]] = []
    item_by_id: dict[str, CaptionItem] = {}

    # Pass 1: Fast --no-viz screening across all captions
    for item in items:
        item_by_id[item.id] = item
        traj = run_trajectory(
            adapter=te_adapter,
            text=item.caption,
            target_phrases=item.target_phrases or None,
            concept_vectors=config.concept_vectors or None,
            concept_prompts=config.concept_prompts or None,
            intended_concept=config.intended_concept,
            prior_concept=config.prior_concept,
            top_k_logit_lens=config.top_k_logit_lens,
            include_projector=config.include_projector,
            no_viz=True,
            output_dir=None,
        )
        traj_dict = traj.to_dict()

        grounding_dict: dict[str, Any] | None = None
        if vlm_adapter is not None:
            img = _load_image_if_needed(item)
            if img is not None:
                g_res = run_vision_grounding(
                    adapter=vlm_adapter,
                    image=img,
                    prompt=item.vlm_prompt,
                    target_phrases=item.target_phrases or None,
                    no_viz=True,
                    output_dir=None,
                )
                grounding_dict = g_res.to_dict()

        health_score, flags = _compute_health_score(traj_dict, grounding_dict, config)
        screened.append(
            {
                "id": item.id,
                "caption": item.caption,
                "health_score": health_score,
                "flags": flags,
                "trajectory": traj_dict,
                "grounding": grounding_dict,
            }
        )

    # Identify worst outlier_fraction (plus any flagged items up to outlier cap)
    ranked = sorted(screened, key=lambda r: r["health_score"])
    n_outliers = (
        max(1, math.ceil(len(ranked) * config.outlier_fraction))
        if ranked and config.outlier_fraction > 0
        else 0
    )
    outlier_ids = [r["id"] for r in ranked[:n_outliers]]

    # Pass 2: Optional --viz deep inspection for outliers only
    outlier_reports: list[dict[str, Any]] = []
    if config.viz_outliers and outlier_ids:
        for oid in outlier_ids:
            item = item_by_id[oid]
            o_dir = out_root / "outliers" / oid
            o_dir.mkdir(parents=True, exist_ok=True)

            traj_viz = run_trajectory(
                adapter=te_adapter,
                text=item.caption,
                target_phrases=item.target_phrases or None,
                concept_vectors=config.concept_vectors or None,
                concept_prompts=config.concept_prompts or None,
                intended_concept=config.intended_concept,
                prior_concept=config.prior_concept,
                top_k_logit_lens=config.top_k_logit_lens,
                include_projector=config.include_projector,
                no_viz=False,
                output_dir=o_dir,
            )

            causal_viz = None
            if item.clean_caption is not None and patch_score_fn is not None:
                causal_viz = run_causal_patch(
                    adapter=te_adapter,
                    clean_text=item.clean_caption,
                    corrupted_text=item.caption,
                    score_fn=patch_score_fn,
                    target_phrases=item.target_phrases or None,
                    no_viz=False,
                    output_dir=o_dir,
                )

            grounding_viz = None
            if vlm_adapter is not None:
                img = _load_image_if_needed(item)
                if img is not None:
                    grounding_viz = run_vision_grounding(
                        adapter=vlm_adapter,
                        image=img,
                        prompt=item.vlm_prompt,
                        target_phrases=item.target_phrases or None,
                        no_viz=False,
                        output_dir=o_dir,
                    )

            heatmaps: dict[str, str] = {}
            if traj_viz.heatmap_path:
                heatmaps["Trajectory Layer x Token"] = traj_viz.heatmap_path
            if causal_viz and causal_viz.attn_heatmap_path:
                heatmaps["Attention Token x Token"] = causal_viz.attn_heatmap_path
            if causal_viz and causal_viz.patch_heatmap_path:
                heatmaps["Patching Layer x Token"] = causal_viz.patch_heatmap_path
            if grounding_viz:
                for p in grounding_viz.phrases:
                    if p.heatmap_path:
                        heatmaps[f"Vision Spatial ({p.phrase})"] = p.heatmap_path

            md_path = o_dir / "report.md"
            export_markdown_report(
                title=f"Outlier Diagnostic Report — {oid}",
                trajectory=traj_viz,
                causal=causal_viz,
                grounding=grounding_viz,
                heatmap_paths=heatmaps,
                output_path=md_path,
            )
            json_path = export_json_report(
                {
                    "id": oid,
                    "trajectory": traj_viz.to_dict(),
                    "causal": causal_viz.to_dict() if causal_viz else None,
                    "grounding": grounding_viz.to_dict() if grounding_viz else None,
                },
                o_dir / "report.json",
            )
            outlier_reports.append(
                {
                    "id": oid,
                    "report_md": str(md_path),
                    "report_json": str(json_path),
                    "heatmaps": heatmaps,
                }
            )

    summary = {
        "total_captions": len(screened),
        "outlier_ids": outlier_ids,
        "viz_outliers": config.viz_outliers,
        "items": screened,
        "outlier_reports": outlier_reports,
    }
    export_json_report(summary, out_root / "screening_summary.json")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate dataset captions with xai_slm (--no-viz bulk screening + --viz outliers)."
    )
    parser.add_argument("--input", required=True, help="Path to captions JSON or JSONL file.")
    parser.add_argument("--output-dir", required=True, help="Directory to save screening reports.")
    parser.add_argument("--model-path", required=True, help="HF model path for MossQwen35Adapter.")
    parser.add_argument("--vlm-path", default=None, help="Optional HF VLM path for QwenVLMAdapter.")
    parser.add_argument("--device", default="cuda", help="Device for model loading (e.g. cuda).")
    parser.add_argument("--no-viz", action="store_true", help="Skip Pass 2 outlier visualizations.")
    parser.add_argument("--outlier-fraction", type=float, default=0.10, help="Fraction of worst items to inspect.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    from xai_slm.adapters.moss_qwen35 import MossQwen35Adapter
    from xai_slm.adapters.vlm_qwen import QwenVLMAdapter

    items = _load_caption_items(args.input)
    te_adapter = MossQwen35Adapter.from_pretrained(args.model_path, device=args.device)
    vlm_adapter = (
        QwenVLMAdapter.from_pretrained(args.vlm_path, device=args.device)
        if args.vlm_path
        else None
    )
    cfg = ScreeningConfig(
        outlier_fraction=args.outlier_fraction,
        viz_outliers=not args.no_viz,
    )
    validate_caption_dataset(
        items=items,
        te_adapter=te_adapter,
        output_dir=args.output_dir,
        cfg=cfg,
        vlm_adapter=vlm_adapter,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
