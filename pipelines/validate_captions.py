"""Consumer pipeline for sample/batch caption XAI audit (--no-viz) and outlier deep inspection (--viz).

Imports core diagnostic modules from ``xai_slm`` without embedding dataset-specific
rules. Supports:
  - Stage 1: Vocabulary / trigger / format pre-validation against a Frozen DiT TE.
  - Stage 4: Sample/suspect-subset ``--no-viz`` XAI audit (TE-only or VLM-only) +
    automatic ``--viz`` deep inspection for the worst ``outlier_fraction`` (default 10%).
"""

from __future__ import annotations

import argparse
import json
import math
import re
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
from xai_slm.modules.trajectory import TrajectoryResult, run_trajectory
from xai_slm.modules.vision_grounding import VisionGroundingResult, run_vision_grounding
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
    """Thresholds and options for sample/batch XAI audit and outlier selection."""

    concept_prompts: dict[str, str] = field(default_factory=dict)
    concept_vectors: dict[str, Any] = field(default_factory=dict)
    intended_concept: str | None = None
    prior_concept: str | None = None
    outlier_fraction: float = 0.10
    min_projector_gain: float = 0.50
    max_subword_ratio: float = 2.5
    max_hallucination_rate: float = 0.25
    top_k_logit_lens: int = 3
    max_phrases: int = 4
    max_image_size: int | None = None
    alpha_bg: str = "white"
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


_ALPHA_BG_COLORS: dict[str, tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "gray": (128, 128, 128),
}


def prepare_image(
    image: Any,
    max_image_size: int | None = None,
    alpha_bg: str = "white",
) -> Any:
    """Composite transparent PIL images onto a solid background and optionally downscale."""
    if not hasattr(image, "convert") or not hasattr(image, "size"):
        return image

    from PIL import Image

    img = image
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in getattr(img, "info", {})
    )
    if has_alpha:
        bg_rgb = _ALPHA_BG_COLORS.get(alpha_bg.lower())
        if bg_rgb is None:
            raise ValueError(
                f"Unsupported alpha_bg={alpha_bg!r}. Choose from {tuple(_ALPHA_BG_COLORS)}."
            )
        rgba = img.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
        img = Image.alpha_composite(canvas, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")

    if max_image_size is not None and max_image_size > 0:
        w, h = img.size
        longest = max(w, h)
        if longest > max_image_size:
            scale = max_image_size / float(longest)
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
            img = img.resize(new_size, resample=resample)
    return img


def _load_image_if_needed(
    item: CaptionItem,
    max_image_size: int | None = None,
    alpha_bg: str = "white",
) -> Any | None:
    if item.image is not None:
        return prepare_image(item.image, max_image_size=max_image_size, alpha_bg=alpha_bg)
    if item.image_path:
        from PIL import Image

        with Image.open(item.image_path) as opened:
            return prepare_image(opened.copy(), max_image_size=max_image_size, alpha_bg=alpha_bg)
    return None


def _compute_health_score(
    traj_dict: dict[str, Any] | None,
    grounding_dict: dict[str, Any] | None,
    cfg: ScreeningConfig,
) -> tuple[float, list[str]]:
    """Compute a scalar health score (higher is better) and list of triggered flags."""
    flags: list[str] = []
    score = 1.0

    if traj_dict is not None:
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


def _render_cached_trajectory_heatmap(
    traj: TrajectoryResult,
    output_dir: Path,
) -> str:
    """Render Layer x Token heatmap from a cached Pass 1 TrajectoryResult without re-running the model."""
    from xai_slm.viz.heatmaps import render_layer_token_heatmap

    out_path = output_dir / "trajectory_layer_token_heatmap.png"
    saved = render_layer_token_heatmap(
        matrix=traj.drift_matrix,
        tokens=traj.tokens,
        layers=traj.layers,
        output_path=out_path,
        title=f"Layer x Token Trajectory ({traj.drift_metric_name})",
        value_label=traj.drift_metric_name,
    )
    traj.heatmap_path = str(saved)
    return traj.heatmap_path


def _render_cached_grounding_heatmaps(
    grounding: VisionGroundingResult,
    image: Any,
    output_dir: Path,
) -> dict[str, str]:
    """Render Image Spatial heatmaps from a cached Pass 1 VisionGroundingResult without re-running VLM."""
    from xai_slm.viz.heatmaps import render_image_spatial_heatmap

    rendered: dict[str, str] = {}
    for idx, phrase_res in enumerate(grounding.phrases):
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", phrase_res.phrase).strip("_") or f"phrase_{idx}"
        out_path = output_dir / f"grounding_spatial_{idx:02d}_{safe_slug}.png"
        saved = render_image_spatial_heatmap(
            image=image,
            spatial_map=phrase_res.spatial_attn_map,
            output_path=out_path,
            title=f"Vision Grounding: '{phrase_res.phrase}' [{phrase_res.label.upper()}]",
            mask_boxes=[phrase_res.knockout_bbox],
        )
        phrase_res.heatmap_path = str(saved)
        rendered[f"Vision Spatial ({phrase_res.phrase})"] = phrase_res.heatmap_path
    return rendered


def validate_caption_dataset(
    items: Sequence[CaptionItem],
    te_adapter: BaseModelAdapter | None = None,
    output_dir: str | Path = ".",
    cfg: ScreeningConfig | None = None,
    vlm_adapter: BaseModelAdapter | None = None,
    patch_score_fn: Callable[[ForwardResult], float] | None = None,
) -> dict[str, Any]:
    """Run Pass 1 (--no-viz) screening over all captions and Pass 2 (--viz) on outliers.

    Supports TE-only, VLM-only, or combined runs. Pass 2 reuses Pass 1 trajectory and
    grounding results so models are not re-evaluated just to render outlier heatmaps.
    """
    if te_adapter is None and vlm_adapter is None:
        raise ValueError("At least one of te_adapter or vlm_adapter must be provided.")

    config = cfg or ScreeningConfig()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    screened: list[dict[str, Any]] = []
    item_by_id: dict[str, CaptionItem] = {}
    traj_by_id: dict[str, TrajectoryResult] = {}
    grounding_by_id: dict[str, VisionGroundingResult] = {}

    # Pass 1: Fast --no-viz screening across all captions
    for item in items:
        item_by_id[item.id] = item
        traj_dict: dict[str, Any] | None = None
        if te_adapter is not None:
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
            traj_by_id[item.id] = traj
            traj_dict = traj.to_dict()

        grounding_dict: dict[str, Any] | None = None
        if vlm_adapter is not None:
            img = _load_image_if_needed(
                item,
                max_image_size=config.max_image_size,
                alpha_bg=config.alpha_bg,
            )
            if img is not None:
                g_res = run_vision_grounding(
                    adapter=vlm_adapter,
                    image=img,
                    prompt=item.vlm_prompt,
                    target_phrases=item.target_phrases or None,
                    max_phrases=config.max_phrases,
                    no_viz=True,
                    output_dir=None,
                )
                grounding_by_id[item.id] = g_res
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

    # Pass 2: Optional --viz deep inspection for outliers only (reuses Pass 1 results)
    outlier_reports: list[dict[str, Any]] = []
    if config.viz_outliers and outlier_ids:
        for oid in outlier_ids:
            item = item_by_id[oid]
            o_dir = out_root / "outliers" / oid
            o_dir.mkdir(parents=True, exist_ok=True)

            heatmaps: dict[str, str] = {}

            traj_viz = traj_by_id.get(oid)
            if traj_viz is not None:
                heatmaps["Trajectory Layer x Token"] = _render_cached_trajectory_heatmap(
                    traj_viz, o_dir
                )

            causal_viz = None
            if te_adapter is not None and item.clean_caption is not None and patch_score_fn is not None:
                causal_viz = run_causal_patch(
                    adapter=te_adapter,
                    clean_text=item.clean_caption,
                    corrupted_text=item.caption,
                    score_fn=patch_score_fn,
                    target_phrases=item.target_phrases or None,
                    no_viz=False,
                    output_dir=o_dir,
                )
                if causal_viz.attn_heatmap_path:
                    heatmaps["Attention Token x Token"] = causal_viz.attn_heatmap_path
                if causal_viz.patch_heatmap_path:
                    heatmaps["Patching Layer x Token"] = causal_viz.patch_heatmap_path

            grounding_viz = grounding_by_id.get(oid)
            if grounding_viz is not None:
                img = _load_image_if_needed(
                    item,
                    max_image_size=config.max_image_size,
                    alpha_bg=config.alpha_bg,
                )
                if img is not None:
                    heatmaps.update(_render_cached_grounding_heatmaps(grounding_viz, img, o_dir))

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
                    "trajectory": traj_viz.to_dict() if traj_viz is not None else None,
                    "causal": causal_viz.to_dict() if causal_viz is not None else None,
                    "grounding": grounding_viz.to_dict() if grounding_viz is not None else None,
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
        description="Audit sample/batch captions with xai_slm (--no-viz scoring + --viz outliers)."
    )
    parser.add_argument("--input", required=True, help="Path to captions JSON or JSONL file.")
    parser.add_argument("--output-dir", required=True, help="Directory to save screening reports.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional HF model path for MossQwen35Adapter (TE-only or combined).",
    )
    parser.add_argument(
        "--projector-path",
        default=None,
        help="Optional MOSS DiT safetensors file/dir to load text_embedder.proj for pass-through gain.",
    )
    parser.add_argument(
        "--vlm-path",
        default=None,
        help="Optional HF VLM path for QwenVLMAdapter (VLM-only or combined).",
    )
    parser.add_argument("--device", default="cuda", help="Device for model loading (e.g. cuda).")
    parser.add_argument("--no-viz", action="store_true", help="Skip Pass 2 outlier visualizations.")
    parser.add_argument("--outlier-fraction", type=float, default=0.10, help="Fraction of worst items to inspect.")
    parser.add_argument(
        "--max-phrases",
        type=int,
        default=4,
        help="Maximum number of phrases per image for VLM Visual Knockout (default: 4).",
    )
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=None,
        help="Optional max longest-side pixel size for downscaling VLM input images (e.g. 1280).",
    )
    parser.add_argument(
        "--alpha-bg",
        choices=("white", "black", "gray"),
        default="white",
        help="Solid background color used when compositing transparent RGBA/LA/P images (default: white).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.model_path and not args.vlm_path:
        raise ValueError("At least one of --model-path or --vlm-path must be provided.")

    from xai_slm.adapters.moss_qwen35 import MossQwen35Adapter
    from xai_slm.adapters.vlm_qwen import QwenVLMAdapter

    items = _load_caption_items(args.input)
    te_adapter = (
        MossQwen35Adapter.from_pretrained(
            args.model_path,
            projector_path=args.projector_path,
            device=args.device,
        )
        if args.model_path
        else None
    )
    vlm_adapter = (
        QwenVLMAdapter.from_pretrained(args.vlm_path, device=args.device)
        if args.vlm_path
        else None
    )
    cfg = ScreeningConfig(
        outlier_fraction=args.outlier_fraction,
        max_phrases=args.max_phrases,
        max_image_size=args.max_image_size,
        alpha_bg=args.alpha_bg,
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
