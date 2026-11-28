"""Consumer pipeline for comparing Danbooru tagger outputs vs VLM/TE representations.

Domain-agnostic utility supporting two execution modes:
  - ``--mode tag``: Run a Danbooru tagger (e.g. ``pixai-labs/pixai-tagger-v1.0``) on a
    folder or JSONL manifest of images and write categorized tags to JSONL.
  - ``--mode align``: Measure (1) post-projector / last-layer cosine similarity between
    Danbooru tag strings and natural-language captions, (2) pairwise cosine similarity
    across prompts (e.g. artist/style separation), and (3) per-tag subword split &
    projector pass-through gain via ``xai_slm``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipelines.validate_captions import prepare_image
from xai_slm.adapters.base import BaseModelAdapter, HookConfig
from xai_slm.modules.trajectory import run_trajectory
from xai_slm.viz.report import export_json_report


def _cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < eps:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _encode_mean_vector(
    adapter: BaseModelAdapter,
    text: str,
    use_projector: bool = True,
) -> tuple[np.ndarray, bool]:
    """Return mean-pooled last-layer (or post-projector) embedding vector for ``text``."""
    last_layer = adapter.num_layers - 1
    fwd = adapter.forward_with_hooks(
        text,
        hook_cfg=HookConfig(
            layers=(last_layer,),
            collect_hidden=True,
            collect_attn=False,
            collect_logits=False,
        ),
    )
    hidden = np.asarray(fwd.hidden_states[last_layer], dtype=np.float32)
    if use_projector:
        try:
            proj = adapter.project_to_dit(hidden)
            return np.asarray(proj.projected, dtype=np.float32).mean(axis=0), True
        except (NotImplementedError, RuntimeError):
            pass
    return hidden.mean(axis=0), False


def run_pixai_tagger(
    image_paths: Sequence[str | Path],
    model_id: str = "pixai-labs/pixai-tagger-v1.0",
    max_image_size: int | None = 1280,
    alpha_bg: str = "white",
    thresholds: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Run ``pixai-labs/pixai-tagger-v1.0`` over images and return categorized tag records."""
    from PIL import Image
    from transformers import pipeline

    tagger = pipeline(
        model=model_id,
        image_processor=model_id,
        trust_remote_code=True,
    )

    records: list[dict[str, Any]] = []
    for p in image_paths:
        path = Path(p)
        with Image.open(path) as opened:
            img = prepare_image(opened.copy(), max_image_size=max_image_size, alpha_bg=alpha_bg)
        raw = tagger(img, threshold=dict(thresholds)) if thresholds else tagger(img)
        results = raw.get("results", raw) if isinstance(raw, dict) else {}

        general = dict(results.get("general") or {})
        character = dict(results.get("character") or {})
        style = dict(results.get("style") or {})
        ordered_tags = [
            tag
            for tag, _ in sorted(character.items(), key=lambda kv: -float(kv[1]))
            + sorted(style.items(), key=lambda kv: -float(kv[1]))
            + sorted(general.items(), key=lambda kv: -float(kv[1]))
        ]
        records.append(
            {
                "id": path.stem,
                "image_path": str(path),
                "tagger_model": model_id,
                "tags_by_category": results,
                "tags_list": ordered_tags,
                "tags_text": ", ".join(ordered_tags),
            }
        )
    return records


def align_tagger_vs_captions(
    records: Sequence[Mapping[str, Any]],
    te_adapter: BaseModelAdapter,
    output_dir: str | Path,
    use_projector: bool = True,
    max_tags_per_item: int = 12,
) -> dict[str, Any]:
    """Compare Danbooru tag strings vs natural-language captions in TE/Projector space."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    item_results: list[dict[str, Any]] = []
    primary_ids: list[str] = []
    primary_vecs: list[np.ndarray] = []
    used_projector_any = False

    for idx, rec in enumerate(records):
        rid = str(rec.get("id", f"item_{idx:04d}"))
        tags_text = str(rec.get("tags_text") or "").strip()
        caption = str(rec.get("caption") or "").strip()
        tags_list = list(rec.get("tags_list") or [])
        if not tags_list and tags_text:
            tags_list = [t.strip() for t in tags_text.split(",") if t.strip()]
        eval_tags = tags_list[:max_tags_per_item] if max_tags_per_item > 0 else tags_list

        # 1. Per-tag subword split & projector pass-through gain on tags_text
        tag_survival: list[dict[str, Any]] = []
        if tags_text:
            traj = run_trajectory(
                adapter=te_adapter,
                text=tags_text,
                target_phrases=eval_tags or None,
                top_k_logit_lens=0,
                include_projector=use_projector,
                no_viz=True,
                output_dir=None,
            )
            gain_map = traj.projector_gain.phrase_mean_gain if traj.projector_gain else {}
            for decomp in traj.subword_decompositions:
                tag_survival.append(
                    {
                        "tag": decomp.phrase,
                        "subword_count": decomp.subword_count,
                        "tokens": decomp.tokens,
                        "projector_gain": (
                            round(float(gain_map[decomp.phrase]), 4)
                            if decomp.phrase in gain_map
                            else None
                        ),
                    }
                )

        # 2. Embedding alignment between tags_text and natural-language caption
        tag_vec: np.ndarray | None = None
        cap_vec: np.ndarray | None = None
        tag_vs_cap_cos: float | None = None

        if tags_text:
            tag_vec, p_used = _encode_mean_vector(te_adapter, tags_text, use_projector=use_projector)
            used_projector_any = used_projector_any or p_used
        if caption:
            cap_vec, p_used = _encode_mean_vector(te_adapter, caption, use_projector=use_projector)
            used_projector_any = used_projector_any or p_used
        if tag_vec is not None and cap_vec is not None:
            tag_vs_cap_cos = round(_cosine(tag_vec, cap_vec), 6)

        rep_vec = cap_vec if cap_vec is not None else tag_vec
        if rep_vec is not None:
            primary_ids.append(rid)
            primary_vecs.append(rep_vec)

        item_results.append(
            {
                "id": rid,
                "tags_text": tags_text,
                "caption": caption,
                "tag_vs_caption_cosine": tag_vs_cap_cos,
                "tag_survival": tag_survival,
            }
        )

    # 3. Pairwise cosine similarity matrix across items (e.g., artist/style separation)
    n = len(primary_vecs)
    pairwise_matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            pairwise_matrix[i, j] = _cosine(primary_vecs[i], primary_vecs[j])

    summary = {
        "count": len(item_results),
        "used_projector": used_projector_any,
        "items": item_results,
        "pairwise_ids": primary_ids,
        "pairwise_cosine_matrix": np.round(pairwise_matrix, 6).tolist(),
    }
    export_json_report(summary, out_root / "alignment_summary.json")

    # Human-readable Markdown summary
    md_lines = [
        "# Danbooru Tagger vs Caption Alignment Report",
        "",
        f"- **Items**: {len(item_results)}",
        f"- **Embedding Space**: `{'post-projector (text_embedder)' if used_projector_any else 'TE last-layer hidden'}`",
        "",
        "## Per-Item Alignment",
        "| ID | Tag vs Caption Cosine | Tags Checked | Mean Subword Count |",
        "|---|---:|---:|---:|",
    ]
    for item in item_results:
        cos_str = f"{item['tag_vs_caption_cosine']:.4f}" if item["tag_vs_caption_cosine"] is not None else "N/A"
        surv = item["tag_survival"]
        mean_sw = (
            f"{sum(t['subword_count'] for t in surv) / len(surv):.2f}"
            if surv
            else "N/A"
        )
        md_lines.append(f"| `{item['id']}` | {cos_str} | {len(surv)} | {mean_sw} |")
    md_lines.append("")
    (out_root / "alignment_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _write_jsonl(records: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Danbooru tagger extraction or TE/Projector alignment comparison."
    )
    parser.add_argument("--mode", choices=("tag", "align"), required=True)
    parser.add_argument("--input", required=True, help="Image dir/manifest (tag) or paired JSONL (align).")
    parser.add_argument("--output", required=True, help="Output JSONL path (tag) or output dir (align).")
    parser.add_argument(
        "--tagger-model",
        default="pixai-labs/pixai-tagger-v1.0",
        help="HF Danbooru tagger model ID for --mode tag.",
    )
    parser.add_argument("--model-path", default=None, help="HF Qwen TE path for --mode align.")
    parser.add_argument("--projector-path", default=None, help="Optional MOSS safetensors path for text_embedder.proj.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-image-size", type=int, default=1280)
    parser.add_argument("--alpha-bg", choices=("white", "black", "gray"), default="white")
    parser.add_argument("--max-tags", type=int, default=12)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode == "tag":
        in_path = Path(args.input)
        if in_path.is_dir():
            exts = {".png", ".jpg", ".jpeg", ".webp"}
            image_paths = sorted(p for p in in_path.iterdir() if p.suffix.lower() in exts)
        else:
            rows = _read_jsonl(in_path)
            image_paths = [Path(r["image_path"]) for r in rows if r.get("image_path")]
        records = run_pixai_tagger(
            image_paths=image_paths,
            model_id=args.tagger_model,
            max_image_size=args.max_image_size,
            alpha_bg=args.alpha_bg,
        )
        _write_jsonl(records, args.output)
        return 0

    if not args.model_path:
        raise ValueError("--model-path is required when --mode align is used.")
    from xai_slm.adapters.moss_qwen35 import MossQwen35Adapter

    rows = _read_jsonl(args.input)
    te_adapter = MossQwen35Adapter.from_pretrained(
        args.model_path,
        projector_path=args.projector_path,
        device=args.device,
    )
    align_tagger_vs_captions(
        records=rows,
        te_adapter=te_adapter,
        output_dir=args.output,
        use_projector=args.projector_path is not None,
        max_tags_per_item=args.max_tags,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
