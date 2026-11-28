"""Consumer pipeline for bulk VLM caption generation (vLLM) and rule-based normalization.

Two execution modes:
  - ``--mode normalize`` (local CPU, zero extra deps): applies Stage 1-confirmed rules
    (fixed anchor injection, weak/banned phrase replacement, forbidden term removal) to
    an existing caption JSONL file.
  - ``--mode generate`` (Colab GPU with ``vllm``): generates natural-language captions in
    batches for a folder/manifest of images and immediately applies normalization rules.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass
class CaptionNormalizationRules:
    """Rulebook derived from Stage 1 pre-validation."""

    required_anchors: list[str] = field(default_factory=list)
    anchor_position: str = "prefix"  # "prefix" | "suffix"
    replacements: dict[str, str] = field(default_factory=dict)
    forbidden_terms: list[str] = field(default_factory=list)
    separator: str = ", "

    @classmethod
    def from_json(cls, path: str | Path) -> "CaptionNormalizationRules":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            required_anchors=list(data.get("required_anchors") or []),
            anchor_position=str(data.get("anchor_position", "prefix")),
            replacements=dict(data.get("replacements") or {}),
            forbidden_terms=list(data.get("forbidden_terms") or []),
            separator=str(data.get("separator", ", ")),
        )


def _clean_whitespace_and_punctuation(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"(,\s*){2,}", ", ", text)
    return text.strip(" ,;")


def normalize_caption(
    caption: str,
    rules: CaptionNormalizationRules,
) -> tuple[str, dict[str, list[str]]]:
    """Apply Stage 1 normalization rules to a single caption and return (normalized, audit_diff)."""
    text = caption
    replaced_log: list[str] = []
    removed_log: list[str] = []
    added_anchors: list[str] = []

    # 1. Replace discouraged/weak terms with approved natural-language equivalents
    for src, dst in rules.replacements.items():
        if not src:
            continue
        pattern = re.compile(re.escape(src), flags=re.IGNORECASE)
        if pattern.search(text):
            text = pattern.sub(dst, text)
            replaced_log.append(f"{src} -> {dst}")

    # 2. Strip forbidden terms (hallucination-prone or attenuated tags)
    for term in rules.forbidden_terms:
        if not term:
            continue
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", flags=re.IGNORECASE)
        if pattern.search(text):
            text = pattern.sub("", text)
            removed_log.append(term)

    text = _clean_whitespace_and_punctuation(text)

    # 3. Force-inject missing required anchors
    missing = [a for a in rules.required_anchors if a and a.lower() not in text.lower()]
    if missing:
        added_anchors.extend(missing)
        anchor_block = rules.separator.join(missing)
        if not text:
            text = anchor_block
        elif rules.anchor_position == "suffix":
            text = f"{text}{rules.separator}{anchor_block}"
        else:
            text = f"{anchor_block}{rules.separator}{text}"

    text = _clean_whitespace_and_punctuation(text)
    audit = {
        "added_anchors": added_anchors,
        "replaced": replaced_log,
        "removed": removed_log,
    }
    return text, audit


def normalize_caption_records(
    records: Sequence[Mapping[str, Any]],
    rules: CaptionNormalizationRules,
) -> list[dict[str, Any]]:
    """Normalize a list of caption dicts, preserving ``raw_caption`` and adding ``norm_audit``."""
    out: list[dict[str, Any]] = []
    for rec in records:
        raw = str(rec.get("caption", ""))
        normalized, audit = normalize_caption(raw, rules)
        item = dict(rec)
        item["raw_caption"] = raw
        item["caption"] = normalized
        item["norm_audit"] = audit
        out.append(item)
    return out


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


def generate_captions_vllm(
    image_paths: Sequence[str | Path],
    model_name: str,
    prompt: str = "Describe this image in clear, factual natural language.",
    batch_size: int = 16,
    max_tokens: int = 128,
    temperature: float = 0.0,
    max_image_size: int | None = None,
    alpha_bg: str = "white",
    rules: CaptionNormalizationRules | None = None,
    **llm_kwargs: Any,
) -> list[dict[str, Any]]:
    """Bulk-generate VLM captions using vLLM (intended for Colab GPU environments)."""
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_name, **llm_kwargs)
    sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)

    records: list[dict[str, Any]] = []
    paths = [Path(p) for p in image_paths]
    for start in range(0, len(paths), max(batch_size, 1)):
        batch_paths = paths[start : start + batch_size]
        inputs = []
        for p in batch_paths:
            with Image.open(p) as opened:
                img = prepare_image(
                    opened.copy(),
                    max_image_size=max_image_size,
                    alpha_bg=alpha_bg,
                )
            inputs.append({"prompt": prompt, "multi_modal_data": {"image": img}})
        outputs = llm.generate(inputs, sampling_params=sampling)
        for p, out in zip(batch_paths, outputs):
            caption = out.outputs[0].text.strip() if out.outputs else ""
            records.append(
                {
                    "id": p.stem,
                    "image_path": str(p),
                    "caption": caption,
                }
            )

    if rules is not None:
        records = normalize_caption_records(records, rules)
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bulk VLM caption generation (vLLM) and rule-based caption normalization."
    )
    parser.add_argument(
        "--mode",
        choices=("normalize", "generate"),
        required=True,
        help="'normalize' runs locally on CPU; 'generate' runs vLLM on GPU.",
    )
    parser.add_argument("--input", required=True, help="JSONL file (normalize) or image directory (generate).")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--rules", default=None, help="Optional JSON normalization rulebook path.")
    parser.add_argument("--model", default=None, help="HF/vLLM model name (required for --mode generate).")
    parser.add_argument("--prompt", default="Describe this image in clear, factual natural language.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=None,
        help="Optional max longest-side pixel size for downscaling input images (e.g. 1280).",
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
    rules = CaptionNormalizationRules.from_json(args.rules) if args.rules else CaptionNormalizationRules()

    if args.mode == "normalize":
        records = _read_jsonl(args.input)
        normalized = normalize_caption_records(records, rules)
        _write_jsonl(normalized, args.output)
        return 0

    if not args.model:
        raise ValueError("--model is required when --mode generate is used.")
    in_dir = Path(args.input)
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    image_paths = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in exts)
    records = generate_captions_vllm(
        image_paths=image_paths,
        model_name=args.model,
        prompt=args.prompt,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        max_image_size=args.max_image_size,
        alpha_bg=args.alpha_bg,
        rules=rules,
    )
    _write_jsonl(records, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
