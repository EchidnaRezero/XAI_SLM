"""JSON metrics and Markdown summary report exporters for XAI_SLM."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def export_json_report(data: Any, output_path: str | Path) -> Path:
    """Write structured diagnostic metrics to a UTF-8 JSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = data.to_dict() if hasattr(data, "to_dict") else data
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return out


def _tag_caption_grounding(caption: str, phrases: list[dict[str, Any]]) -> str:
    """Annotate phrases in a caption with [GROUNDED] or [HALLUCINATED] tags."""
    tagged = caption
    for p in phrases:
        phrase = p["phrase"]
        badge = "🟢GROUNDED" if p["label"] == "grounded" else "🔴HALLUCINATED"
        if phrase in tagged:
            tagged = tagged.replace(phrase, f"`{phrase}`[{badge}]", 1)
    return tagged


def export_markdown_report(
    title: str,
    trajectory: Any | None = None,
    causal: Any | None = None,
    grounding: Any | None = None,
    heatmap_paths: Mapping[str, str | Path] | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Build (and optionally write) a concise, fact-first Markdown diagnostic summary."""
    lines: list[str] = [f"# {title}", ""]

    if trajectory is not None:
        t_dict = trajectory.to_dict() if hasattr(trajectory, "to_dict") else trajectory
        lines.append("## Module 1 — Layer-wise Concept Trajectory")
        lines.append("")
        lines.append(f"- **Text**: `{t_dict.get('text', '')}`")
        lines.append(f"- **Tokens ({len(t_dict.get('tokens', []))})**: `{t_dict.get('tokens', [])}`")
        lines.append(f"- **Drift Metric**: `{t_dict.get('drift_metric_name', '')}`")
        lines.append("")

        decomps = t_dict.get("subword_decompositions") or []
        if decomps:
            lines.append("### Subword Decomposition")
            lines.append("| Phrase | Subword Count | Tokens |")
            lines.append("|---|---:|---|")
            for item in decomps:
                toks = ", ".join(f"`{t}`" for t in item["tokens"])
                lines.append(f"| `{item['phrase']}` | {item['subword_count']} | {toks} |")
            lines.append("")

        proj = t_dict.get("projector_gain")
        if proj and proj.get("phrase_mean_gain"):
            lines.append("### Projector Pass-Through Gain")
            lines.append("| Phrase | Mean Gain (`‖P(x)‖ / ‖x‖`) | Mean Output Norm (`‖P(x)‖`) |")
            lines.append("|---|---:|---:|")
            for phrase, gain in proj["phrase_mean_gain"].items():
                out_norm = proj.get("phrase_mean_output_norm", {}).get(phrase, 0.0)
                lines.append(f"| `{phrase}` | {gain:.4f} | {out_norm:.4f} |")
            lines.append("")

        lens = t_dict.get("logit_lens") or {}
        if lens:
            lines.append("### Logit Lens (Top-1 per Layer)")
            for phrase, steps in lens.items():
                summary = ", ".join(
                    f"L{s['layer']}:`{s['top_tokens'][0]['token']}`({s['top_tokens'][0]['prob']:.2f})"
                    for s in steps
                    if s.get("top_tokens")
                )
                lines.append(f"- **`{phrase}`**: {summary}")
            lines.append("")

    if causal is not None:
        c_dict = causal.to_dict() if hasattr(causal, "to_dict") else causal
        lines.append("## Module 2 — Token Flow & Causal Patching")
        lines.append("")

        patch = c_dict.get("activation_patch")
        if patch:
            best = patch.get("best_site", {})
            lines.append("### Activation Patching Summary")
            lines.append(
                f"- **Clean Score**: `{patch['clean_score']:.4f}` | "
                f"**Corrupted Score**: `{patch['corrupted_score']:.4f}`"
            )
            lines.append(
                f"- **Best Site**: Layer `L{best.get('layer')}`, Token `{best.get('token')}` "
                f"(idx `{best.get('token_idx')}`), Recovery `{best.get('recovery', 0.0):.4f}`"
            )
            lines.append("")

        grad = c_dict.get("grad_input")
        if grad:
            lines.append("### Gradient x Input Attribution")
            sinks = grad.get("sink_candidates") or []
            if sinks:
                lines.append("| Sink Candidate Token | Index | Attention Mass | Grad x Input Share |")
                lines.append("|---|---:|---:|---:|")
                for s in sinks:
                    lines.append(
                        f"| `{s['token']}` | {s['token_idx']} | "
                        f"{s['attention_mass']:.4f} | {s['grad_input_share']:.4f} |"
                    )
            else:
                lines.append("- No high-attention / low-attribution Sink candidates flagged.")
            lines.append("")

    if grounding is not None:
        g_dict = grounding.to_dict() if hasattr(grounding, "to_dict") else grounding
        g_phrases = g_dict.get("phrases") or []
        lines.append("## Module 3 — VLM Vision-Text Grounding & Visual Knockout")
        lines.append("")
        lines.append(f"- **Prompt**: `{g_dict.get('prompt', '')}`")
        lines.append(
            f"- **Tagged Caption**: {_tag_caption_grounding(g_dict.get('generated_text', ''), g_phrases)}"
        )
        lines.append(
            f"- **Summary**: Grounded `{g_dict.get('grounded_count', 0)}` | "
            f"Hallucinated `{g_dict.get('hallucinated_count', 0)}` | "
            f"Hallucination Rate `{g_dict.get('hallucination_rate', 0.0):.2%}`"
        )
        lines.append("")
        if g_phrases:
            lines.append("### Visual Knockout Before / After Comparison")
            lines.append("| Phrase | Label | Prob Before | Prob After | Rel Drop | Present After | Masked Caption |")
            lines.append("|---|---|---:|---:|---:|---|---|")
            for p in g_phrases:
                badge = "GROUNDED" if p["label"] == "grounded" else "HALLUCINATED"
                lines.append(
                    f"| `{p['phrase']}` | **{badge}** | {p['prob_before']:.4f} | "
                    f"{p['prob_after']:.4f} | {p['relative_drop']:.2%} | "
                    f"{p['present_after']} | `{p['masked_caption']}` |"
                )
            lines.append("")

    if heatmap_paths:
        lines.append("## Heatmaps")
        lines.append("")
        for label, path in heatmap_paths.items():
            lines.append(f"- **{label}**: `{Path(path).name}`")
        lines.append("")

    content = "\n".join(lines).rstrip() + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    return content
