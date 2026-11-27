"""Heatmap renderers for Phase 1 (Layer x Token and Token x Token).

Uses matplotlib (Agg backend) when installed; falls back to a Pillow (PIL) PNG
renderer on minimal CPU-only Python environments without matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _normalize_matrix(matrix: np.ndarray, vmin: float | None, vmax: float | None) -> tuple[np.ndarray, float, float]:
    arr = np.asarray(matrix, dtype=np.float32)
    lo = float(np.min(arr)) if vmin is None else float(vmin)
    hi = float(np.max(arr)) if vmax is None else float(vmax)
    if abs(hi - lo) < 1e-8:
        norm = np.zeros_like(arr, dtype=np.float32)
    else:
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return norm, lo, hi


def _colormap_rgb(norm_matrix: np.ndarray, cmap: str = "viridis") -> np.ndarray:
    """Map [0, 1] matrix to uint8 RGB image using a smooth piecewise-linear palette."""
    if cmap == "coolwarm":
        anchors = np.array(
            [
                [59, 76, 192],
                [221, 221, 221],
                [180, 4, 38],
            ],
            dtype=np.float32,
        )
    else:
        # Viridis-like 5-stop palette
        anchors = np.array(
            [
                [68, 1, 84],
                [59, 82, 139],
                [33, 145, 140],
                [94, 201, 98],
                [253, 231, 37],
            ],
            dtype=np.float32,
        )

    n_stops = len(anchors) - 1
    scaled = norm_matrix * n_stops
    idx0 = np.clip(np.floor(scaled).astype(np.int32), 0, n_stops - 1)
    frac = (scaled - idx0)[..., None]
    rgb = (1.0 - frac) * anchors[idx0] + frac * anchors[idx0 + 1]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _render_with_matplotlib(
    matrix: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    output_path: Path,
    title: str,
    x_title: str,
    y_title: str,
    value_label: str,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, cols = matrix.shape
    fig_w = max(6.0, min(18.0, cols * 0.65 + 2.5))
    fig_h = max(4.0, min(14.0, rows * 0.45 + 2.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=130)

    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)

    ax.set_xticks(range(cols))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(rows))
    ax.set_yticklabels(y_labels, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(value_label, fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="png")
    plt.close(fig)
    return output_path


def _render_with_pil(
    matrix: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    output_path: Path,
    title: str,
    cmap: str,
    vmin: float | None,
    vmax: float | None,
) -> Path:
    from PIL import Image, ImageDraw

    norm, lo, hi = _normalize_matrix(matrix, vmin=vmin, vmax=vmax)
    rgb_cells = _colormap_rgb(norm, cmap=cmap)

    rows, cols = matrix.shape
    cell_w, cell_h = 44, 28
    margin_left, margin_top, margin_right, margin_bottom = 90, 44, 30, 72

    img_w = margin_left + cols * cell_w + margin_right
    img_h = margin_top + rows * cell_h + margin_bottom
    canvas = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw.text((12, 12), f"{title}  [{lo:.3f}, {hi:.3f}]", fill=(20, 20, 20))

    for r in range(rows):
        y0 = margin_top + r * cell_h
        draw.text((8, y0 + 6), str(y_labels[r])[:12], fill=(30, 30, 30))
        for c in range(cols):
            x0 = margin_left + c * cell_w
            color = tuple(int(v) for v in rgb_cells[r, c])
            draw.rectangle([x0, y0, x0 + cell_w - 2, y0 + cell_h - 2], fill=color)

    for c in range(cols):
        x0 = margin_left + c * cell_w
        label = str(x_labels[c])[:7]
        draw.text((x0 + 2, margin_top + rows * cell_h + 8), label, fill=(30, 30, 30))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def _render_heatmap(
    matrix: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    output_path: str | Path,
    title: str,
    x_title: str,
    y_title: str,
    value_label: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix for heatmap, got shape {arr.shape}.")
    out = Path(output_path)
    try:
        return _render_with_matplotlib(
            matrix=arr,
            x_labels=x_labels,
            y_labels=y_labels,
            output_path=out,
            title=title,
            x_title=x_title,
            y_title=y_title,
            value_label=value_label,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
    except ImportError:
        return _render_with_pil(
            matrix=arr,
            x_labels=x_labels,
            y_labels=y_labels,
            output_path=out,
            title=title,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )


def render_layer_token_heatmap(
    matrix: np.ndarray,
    tokens: Sequence[str],
    layers: Sequence[int],
    output_path: str | Path,
    title: str = "Layer x Token Heatmap",
    value_label: str = "score",
    cmap: str = "coolwarm",
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    """Render a Layer (rows) x Token (cols) heatmap PNG for Module 1 or Module 2."""
    y_labels = [f"L{int(l)}" for l in layers]
    return _render_heatmap(
        matrix=matrix,
        x_labels=tokens,
        y_labels=y_labels,
        output_path=output_path,
        title=title,
        x_title="Tokens",
        y_title="Layers",
        value_label=value_label,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )


def render_token_token_heatmap(
    matrix: np.ndarray,
    tokens: Sequence[str],
    output_path: str | Path,
    title: str = "Token x Token Attention Heatmap",
    value_label: str = "attention",
    cmap: str = "viridis",
    vmin: float | None = 0.0,
    vmax: float | None = None,
) -> Path:
    """Render a Token (target rows) x Token (source cols) attention heatmap PNG."""
    return _render_heatmap(
        matrix=matrix,
        x_labels=tokens,
        y_labels=tokens,
        output_path=output_path,
        title=title,
        x_title="Attended Source Token",
        y_title="Target Token",
        value_label=value_label,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )


def _to_rgb_uint8(image: object) -> np.ndarray:
    if isinstance(image, np.ndarray):
        arr = image
    elif hasattr(image, "convert"):
        arr = np.asarray(image.convert("RGB"))
    else:
        arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def render_image_spatial_heatmap(
    image: object,
    spatial_map: np.ndarray,
    output_path: str | Path,
    title: str = "Image Spatial Attention Overlay",
    alpha: float = 0.5,
    cmap: str = "viridis",
    mask_boxes: Sequence[tuple[float, float, float, float]] | None = None,
) -> Path:
    """Render a 2D vision attention heatmap overlaid on the original image."""
    img_rgb = _to_rgb_uint8(image)
    arr = np.asarray(spatial_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D spatial_map, got shape {arr.shape}.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    height, width = img_rgb.shape[:2]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=130)
        ax.imshow(img_rgb)
        im = ax.imshow(
            arr,
            cmap=cmap,
            alpha=float(np.clip(alpha, 0.0, 1.0)),
            extent=(0, width, height, 0),
            interpolation="bilinear",
        )
        if mask_boxes:
            for x1, y1, x2, y2 in mask_boxes:
                rect = patches.Rectangle(
                    (x1 * width, y1 * height),
                    (x2 - x1) * width,
                    (y2 - y1) * height,
                    linewidth=2.0,
                    edgecolor="red",
                    facecolor="none",
                    linestyle="--",
                )
                ax.add_patch(rect)
        ax.set_title(title, fontsize=10, pad=8)
        ax.axis("off")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("vision attn", fontsize=8)
        fig.tight_layout()
        fig.savefig(out, format="png")
        plt.close(fig)
        return out
    except ImportError:
        from PIL import Image, ImageDraw

        norm, _, _ = _normalize_matrix(arr, vmin=None, vmax=None)
        heat_rgb = _colormap_rgb(norm, cmap=cmap)
        heat_img = Image.fromarray(heat_rgb).resize((width, height), resample=Image.BILINEAR)
        base_img = Image.fromarray(img_rgb)
        blended = Image.blend(base_img, heat_img, alpha=float(np.clip(alpha, 0.0, 1.0)))
        draw = ImageDraw.Draw(blended)
        if mask_boxes:
            for x1, y1, x2, y2 in mask_boxes:
                draw.rectangle(
                    [x1 * width, y1 * height, x2 * width, y2 * height],
                    outline=(220, 30, 30),
                    width=2,
                )
        draw.text((8, 8), title, fill=(255, 255, 255))
        blended.save(out, format="PNG")
        return out
