# ISSUE-001: QwenVLMAdapter Non-Square Grid Fallback and Vision Grounding Top-K Mask Ratio

Date: 2026-11-28
Status: open

## Problem
Two related spatial-grounding defects affect Module 3 (`vision_grounding`) on non-square and high-resolution images:
1. On non-square (e.g., 16:9) images, `QwenVLMAdapter` fails to recover the true post-merge `(H, W)` patch grid shape and falls back to a degenerate `(1, N)` 1D strip.
2. `run_vision_grounding()` defaults to `top_k_patches=2`, which masks only a negligible fraction (~0.2%) of total image area on high-resolution inputs, producing false `hallucinated` Visual Knockout verdicts.

## Observation
- With a 16:9 input producing a non-square number of merged vision tokens `N`, `_infer_grid_shape()` returns `(1, N)`, distorting 2D spatial attention maps and patch-to-pixel masking coordinates (`mask_image_regions()`).
- On high-resolution images with ~1,000+ merged vision patches, masking only 2 patches leaves ~99.8% of the image intact. Re-inference still generates the target phrase with minimal probability drop (`relative_drop < drop_threshold`), misclassifying grounded visual attributes as `hallucinated`.

## Root Cause
1. **Grid shape fallback & missing spatial merge division**:
   - `src/xai_slm/adapters/vlm_qwen.py:101-107`: `_infer_grid_shape()` only checks for a perfect square (`side * side == num_vision_tokens`) and otherwise returns `(1, max(num_vision_tokens, 1))`.
   - `src/xai_slm/adapters/vlm_qwen.py:358-364`: `QwenVLMAdapter._find_vision_indices()` reads `inputs["image_grid_thw"][0]` as `(int(thw[1]), int(thw[2]))` without dividing by `vision_config.spatial_merge_size` (e.g., `2` in Qwen-VL architectures), so the raw `thw` grid does not match the merged vision token count; when `image_grid_thw` is absent or not adjusted, `_infer_grid_shape()` falls back to `(1, N)`.
2. **Fixed patch count for Visual Knockout**:
   - `src/xai_slm/modules/vision_grounding.py:39-48`: `_select_top_patches()` selects a fixed `top_k_patches: int = 2` highest-attention patches regardless of total grid size.
   - `src/xai_slm/modules/vision_grounding.py:149,183-194,209-211,268`: `run_vision_grounding()` and `run_vision_grounding_batch()` propagate `top_k_patches=2` directly into `MaskRegion(patch_coords=...)`, causing insufficient visual occlusion on dense patch grids.

## Fix & Verification
- **Status**: Open — deferred for a dedicated Builder fix.
- **Proposed Fix**:
  1. In `src/xai_slm/adapters/vlm_qwen.py` (`QwenVLMAdapter._find_vision_indices()`), compute `(H, W)` directly from `inputs["image_grid_thw"] // spatial_merge_size` (reading `getattr(vision_config, "spatial_merge_size", 1)`) and validate `H * W == len(indices)` before falling back.
  2. In `src/xai_slm/modules/vision_grounding.py`, scale patch masking by area fraction (e.g., top-`p`% of total patches) instead of a fixed `top_k_patches=2` default.
- **Verification (pending)**: Add unit tests covering non-square `image_grid_thw` with `spatial_merge_size=2` and resolution-scaled knockout patch selection, then run `pytest`.
