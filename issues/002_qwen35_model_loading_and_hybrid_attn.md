# ISSUE-002: Qwen3_5Model AutoModelForCausalLM Silent Random Init and Hybrid None Attentions

Date: 2026-11-28
Status: resolved

## Problem
1. Loading `Qwen3_5Model` checkpoints (whose text-decoder weights are stored under `language_model.layers.*`) via `AutoModelForCausalLM.from_pretrained()` silently left decoder layers randomly initialized (`MISSING` keys).
2. `_resolve_layers()` failed to locate decoder blocks on nested `language_model.layers` layouts.
3. On Qwen3.5 hybrid GatedDeltaNet + Full-Attention architectures, `output_attentions=True` returns `None` for linear-attention layers (only every 4th full-attention layer returns a `[B, H, S, S]` tensor), breaking callers that assume every entry in `outputs.attentions` is a tensor.

## Observation
- Loading a `Qwen3_5Model` checkpoint with `AutoModelForCausalLM` reported decoder weights as `MISSING` and produced degenerate/random hidden states.
- Calling `_resolve_layers(model)` raised `AttributeError` when layers resided at `model.language_model.layers` or `language_model.layers`.
- Inspecting `outputs.attentions` on Qwen3.5 showed `None` for 3 out of every 4 layers (GatedDeltaNet linear-attention blocks) and `[B, H, S, S]` tensors only on full-attention layers.

## Root Cause
- `src/xai_slm/adapters/moss_qwen35.py:186-219`: `MossQwen35Adapter.from_pretrained()` previously called `AutoModelForCausalLM.from_pretrained()` unconditionally, which expects `model.layers.*` rather than `Qwen3_5Model`'s `language_model.layers.*` key prefix.
- `src/xai_slm/adapters/moss_qwen35.py:34-57,60-79`: `_resolve_layers()` and `_resolve_final_norm()` did not include `("model", "language_model", "layers")` / `("language_model", "layers")` (and corresponding `norm` paths).
- Hybrid architecture behavior: Qwen3.5 interleaves GatedDeltaNet linear-attention layers (which do not materialize quadratic attention matrices and return `None`) with periodic full-attention layers.

## Fix & Verification
- **Fixed in commit `2776ba1`** (`src/xai_slm/adapters/moss_qwen35.py`):
  1. `MossQwen35Adapter.from_pretrained()` (`src/xai_slm/adapters/moss_qwen35.py:201-217`) inspects `AutoConfig.from_pretrained(...).architectures`; for non-`*ForCausalLM` architectures (such as `Qwen3_5Model`), it loads via `AutoModel.from_pretrained()`, extracts `.language_model`, and deletes `.visual` to avoid retaining unused vision weights.
  2. Added `("model", "language_model", "layers")` and `("language_model", "layers")` to `_resolve_layers()` (`src/xai_slm/adapters/moss_qwen35.py:38-39`) and matching norm paths to `_resolve_final_norm()` (`src/xai_slm/adapters/moss_qwen35.py:64-65`).
  3. Attention extraction in `MossQwen35Adapter.forward_with_hooks()` (`src/xai_slm/adapters/moss_qwen35.py:380-381,448-450`) filters `attn_tensor is not None`; downstream callers inspecting raw `outputs.attentions` on Qwen3.5 must likewise filter `a is not None`.
- **Verification**: Verified in commit `2776ba1` against `Qwen3_5Model` loading and layer resolution; all non-`None` full-attention layers are collected cleanly without random-init key mismatches.
