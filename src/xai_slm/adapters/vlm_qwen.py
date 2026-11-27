"""Qwen-VL family captioning VLM adapter (e.g., ToriiGate-0.5, Qwen3.5-9B VLM).

Torch and PIL are imported lazily inside runtime methods so CPU-only environments
without PyTorch can import ``xai_slm`` cleanly.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .base import (
    BaseModelAdapter,
    ForwardResult,
    HookConfig,
    MaskRegion,
    TokenSpan,
    TokenizationResult,
    VisionAttnResult,
)
from .moss_qwen35 import _resolve_layers, _to_numpy


def _image_to_rgb_array(image: Any) -> np.ndarray:
    """Normalize a PIL Image or numpy array to a uint8 RGB array of shape (H, W, 3)."""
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
    return arr.copy()


def mask_image_regions(
    image: Any,
    regions: Sequence[MaskRegion],
    return_pil: bool | None = None,
) -> Any:
    """Apply BBox or patch-coordinate masking to an image copy (non-mutating)."""
    was_pil = hasattr(image, "convert") and not isinstance(image, np.ndarray)
    arr = _image_to_rgb_array(image)
    height, width = arr.shape[:2]
    mean_color = arr.mean(axis=(0, 1)).astype(np.uint8)

    for region in regions:
        fill_val = (
            np.zeros(3, dtype=np.uint8)
            if region.fill_mode == "zero"
            else mean_color
        )
        if region.bbox is not None:
            x1, y1, x2, y2 = region.bbox
            if region.normalized:
                px1 = int(np.clip(round(x1 * width), 0, width))
                py1 = int(np.clip(round(y1 * height), 0, height))
                px2 = int(np.clip(round(x2 * width), 0, width))
                py2 = int(np.clip(round(y2 * height), 0, height))
            else:
                px1 = int(np.clip(round(x1), 0, width))
                py1 = int(np.clip(round(y1), 0, height))
                px2 = int(np.clip(round(x2), 0, width))
                py2 = int(np.clip(round(y2), 0, height))
            if px2 > px1 and py2 > py1:
                arr[py1:py2, px1:px2] = fill_val

        if region.patch_coords:
            if region.grid_shape is None:
                raise ValueError("MaskRegion with patch_coords requires grid_shape=(grid_h, grid_w).")
            grid_h, grid_w = region.grid_shape
            patch_h = height / max(grid_h, 1)
            patch_w = width / max(grid_w, 1)
            for r, c in region.patch_coords:
                py1 = int(np.clip(math.floor(r * patch_h), 0, height))
                py2 = int(np.clip(math.ceil((r + 1) * patch_h), 0, height))
                px1 = int(np.clip(math.floor(c * patch_w), 0, width))
                px2 = int(np.clip(math.ceil((c + 1) * patch_w), 0, width))
                if px2 > px1 and py2 > py1:
                    arr[py1:py2, px1:px2] = fill_val

    should_return_pil = was_pil if return_pil is None else return_pil
    if should_return_pil:
        from PIL import Image

        return Image.fromarray(arr)
    return arr


def _infer_grid_shape(num_vision_tokens: int, explicit_grid: tuple[int, int] | None) -> tuple[int, int]:
    if explicit_grid is not None:
        return explicit_grid
    side = int(round(math.sqrt(max(num_vision_tokens, 1))))
    if side * side == num_vision_tokens:
        return (side, side)
    return (1, max(num_vision_tokens, 1))


def _build_generated_spans(
    generated_text: str,
    tokens: Sequence[str],
    token_ids: Sequence[int],
) -> list[TokenSpan]:
    spans: list[TokenSpan] = []
    cursor = 0
    for idx, (tok, tid) in enumerate(zip(tokens, token_ids)):
        cleaned = tok.replace("Ġ", " ").replace("▁", " ").strip()
        if not cleaned:
            spans.append(TokenSpan(idx, tok, int(tid), cursor, cursor))
            continue
        pos = generated_text.find(cleaned, cursor)
        if pos == -1:
            pos = generated_text.lower().find(cleaned.lower(), cursor)
        if pos == -1:
            spans.append(TokenSpan(idx, tok, int(tid), cursor, cursor))
        else:
            end = pos + len(cleaned)
            spans.append(TokenSpan(idx, tok, int(tid), pos, end))
            cursor = end
    return spans


class QwenVLMAdapter(BaseModelAdapter):
    """Adapter for Qwen-VL family captioning VLMs (ToriiGate-0.5, Qwen2.5/3.5-VL)."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        vision_token_id: int | None = None,
        vision_grid_shape: tuple[int, int] | None = None,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.vision_token_id = vision_token_id
        self.vision_grid_shape = vision_grid_shape
        self._layers = _resolve_layers(model)
        if device is not None:
            self.device = device
        else:
            try:
                self.device = str(next(model.parameters()).device)
            except (StopIteration, AttributeError):
                self.device = "cpu"

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: str = "cuda",
        dtype: Any | None = None,
        **hf_kwargs: Any,
    ) -> "QwenVLMAdapter":
        """Load a HuggingFace Qwen-VL model & processor (intended for GPU environments)."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        load_dtype = dtype if dtype is not None else torch.bfloat16
        processor = AutoProcessor.from_pretrained(model_name_or_path, **hf_kwargs)
        model = AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            torch_dtype=load_dtype,
            **hf_kwargs,
        )
        model.to(device)
        model.eval()
        vision_token_id = getattr(getattr(model, "config", None), "image_token_id", None)
        return cls(
            model=model,
            processor=processor,
            vision_token_id=vision_token_id,
            device=device,
        )

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def mask_image(
        self,
        image: Any,
        regions: Sequence[MaskRegion],
        return_pil: bool | None = None,
    ) -> Any:
        """Return a masked copy of ``image`` for Visual Knockout experiments."""
        return mask_image_regions(image=image, regions=regions, return_pil=return_pil)

    def tokenize_with_spans(self, text: str) -> TokenizationResult:
        try:
            encoded = self.tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
        except TypeError:
            encoded = self.tokenizer(text)

        raw_ids = encoded["input_ids"]
        if hasattr(raw_ids, "tolist"):
            raw_ids = raw_ids.tolist()
        if raw_ids and isinstance(raw_ids[0], list):
            raw_ids = raw_ids[0]
        token_ids = [int(i) for i in raw_ids]

        if hasattr(self.tokenizer, "convert_ids_to_tokens"):
            tokens = list(self.tokenizer.convert_ids_to_tokens(token_ids))
        else:
            tokens = [self.decode_token_id(i) for i in token_ids]

        offsets = encoded.get("offset_mapping")
        if offsets is not None:
            if hasattr(offsets, "tolist"):
                offsets = offsets.tolist()
            if offsets and isinstance(offsets[0], list) and offsets[0] and isinstance(offsets[0][0], (list, tuple)):
                offsets = offsets[0]
            spans = [
                TokenSpan(idx, tok, tid, int(offsets[idx][0]), int(offsets[idx][1]))
                for idx, (tok, tid) in enumerate(zip(tokens, token_ids))
            ]
        else:
            spans = _build_generated_spans(text, tokens, token_ids)

        return TokenizationResult(text=text, tokens=tokens, token_ids=token_ids, spans=spans)

    def decode_token_id(self, token_id: int) -> str:
        if hasattr(self.tokenizer, "decode"):
            return str(self.tokenizer.decode([int(token_id)]))
        if hasattr(self.tokenizer, "convert_ids_to_tokens"):
            return str(self.tokenizer.convert_ids_to_tokens([int(token_id)])[0])
        return str(token_id)

    def _prepare_inputs(self, image: Any | None, text: str) -> dict[str, Any]:
        import torch

        if image is not None:
            try:
                raw = self.processor(text=text, images=image, return_tensors="pt")
            except TypeError:
                raw = self.processor(text, image)
        else:
            try:
                raw = self.processor(text=text, return_tensors="pt")
            except TypeError:
                raw = self.tokenizer(text)

        prepared: dict[str, Any] = {}
        for k, v in raw.items():
            if hasattr(v, "to"):
                prepared[k] = v.to(self.device)
            elif isinstance(v, (list, tuple, np.ndarray)):
                t = torch.as_tensor(v, device=self.device)
                if k == "input_ids" and t.ndim == 1:
                    t = t.unsqueeze(0)
                prepared[k] = t
            else:
                prepared[k] = v
        return prepared

    def forward_with_hooks(
        self,
        text: str,
        image: Any = None,
        hook_cfg: HookConfig | None = None,
    ) -> ForwardResult:
        """Run a forward pass on the VLM with clean hook registration and zero hook leaks."""
        import torch

        cfg = hook_cfg or HookConfig()
        tok_res = self.tokenize_with_spans(text)
        target_layers = (
            set(range(self.num_layers))
            if cfg.layers is None
            else {int(l) for l in cfg.layers}
        )

        collected_hidden: dict[int, np.ndarray] = {}
        collected_attn: dict[int, np.ndarray] = {}
        handles: list[Any] = []

        def _make_hook(layer_idx: int):
            def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                is_tuple = isinstance(output, tuple)
                hidden = output[0] if is_tuple else output
                if cfg.collect_hidden and layer_idx in target_layers:
                    collected_hidden[layer_idx] = _to_numpy(hidden[0])
                if cfg.collect_attn and layer_idx in target_layers and is_tuple and len(output) > 1 and output[1] is not None:
                    collected_attn[layer_idx] = _to_numpy(output[1][0])
                return None

            return _hook

        try:
            for layer_idx, layer_mod in enumerate(self._layers):
                if layer_idx in target_layers and (cfg.collect_hidden or cfg.collect_attn):
                    handles.append(layer_mod.register_forward_hook(_make_hook(layer_idx)))

            inputs = self._prepare_inputs(image=image, text=text)
            with torch.no_grad():
                try:
                    outputs = self.model(**inputs, output_attentions=cfg.collect_attn)
                except TypeError:
                    outputs = self.model(**inputs)

            logits_np = None
            if cfg.collect_logits and hasattr(outputs, "logits") and outputs.logits is not None:
                logits_np = _to_numpy(outputs.logits[0])

            if cfg.collect_attn and not collected_attn:
                out_attns = getattr(outputs, "attentions", None)
                if out_attns is not None:
                    for layer_idx, attn_tensor in enumerate(out_attns):
                        if layer_idx in target_layers and attn_tensor is not None:
                            collected_attn[layer_idx] = _to_numpy(attn_tensor[0])

            return ForwardResult(
                tokenization=tok_res,
                hidden_states=collected_hidden,
                attentions=collected_attn,
                logits=logits_np,
            )
        finally:
            for handle in handles:
                handle.remove()

    def _find_vision_indices(
        self,
        inputs: dict[str, Any],
        prompt_len: int,
    ) -> tuple[list[int], tuple[int, int]]:
        """Identify vision patch token positions and (grid_h, grid_w) in the prompt sequence."""
        if "vision_token_indices" in inputs:
            raw_idx = inputs["vision_token_indices"]
            if hasattr(raw_idx, "tolist"):
                raw_idx = raw_idx.tolist()
            if raw_idx and isinstance(raw_idx[0], list):
                raw_idx = raw_idx[0]
            indices = [int(i) for i in raw_idx]
        elif self.vision_token_id is not None and "input_ids" in inputs:
            ids = inputs["input_ids"][0].detach().cpu().tolist()
            indices = [i for i, tid in enumerate(ids) if int(tid) == int(self.vision_token_id)]
        else:
            # Fallback: assume vision tokens occupy the leading grid_h * grid_w positions
            if self.vision_grid_shape is not None:
                n_vis = self.vision_grid_shape[0] * self.vision_grid_shape[1]
            else:
                n_vis = min(prompt_len, 16)
            indices = list(range(min(n_vis, prompt_len)))

        grid_shape = self.vision_grid_shape
        if grid_shape is None and "image_grid_thw" in inputs:
            thw = inputs["image_grid_thw"][0].detach().cpu().tolist()
            if len(thw) >= 3:
                grid_shape = (int(thw[1]), int(thw[2]))
        grid_shape = _infer_grid_shape(len(indices), grid_shape)
        return indices, grid_shape

    def generate_with_vision_attn(
        self,
        image: Any,
        prompt: str,
        max_new_tokens: int = 32,
        mask_regions: Sequence[MaskRegion] | None = None,
        layers: Sequence[int] | None = None,
        head_agg: str = "mean",
        **generate_kwargs: Any,
    ) -> VisionAttnResult:
        """Generate caption tokens and extract per-token 2D vision patch attention maps."""
        import torch

        active_image = (
            self.mask_image(image, mask_regions)
            if mask_regions
            else image
        )
        inputs = self._prepare_inputs(image=active_image, text=prompt)
        prompt_len = int(inputs["input_ids"].shape[-1])
        vision_indices, grid_shape = self._find_vision_indices(inputs, prompt_len)

        selected_layers = (
            set(range(self.num_layers))
            if layers is None
            else {int(l) for l in layers}
        )

        # Register lightweight no-op verification hooks to ensure clean lifecycle
        handles: list[Any] = []
        step_hook_attns: list[dict[int, np.ndarray]] = []
        current_step_map: dict[int, np.ndarray] = {}

        def _make_attn_hook(layer_idx: int):
            def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                    attn_np = _to_numpy(output[1][0])  # (heads, q_len, k_len)
                    current_step_map[layer_idx] = attn_np
                return None

            return _hook

        try:
            for layer_idx, layer_mod in enumerate(self._layers):
                if layer_idx in selected_layers:
                    handles.append(layer_mod.register_forward_hook(_make_attn_hook(layer_idx)))

            gen_inputs = {k: v for k, v in inputs.items() if k != "vision_token_indices"}
            with torch.no_grad():
                gen_out = self.model.generate(
                    **gen_inputs,
                    max_new_tokens=max_new_tokens,
                    output_attentions=True,
                    output_scores=True,
                    return_dict_in_generate=True,
                    **generate_kwargs,
                )

            sequences = gen_out.sequences[0]
            gen_ids = [int(i) for i in sequences[prompt_len:].detach().cpu().tolist()]
            if hasattr(self.tokenizer, "convert_ids_to_tokens"):
                gen_tokens = list(self.tokenizer.convert_ids_to_tokens(gen_ids))
            else:
                gen_tokens = [self.decode_token_id(i) for i in gen_ids]

            if hasattr(self.tokenizer, "decode"):
                gen_text = str(self.tokenizer.decode(gen_ids))
            else:
                gen_text = " ".join(gen_tokens)

            # Per-generated-token probabilities from scores
            scores = getattr(gen_out, "scores", None)
            probs = np.ones((len(gen_ids),), dtype=np.float32)
            if scores is not None:
                for step_idx, step_logits in enumerate(scores[: len(gen_ids)]):
                    step_probs = torch.softmax(step_logits[0].float(), dim=-1)
                    probs[step_idx] = float(step_probs[gen_ids[step_idx]].item())

            # Extract per-step vision patch attention maps
            grid_h, grid_w = grid_shape
            num_patches = grid_h * grid_w
            vision_maps = np.zeros((len(gen_ids), grid_h, grid_w), dtype=np.float32)

            gen_attentions = getattr(gen_out, "attentions", None)
            if gen_attentions is not None and len(gen_attentions) > 0:
                for step_idx, step_layers in enumerate(gen_attentions[: len(gen_ids)]):
                    per_layer_vecs: list[np.ndarray] = []
                    for layer_idx, attn_tensor in enumerate(step_layers):
                        if layer_idx not in selected_layers or attn_tensor is None:
                            continue
                        attn_np = _to_numpy(attn_tensor[0])  # (heads, q_len, k_len)
                        last_q = attn_np[:, -1, :]  # (heads, k_len)
                        agg = last_q.max(axis=0) if head_agg == "max" else last_q.mean(axis=0)
                        valid_vis = [i for i in vision_indices if i < agg.shape[0]]
                        if valid_vis:
                            vec = agg[valid_vis]
                            per_layer_vecs.append(vec)
                    if per_layer_vecs:
                        mean_vec = np.mean(np.stack(per_layer_vecs, axis=0), axis=0)
                        padded = np.zeros((num_patches,), dtype=np.float32)
                        n_copy = min(num_patches, mean_vec.shape[0])
                        padded[:n_copy] = mean_vec[:n_copy]
                        vision_maps[step_idx] = padded.reshape(grid_h, grid_w)
            elif current_step_map:
                # Fallback if model.generate did not bundle attentions
                step_hook_attns.append(dict(current_step_map))
                per_layer_vecs = []
                for layer_idx, attn_np in current_step_map.items():
                    last_q = attn_np[:, -1, :]
                    agg = last_q.max(axis=0) if head_agg == "max" else last_q.mean(axis=0)
                    valid_vis = [i for i in vision_indices if i < agg.shape[0]]
                    if valid_vis:
                        per_layer_vecs.append(agg[valid_vis])
                if per_layer_vecs and len(gen_ids) > 0:
                    mean_vec = np.mean(np.stack(per_layer_vecs, axis=0), axis=0)
                    padded = np.zeros((num_patches,), dtype=np.float32)
                    padded[: min(num_patches, mean_vec.shape[0])] = mean_vec[:num_patches]
                    vision_maps[:] = padded.reshape(1, grid_h, grid_w)

            spans = _build_generated_spans(gen_text, gen_tokens, gen_ids)
            return VisionAttnResult(
                prompt=prompt,
                generated_text=gen_text,
                generated_tokens=gen_tokens,
                generated_token_ids=gen_ids,
                generated_token_probs=probs,
                vision_attn_maps=vision_maps,
                grid_shape=grid_shape,
                spans=spans,
            )
        finally:
            for handle in handles:
                handle.remove()
