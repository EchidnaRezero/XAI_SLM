"""MOSS-Image Frozen TE (Qwen3.5-9B + text_embedder) adapter.

Torch is imported lazily inside runtime methods so importing ``xai_slm`` works on
CPU-only environments where PyTorch is intentionally not installed.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .base import (
    BaseModelAdapter,
    ForwardResult,
    HookConfig,
    PatchSpec,
    ProjectionResult,
    TokenSpan,
    TokenizationResult,
)


def _to_numpy(tensor: Any) -> np.ndarray:
    """Convert a torch tensor or array-like to a detached float32 numpy array."""
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        if hasattr(t, "float") and getattr(t, "is_floating_point", lambda: True)():
            t = t.float()
        return t.numpy()
    return np.asarray(tensor, dtype=np.float32)


def _resolve_layers(model: Any) -> Sequence[Any]:
    """Locate the ordered list of transformer decoder blocks on a Qwen-like model."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for path in candidates:
        obj = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found and len(obj) > 0:
            return obj
    raise AttributeError(
        "Could not locate transformer layers on model (expected e.g. model.layers)."
    )


def _resolve_final_norm(model: Any) -> Any | None:
    """Locate the final layer norm before lm_head if present."""
    for path in (
        ("model", "norm"),
        ("model", "language_model", "norm"),
        ("language_model", "norm"),
        ("language_model", "model", "norm"),
        ("norm",),
    ):
        obj = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found:
            return obj
    return None


def _resolve_lm_head(model: Any) -> Any | None:
    """Locate the vocabulary projection head if present."""
    for attr in ("lm_head", "embed_out"):
        if hasattr(model, attr):
            return getattr(model, attr)
    if hasattr(model, "get_output_embeddings"):
        return model.get_output_embeddings()
    return None


def load_moss_text_projector(
    checkpoint_path: str,
    device: str = "cuda",
    dtype: Any | None = None,
) -> Any:
    """Load only ``text_embedder.proj`` (Linear) from a MOSS-Image safetensors file or directory.

    Uses ``safetensors.torch.safe_open`` so the 10 GB DiT transformer does not need to be loaded.
    """
    import json
    from pathlib import Path

    import torch
    from safetensors import safe_open

    path = Path(checkpoint_path)
    candidate_files: list[Path] = []
    if path.is_file():
        candidate_files = [path]
    elif path.is_dir():
        index_file = path / "model.safetensors.index.json"
        if index_file.exists():
            weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
            shard_names = {
                weight_map[k]
                for k in weight_map
                if k.endswith("text_embedder.proj.weight") or k.endswith("text_embedder.proj.bias")
            }
            candidate_files = [path / s for s in sorted(shard_names) if (path / s).exists()]
        if not candidate_files:
            candidate_files = sorted(path.glob("*.safetensors"))
            if not candidate_files:
                candidate_files = sorted((path / "transformer").glob("*.safetensors"))
    else:
        raise FileNotFoundError(f"Projector checkpoint path not found: {checkpoint_path}")

    weight_tensor = None
    bias_tensor = None
    for sf in candidate_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith("text_embedder.proj.weight") or key == "proj.weight":
                    weight_tensor = f.get_tensor(key)
                elif key.endswith("text_embedder.proj.bias") or key == "proj.bias":
                    bias_tensor = f.get_tensor(key)
        if weight_tensor is not None:
            break

    if weight_tensor is None:
        raise KeyError(
            f"Could not find 'text_embedder.proj.weight' in {checkpoint_path} "
            f"(checked {len(candidate_files)} safetensors file(s))."
        )

    out_features, in_features = int(weight_tensor.shape[0]), int(weight_tensor.shape[1])
    load_dtype = dtype if dtype is not None else torch.bfloat16
    linear = torch.nn.Linear(in_features, out_features, bias=bias_tensor is not None)
    with torch.no_grad():
        linear.weight.copy_(weight_tensor.to(dtype=load_dtype))
        if bias_tensor is not None and linear.bias is not None:
            linear.bias.copy_(bias_tensor.to(dtype=load_dtype))
    linear.to(device=device, dtype=load_dtype)
    linear.eval()
    return linear


class MossQwen35Adapter(BaseModelAdapter):
    """Adapter for Qwen3.5-9B Frozen Text Encoder + DiT ``text_embedder`` projector."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        text_embedder: Any | None = None,
        device: str | None = None,
        eps: float = 1e-8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.text_embedder = text_embedder
        self.eps = eps
        self._layers = _resolve_layers(model)
        self._final_norm = _resolve_final_norm(model)
        self._lm_head = _resolve_lm_head(model)
        if device is not None:
            self.device = device
        else:
            try:
                first_param = next(model.parameters())
                self.device = str(first_param.device)
            except (StopIteration, AttributeError):
                self.device = "cpu"

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        text_embedder: Any | None = None,
        projector_path: str | None = None,
        device: str = "cuda",
        dtype: Any | None = None,
        **hf_kwargs: Any,
    ) -> "MossQwen35Adapter":
        """Load a HuggingFace Qwen model, tokenizer, and optional MOSS ``text_embedder.proj``."""
        import torch
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

        load_dtype = dtype if dtype is not None else torch.bfloat16
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **hf_kwargs)
        cfg = AutoConfig.from_pretrained(model_name_or_path, **hf_kwargs)
        archs = [str(a) for a in (getattr(cfg, "architectures", None) or [])]
        if any("ForCausalLM" in a for a in archs):
            model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                dtype=load_dtype,
                **hf_kwargs,
            )
        else:
            full_model = AutoModel.from_pretrained(
                model_name_or_path,
                dtype=load_dtype,
                **hf_kwargs,
            )
            model = getattr(full_model, "language_model", full_model)
            if hasattr(full_model, "visual"):
                del full_model.visual
        model.to(device)
        model.eval()
        if text_embedder is None and projector_path is not None:
            text_embedder = load_moss_text_projector(
                projector_path,
                device=device,
                dtype=load_dtype,
            )
        if text_embedder is not None and hasattr(text_embedder, "to"):
            text_embedder.to(device)
            if hasattr(text_embedder, "eval"):
                text_embedder.eval()
        return cls(model=model, tokenizer=tokenizer, text_embedder=text_embedder, device=device)

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def tokenize_with_spans(self, text: str) -> TokenizationResult:
        """Tokenize text and recover character offsets per token."""
        encoded: dict[str, Any]
        try:
            encoded = self.tokenizer(
                text,
                return_offsets_mapping=True,
                add_special_tokens=True,
            )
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
                TokenSpan(
                    index=idx,
                    token=tok,
                    token_id=tid,
                    start_char=int(offsets[idx][0]),
                    end_char=int(offsets[idx][1]),
                )
                for idx, (tok, tid) in enumerate(zip(tokens, token_ids))
            ]
        else:
            spans = self._fallback_spans(text, tokens, token_ids)

        return TokenizationResult(
            text=text,
            tokens=tokens,
            token_ids=token_ids,
            spans=spans,
        )

    @staticmethod
    def _fallback_spans(
        text: str,
        tokens: Sequence[str],
        token_ids: Sequence[int],
    ) -> list[TokenSpan]:
        """Recover approximate character spans when tokenizer lacks offset_mapping."""
        spans: list[TokenSpan] = []
        cursor = 0
        for idx, (tok, tid) in enumerate(zip(tokens, token_ids)):
            cleaned = tok.replace("Ġ", " ").replace("▁", " ").strip()
            if not cleaned:
                spans.append(TokenSpan(idx, tok, int(tid), cursor, cursor))
                continue
            pos = text.find(cleaned, cursor)
            if pos == -1:
                pos = text.lower().find(cleaned.lower(), cursor)
            if pos == -1:
                spans.append(TokenSpan(idx, tok, int(tid), cursor, cursor))
            else:
                end = pos + len(cleaned)
                spans.append(TokenSpan(idx, tok, int(tid), pos, end))
                cursor = end
        return spans

    def decode_token_id(self, token_id: int) -> str:
        if hasattr(self.tokenizer, "decode"):
            return str(self.tokenizer.decode([int(token_id)]))
        if hasattr(self.tokenizer, "convert_ids_to_tokens"):
            return str(self.tokenizer.convert_ids_to_tokens([int(token_id)])[0])
        return str(token_id)

    def _group_patches_by_layer(
        self, patches: Sequence[PatchSpec]
    ) -> dict[int, list[PatchSpec]]:
        grouped: dict[int, list[PatchSpec]] = {}
        for patch in patches:
            if patch.layer < 0 or patch.layer >= self.num_layers:
                raise IndexError(
                    f"Patch layer {patch.layer} out of range [0, {self.num_layers - 1}]."
                )
            grouped.setdefault(patch.layer, []).append(patch)
        return grouped

    def forward_with_hooks(
        self,
        text: str,
        image: Any = None,
        hook_cfg: HookConfig | None = None,
    ) -> ForwardResult:
        """Run forward pass with clean hook registration, patching, and optional Grad×Input."""
        import torch

        cfg = hook_cfg or HookConfig()
        tokenization = self.tokenize_with_spans(text)
        target_layers = (
            set(range(self.num_layers))
            if cfg.layers is None
            else {int(l) for l in cfg.layers}
        )
        patches_by_layer = self._group_patches_by_layer(cfg.patches)

        collected_hidden: dict[int, np.ndarray] = {}
        collected_attn: dict[int, np.ndarray] = {}
        handles: list[Any] = []

        def _make_layer_hook(layer_idx: int):
            layer_patches = patches_by_layer.get(layer_idx, [])
            should_collect_hidden = cfg.collect_hidden and layer_idx in target_layers
            should_collect_attn = cfg.collect_attn and layer_idx in target_layers

            def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                is_tuple = isinstance(output, tuple)
                hidden = output[0] if is_tuple else output

                if layer_patches:
                    patched = hidden.clone()
                    for patch in layer_patches:
                        patch_tensor = torch.as_tensor(
                            patch.value,
                            dtype=patched.dtype,
                            device=patched.device,
                        )
                        if isinstance(patch.token_idx, int):
                            patched[:, patch.token_idx, :] = patch_tensor
                        else:
                            for i, tidx in enumerate(patch.token_idx):
                                val = patch_tensor[i] if patch_tensor.ndim == 2 else patch_tensor
                                patched[:, int(tidx), :] = val
                    hidden = patched

                if should_collect_hidden:
                    collected_hidden[layer_idx] = _to_numpy(hidden[0])

                if should_collect_attn and is_tuple and len(output) > 1 and output[1] is not None:
                    collected_attn[layer_idx] = _to_numpy(output[1][0])

                if layer_patches:
                    if is_tuple:
                        return (hidden,) + output[1:]
                    return hidden
                return None

            return _hook

        try:
            for layer_idx, layer_mod in enumerate(self._layers):
                needs_hook = (
                    (cfg.collect_hidden and layer_idx in target_layers)
                    or (cfg.collect_attn and layer_idx in target_layers)
                    or (layer_idx in patches_by_layer)
                )
                if needs_hook:
                    handles.append(
                        layer_mod.register_forward_hook(_make_layer_hook(layer_idx))
                    )

            input_ids = torch.tensor(
                [tokenization.token_ids],
                dtype=torch.long,
                device=self.device,
            )

            input_embeds_np: np.ndarray | None = None
            input_grads_np: np.ndarray | None = None
            logits_np: np.ndarray | None = None

            if cfg.enable_grad_input:
                embed_layer = self.model.get_input_embeddings()
                inputs_embeds = embed_layer(input_ids).detach().clone().requires_grad_(True)
                outputs = self._invoke_model(
                    inputs_embeds=inputs_embeds,
                    output_attentions=cfg.collect_attn,
                )
                scalar_obj = self._compute_grad_objective(
                    outputs=outputs,
                    target_token_idx=cfg.grad_target_token_idx,
                    grad_target_fn=cfg.grad_target_fn,
                )
                (grads,) = torch.autograd.grad(
                    scalar_obj,
                    inputs_embeds,
                    retain_graph=False,
                    create_graph=False,
                )
                input_embeds_np = _to_numpy(inputs_embeds[0])
                input_grads_np = _to_numpy(grads[0])
                if cfg.collect_logits:
                    logits_np = self._extract_logits(outputs)
            else:
                with torch.no_grad():
                    outputs = self._invoke_model(
                        input_ids=input_ids,
                        output_attentions=cfg.collect_attn,
                    )
                    if cfg.collect_logits:
                        logits_np = self._extract_logits(outputs)

            # Fallback attention extraction from model outputs if layer tuple did not carry it
            if cfg.collect_attn and not collected_attn:
                out_attns = getattr(outputs, "attentions", None)
                if out_attns is not None:
                    for layer_idx, attn_tensor in enumerate(out_attns):
                        if layer_idx in target_layers and attn_tensor is not None:
                            collected_attn[layer_idx] = _to_numpy(attn_tensor[0])

            return ForwardResult(
                tokenization=tokenization,
                hidden_states=collected_hidden,
                attentions=collected_attn,
                logits=logits_np,
                input_embeds=input_embeds_np,
                input_grads=input_grads_np,
            )
        finally:
            for handle in handles:
                handle.remove()

    def _invoke_model(
        self,
        input_ids: Any | None = None,
        inputs_embeds: Any | None = None,
        output_attentions: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {"output_attentions": output_attentions}
        if inputs_embeds is not None:
            kwargs["inputs_embeds"] = inputs_embeds
        else:
            kwargs["input_ids"] = input_ids
        try:
            return self.model(**kwargs)
        except TypeError:
            kwargs.pop("output_attentions", None)
            return self.model(**kwargs)

    @staticmethod
    def _extract_logits(outputs: Any) -> np.ndarray | None:
        if hasattr(outputs, "logits") and outputs.logits is not None:
            return _to_numpy(outputs.logits[0])
        if isinstance(outputs, tuple) and len(outputs) > 0:
            return _to_numpy(outputs[0][0])
        return None

    @staticmethod
    def _compute_grad_objective(
        outputs: Any,
        target_token_idx: int | None,
        grad_target_fn: Any | None,
    ) -> Any:
        if grad_target_fn is not None:
            return grad_target_fn(outputs)
        tensor = getattr(outputs, "logits", None)
        if tensor is None:
            tensor = getattr(outputs, "last_hidden_state", None)
        if tensor is None:
            tensor = outputs[0] if isinstance(outputs, tuple) else outputs
        idx = -1 if target_token_idx is None else target_token_idx
        return tensor[0, idx].pow(2).sum()

    def project_to_dit(self, hidden_states: np.ndarray) -> ProjectionResult:
        """Pass TE hidden states through ``text_embedder`` and compute pass-through gain."""
        if self.text_embedder is None:
            raise RuntimeError("text_embedder is not configured on MossQwen35Adapter.")

        import torch

        arr = np.asarray(hidden_states, dtype=np.float32)
        squeeze_batch = arr.ndim == 2
        if squeeze_batch:
            arr_3d = arr[None, :, :]
        elif arr.ndim == 3:
            arr_3d = arr
        else:
            raise ValueError(f"Expected 2D or 3D hidden_states, got shape {arr.shape}.")

        projector = getattr(self.text_embedder, "proj", self.text_embedder)
        try:
            param = next(projector.parameters())
            target_device, target_dtype = param.device, param.dtype
        except (StopIteration, AttributeError):
            target_device, target_dtype = torch.device(self.device), torch.float32

        with torch.no_grad():
            x = torch.as_tensor(arr_3d, dtype=target_dtype, device=target_device)
            y = projector(x)
            if isinstance(y, tuple):
                y = y[0]
            projected = _to_numpy(y)

        if squeeze_batch:
            projected = projected[0]
            in_arr = arr
        else:
            in_arr = arr_3d

        input_norms = np.linalg.norm(in_arr, axis=-1)
        output_norms = np.linalg.norm(projected, axis=-1)
        gain = output_norms / np.maximum(input_norms, self.eps)

        return ProjectionResult(
            projected=projected,
            input_norms=input_norms,
            output_norms=output_norms,
            pass_through_gain=gain,
        )

    def unembed_logits(self, hidden_state: np.ndarray) -> np.ndarray:
        """Apply final norm + lm_head to hidden state(s) for Logit Lens inspection."""
        if self._lm_head is None:
            raise RuntimeError("Model does not expose an lm_head for Logit Lens.")

        import torch

        arr = np.asarray(hidden_state, dtype=np.float32)
        try:
            param = next(self._lm_head.parameters())
            target_device, target_dtype = param.device, param.dtype
        except (StopIteration, AttributeError):
            target_device, target_dtype = torch.device(self.device), torch.float32

        with torch.no_grad():
            x = torch.as_tensor(arr, dtype=target_dtype, device=target_device)
            if self._final_norm is not None:
                x = self._final_norm(x)
            logits = self._lm_head(x)
        return _to_numpy(logits)
