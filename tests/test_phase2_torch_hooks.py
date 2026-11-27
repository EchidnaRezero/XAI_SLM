"""Phase 2 Stage 2 local tests (Tiny dummy VLM nn.Module on CPU via Read-Only ComfyUI venv).

Skips automatically if PyTorch is not installed in the active interpreter.
Never modifies or installs anything into the ComfyUI environment.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from xai_slm.adapters.base import HookConfig, MaskRegion
from xai_slm.adapters.vlm_qwen import QwenVLMAdapter
from xai_slm.modules.vision_grounding import run_vision_grounding


class DummyVLMTokenizer:
    """Minimal tokenizer with a dedicated vision token id (id=1)."""

    VISION_TOKEN_ID = 1

    def __init__(self) -> None:
        self.vocab = {
            "<bos>": 0,
            "<image>": 1,
            "describe": 2,
            "red": 3,
            "hat": 4,
            "chair": 5,
            "<unk>": 6,
        }
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def __call__(self, text: str, return_offsets_mapping: bool = True, add_special_tokens: bool = True):
        ids = [0] if add_special_tokens else []
        offsets = [(0, 0)] if add_special_tokens else []
        cursor = 0
        for w in text.split(" "):
            start = text.find(w, cursor)
            end = start + len(w)
            cursor = end
            ids.append(self.vocab.get(w, 6))
            offsets.append((start, end))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def convert_ids_to_tokens(self, token_ids):
        return [self.inv_vocab.get(int(i), "<unk>") for i in token_ids]

    def decode(self, token_ids):
        return " ".join(self.convert_ids_to_tokens(token_ids))


class DummyVLMProcessor:
    """Packs 2x2 image patches + text tokens into model inputs."""

    def __init__(self, grid_shape: tuple[int, int] = (2, 2)) -> None:
        self.tokenizer = DummyVLMTokenizer()
        self.grid_shape = grid_shape

    def __call__(self, text: str, images=None, return_tensors: str = "pt"):
        n_vis = self.grid_shape[0] * self.grid_shape[1]
        text_ids = self.tokenizer(text, return_offsets_mapping=False)["input_ids"]
        if images is not None:
            arr = np.asarray(images, dtype=np.float32) / 255.0
            h, w = arr.shape[:2]
            gh, gw = self.grid_shape
            ph, pw = h // gh, w // gw
            patches = []
            for r in range(gh):
                for c in range(gw):
                    patch = arr[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
                    patches.append(patch.mean(axis=(0, 1)))  # (3,)
            pixel_patches = np.stack(patches, axis=0)  # (4, 3)
            input_ids = [self.tokenizer.VISION_TOKEN_ID] * n_vis + text_ids
            out = {
                "input_ids": torch.tensor([input_ids], dtype=torch.long),
                "pixel_patches": torch.tensor([pixel_patches], dtype=torch.float32),
            }
            return out
        return {"input_ids": torch.tensor([text_ids], dtype=torch.long)}


if HAS_TORCH:

    class TinyVLMBlock(nn.Module):
        def __init__(self, hidden_size: int = 32, num_heads: int = 2) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.raise_on_forward = False

        def forward(self, x: torch.Tensor, output_attentions: bool = False):
            if self.raise_on_forward:
                raise RuntimeError("Simulated VLM layer failure")
            bsz, seq_len, _ = x.shape
            q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
            h = x + self.o_proj(out)
            return (h, attn) if output_attentions else (h,)

    class TinyVLMBackbone(nn.Module):
        def __init__(self, vocab_size: int = 8, hidden_size: int = 32, num_layers: int = 2) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.vision_proj = nn.Linear(3, hidden_size)
            self.layers = nn.ModuleList([TinyVLMBlock(hidden_size) for _ in range(num_layers)])
            self.norm = nn.LayerNorm(hidden_size)

    class TinyQwenVL(nn.Module):
        def __init__(self, vocab_size: int = 8, hidden_size: int = 32, num_layers: int = 2) -> None:
            super().__init__()
            self.model = TinyVLMBackbone(vocab_size, hidden_size, num_layers)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            pixel_patches: torch.Tensor | None = None,
            output_attentions: bool = False,
        ):
            h = self.model.embed_tokens(input_ids)
            if pixel_patches is not None:
                vis_emb = self.model.vision_proj(pixel_patches)
                n_vis = vis_emb.shape[1]
                h = h.clone()
                h[:, :n_vis, :] = vis_emb

            attns = []
            for layer in self.model.layers:
                out = layer(h, output_attentions=output_attentions)
                h = out[0]
                if output_attentions and len(out) > 1:
                    attns.append(out[1])

            logits = self.lm_head(self.model.norm(h))
            return SimpleNamespace(
                logits=logits,
                last_hidden_state=h,
                attentions=tuple(attns) if output_attentions else None,
            )

        def generate(
            self,
            input_ids: torch.Tensor,
            pixel_patches: torch.Tensor | None = None,
            max_new_tokens: int = 3,
            output_attentions: bool = True,
            output_scores: bool = True,
            return_dict_in_generate: bool = True,
            **kwargs,
        ):
            cur_ids = input_ids.clone()
            all_scores = []
            all_attns = []
            for _ in range(max_new_tokens):
                out = self.forward(
                    input_ids=cur_ids,
                    pixel_patches=pixel_patches,
                    output_attentions=output_attentions,
                )
                next_logits = out.logits[:, -1, :]
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                cur_ids = torch.cat([cur_ids, next_token], dim=-1)
                if output_scores:
                    all_scores.append(next_logits)
                if output_attentions and out.attentions is not None:
                    all_attns.append(out.attentions)
            return SimpleNamespace(
                sequences=cur_ids,
                scores=tuple(all_scores) if output_scores else None,
                attentions=tuple(all_attns) if output_attentions else None,
            )


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this interpreter (Stage 2 requires ComfyUI venv).")
class TestPhase2TorchVLMHooks(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = TinyQwenVL(vocab_size=8, hidden_size=32, num_layers=2).eval()
        self.processor = DummyVLMProcessor(grid_shape=(2, 2))
        self.adapter = QwenVLMAdapter(
            model=self.model,
            processor=self.processor,
            vision_token_id=DummyVLMTokenizer.VISION_TOKEN_ID,
            vision_grid_shape=(2, 2),
            device="cpu",
        )
        self.image = np.full((32, 32, 3), 50, dtype=np.uint8)
        self.image[0:16, 16:32] = np.array([240, 20, 20], dtype=np.uint8)

    def _total_active_hooks(self) -> int:
        return sum(len(layer._forward_hooks) for layer in self.model.model.layers)

    def test_exact_noop_and_zero_hook_leaks(self) -> None:
        inputs = self.processor(text="describe", images=self.image, return_tensors="pt")
        with torch.no_grad():
            raw = self.model(**inputs, output_attentions=True)
            raw_logits = raw.logits[0].numpy()

        res = self.adapter.forward_with_hooks(
            text="describe",
            image=self.image,
            hook_cfg=HookConfig(collect_hidden=True, collect_attn=True, collect_logits=True),
        )
        self.assertEqual(self._total_active_hooks(), 0)
        assert res.logits is not None
        self.assertEqual(float(np.max(np.abs(res.logits - raw_logits))), 0.0)
        self.assertEqual(len(res.attentions), 2)

    def test_hook_cleanup_on_exception(self) -> None:
        self.model.model.layers[1].raise_on_forward = True
        try:
            with self.assertRaises(RuntimeError):
                self.adapter.forward_with_hooks(text="describe", image=self.image)
            self.assertEqual(self._total_active_hooks(), 0)
        finally:
            self.model.model.layers[1].raise_on_forward = False

    def test_generate_with_vision_attn_and_masking_shapes(self) -> None:
        base = self.adapter.generate_with_vision_attn(
            image=self.image,
            prompt="describe",
            max_new_tokens=3,
        )
        self.assertEqual(self._total_active_hooks(), 0)
        self.assertEqual(base.vision_attn_maps.shape, (3, 2, 2))
        self.assertEqual(base.generated_token_probs.shape, (3,))
        self.assertTrue(np.all(np.isfinite(base.vision_attn_maps)))
        self.assertTrue(np.all(base.generated_token_probs > 0.0))

        # Apply patch masking and confirm shapes are preserved and original image is untouched
        orig_copy = self.image.copy()
        masked = self.adapter.generate_with_vision_attn(
            image=self.image,
            prompt="describe",
            max_new_tokens=3,
            mask_regions=(MaskRegion(patch_coords=((0, 1),), grid_shape=(2, 2), fill_mode="zero"),),
        )
        self.assertEqual(self._total_active_hooks(), 0)
        self.assertEqual(masked.vision_attn_maps.shape, (3, 2, 2))
        np.testing.assert_array_equal(self.image, orig_copy)

    def test_end_to_end_vision_grounding_and_matplotlib_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # Pick a token that the dummy model actually generates
            preview = self.adapter.generate_with_vision_attn(
                image=self.image,
                prompt="describe",
                max_new_tokens=3,
            )
            first_token = preview.generated_tokens[0]
            res = run_vision_grounding(
                adapter=self.adapter,
                image=self.image,
                prompt="describe",
                target_phrases=[first_token],
                max_new_tokens=3,
                top_k_patches=1,
                no_viz=False,
                output_dir=out_dir,
            )
            self.assertEqual(self._total_active_hooks(), 0)
            self.assertEqual(len(res.phrases), 1)
            self.assertIn(res.phrases[0].label, ("grounded", "hallucinated"))
            self.assertTrue(Path(str(res.phrases[0].heatmap_path)).exists())


if __name__ == "__main__":
    unittest.main()
