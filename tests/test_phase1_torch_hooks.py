"""Stage 2 local tests (Tiny 2-layer dummy nn.Module on CPU via Read-Only ComfyUI venv).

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

from xai_slm.adapters.base import HookConfig, PatchSpec
from xai_slm.adapters.moss_qwen35 import MossQwen35Adapter
from xai_slm.modules.causal_patch import run_causal_patch
from xai_slm.modules.trajectory import run_trajectory


class DummyTokenizer:
    """Minimal whitespace tokenizer with offset_mapping support."""

    def __init__(self) -> None:
        self.vocab = {
            "<bos>": 0,
            "blue": 1,
            "red": 2,
            "coat": 3,
            "girl": 4,
            "rare_tag": 5,
            "<unk>": 6,
        }
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def __call__(self, text: str, return_offsets_mapping: bool = True, add_special_tokens: bool = True):
        ids = [0] if add_special_tokens else []
        offsets = [(0, 0)] if add_special_tokens else []
        cursor = 0
        for word in text.split(" "):
            start = text.find(word, cursor)
            end = start + len(word)
            cursor = end
            ids.append(self.vocab.get(word, 6))
            offsets.append((start, end))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def convert_ids_to_tokens(self, token_ids):
        return [self.inv_vocab.get(int(i), "<unk>") for i in token_ids]

    def decode(self, token_ids):
        return " ".join(self.convert_ids_to_tokens(token_ids))


if HAS_TORCH:

    class TinyCausalBlock(nn.Module):
        """Tiny causal self-attention + MLP block returning (hidden, attn_weights)."""

        def __init__(self, hidden_size: int = 32, num_heads: int = 2) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, hidden_size),
            )
            self.raise_on_forward = False

        def forward(self, x: torch.Tensor, output_attentions: bool = False):
            if self.raise_on_forward:
                raise RuntimeError("Simulated layer failure")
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
            attn_weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_weights, v)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
            h = x + self.o_proj(attn_out)
            h = h + self.mlp(h)
            if output_attentions:
                return (h, attn_weights)
            return (h,)

    class TinyQwenBackbone(nn.Module):
        def __init__(self, vocab_size: int = 16, hidden_size: int = 32, num_layers: int = 2) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.layers = nn.ModuleList([TinyCausalBlock(hidden_size) for _ in range(num_layers)])
            self.norm = nn.LayerNorm(hidden_size)

    class TinyQwenForCausalLM(nn.Module):
        def __init__(self, vocab_size: int = 16, hidden_size: int = 32, num_layers: int = 2) -> None:
            super().__init__()
            self.model = TinyQwenBackbone(vocab_size, hidden_size, num_layers)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def forward(
            self,
            input_ids: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            output_attentions: bool = False,
        ):
            h = inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)
            attns = []
            for layer in self.model.layers:
                out = layer(h, output_attentions=output_attentions)
                h = out[0]
                if output_attentions and len(out) > 1:
                    attns.append(out[1])
            normed = self.model.norm(h)
            logits = self.lm_head(normed)
            return SimpleNamespace(
                logits=logits,
                last_hidden_state=h,
                attentions=tuple(attns) if output_attentions else None,
            )

    class TinyTextEmbedder(nn.Module):
        def __init__(self, hidden_size: int = 32, dit_dim: int = 16) -> None:
            super().__init__()
            self.proj = nn.Linear(hidden_size, dit_dim, bias=False)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this interpreter (Stage 2 requires ComfyUI venv).")
class TestPhase1TorchHooks(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.model = TinyQwenForCausalLM(vocab_size=16, hidden_size=32, num_layers=2).eval()
        self.text_embedder = TinyTextEmbedder(hidden_size=32, dit_dim=16).eval()
        self.tokenizer = DummyTokenizer()
        self.adapter = MossQwen35Adapter(
            model=self.model,
            tokenizer=self.tokenizer,
            text_embedder=self.text_embedder,
            device="cpu",
        )

    def _total_active_hooks(self) -> int:
        return sum(len(layer._forward_hooks) for layer in self.model.model.layers)

    def test_exact_noop_and_zero_hook_leaks(self) -> None:
        text = "blue coat girl"
        tok = self.adapter.tokenize_with_spans(text)
        input_ids = torch.tensor([tok.token_ids], dtype=torch.long)

        with torch.no_grad():
            raw_out = self.model(input_ids=input_ids, output_attentions=True)
            raw_logits = raw_out.logits[0].numpy()
            raw_last_hidden = raw_out.last_hidden_state[0].numpy()

        res = self.adapter.forward_with_hooks(
            text,
            hook_cfg=HookConfig(
                layers=None,
                collect_hidden=True,
                collect_attn=True,
                collect_logits=True,
            ),
        )
        # Zero hook leaks
        self.assertEqual(self._total_active_hooks(), 0)
        # Exact No-Op (0.0 max absolute diff)
        self.assertIsNotNone(res.logits)
        assert res.logits is not None
        self.assertEqual(float(np.max(np.abs(res.logits - raw_logits))), 0.0)
        self.assertEqual(float(np.max(np.abs(res.hidden_states[1] - raw_last_hidden))), 0.0)
        # Attentions collected for both layers with shape (num_heads=2, T, T)
        t_len = len(tok.tokens)
        self.assertEqual(res.attentions[0].shape, (2, t_len, t_len))
        self.assertEqual(res.attentions[1].shape, (2, t_len, t_len))

    def test_hook_cleanup_on_exception(self) -> None:
        self.model.model.layers[1].raise_on_forward = True
        try:
            with self.assertRaises(RuntimeError):
                self.adapter.forward_with_hooks("blue coat girl")
            self.assertEqual(self._total_active_hooks(), 0)
        finally:
            self.model.model.layers[1].raise_on_forward = False

    def test_activation_patching_site_precision(self) -> None:
        base = self.adapter.forward_with_hooks("red coat girl")
        replacement = np.full((32,), 3.5, dtype=np.float32)

        patched = self.adapter.forward_with_hooks(
            "red coat girl",
            hook_cfg=HookConfig(
                layers=None,
                collect_hidden=True,
                patches=(PatchSpec(layer=0, token_idx=1, value=replacement),),
            ),
        )
        self.assertEqual(self._total_active_hooks(), 0)

        # At layer 0: token 1 must equal replacement exactly; tokens 0, 2, 3 must be untouched (0.0 diff)
        self.assertEqual(float(np.max(np.abs(patched.hidden_states[0][1] - replacement))), 0.0)
        self.assertEqual(float(np.max(np.abs(patched.hidden_states[0][0] - base.hidden_states[0][0]))), 0.0)
        self.assertEqual(float(np.max(np.abs(patched.hidden_states[0][2] - base.hidden_states[0][2]))), 0.0)

        # At layer 1: causal attention means token 0 is still unaffected, while token 1+ changes
        self.assertEqual(float(np.max(np.abs(patched.hidden_states[1][0] - base.hidden_states[1][0]))), 0.0)
        self.assertGreater(float(np.max(np.abs(patched.hidden_states[1][1] - base.hidden_states[1][1]))), 0.0)
        self.assertGreater(float(np.max(np.abs(patched.hidden_states[1][3] - base.hidden_states[1][3]))), 0.0)

    def test_gradient_x_input_shape_and_values(self) -> None:
        res = self.adapter.forward_with_hooks(
            "blue coat girl",
            hook_cfg=HookConfig(
                collect_hidden=False,
                collect_attn=False,
                enable_grad_input=True,
                grad_target_token_idx=-1,
            ),
        )
        self.assertEqual(self._total_active_hooks(), 0)
        t_len = len(res.tokenization.tokens)
        self.assertIsNotNone(res.input_embeds)
        self.assertIsNotNone(res.input_grads)
        assert res.input_embeds is not None and res.input_grads is not None
        self.assertEqual(res.input_embeds.shape, (t_len, 32))
        self.assertEqual(res.input_grads.shape, (t_len, 32))
        self.assertTrue(np.all(np.isfinite(res.input_grads)))
        self.assertGreater(float(np.linalg.norm(res.input_grads)), 0.0)

    def test_end_to_end_modules_and_matplotlib_heatmaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            traj = run_trajectory(
                adapter=self.adapter,
                text="red coat girl",
                target_phrases=["coat", "girl"],
                concept_prompts={"intended": "blue coat", "prior": "red coat"},
                intended_concept="intended",
                prior_concept="prior",
                top_k_logit_lens=3,
                include_projector=True,
                no_viz=False,
                output_dir=out_dir,
            )
            self.assertEqual(traj.drift_matrix.shape, (2, 4))
            self.assertIsNotNone(traj.projector_gain)
            assert traj.projector_gain is not None
            self.assertEqual(traj.projector_gain.token_gains.shape, (4,))
            self.assertTrue(Path(str(traj.heatmap_path)).exists())

            def score_fn(fwd):
                return float(fwd.hidden_states[1][-1].sum())

            causal = run_causal_patch(
                adapter=self.adapter,
                clean_text="blue coat girl",
                corrupted_text="red coat girl",
                score_fn=score_fn,
                target_phrases=["girl"],
                no_viz=False,
                output_dir=out_dir,
            )
            self.assertIsNotNone(causal.activation_patch)
            self.assertIsNotNone(causal.grad_input)
            self.assertTrue(Path(str(causal.attn_heatmap_path)).exists())
            self.assertTrue(Path(str(causal.patch_heatmap_path)).exists())
            self.assertEqual(self._total_active_hooks(), 0)


if __name__ == "__main__":
    unittest.main()
