"""Stage 1 local tests (Pure Python / NumPy — no PyTorch required).

Verifies Module 1 (trajectory), Module 2 (causal_patch), --no-viz batch JSON,
Layer x Token and Token x Token heatmap rendering, and JSON/MD report export.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Ensure src/ is importable without installing the package
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xai_slm.adapters.base import (
    BaseModelAdapter,
    ForwardResult,
    HookConfig,
    ProjectionResult,
    TokenSpan,
    TokenizationResult,
)
from xai_slm.modules.causal_patch import (
    compute_grad_input_attribution,
    extract_token_attention,
    run_activation_patching,
    run_causal_patch,
)
from xai_slm.modules.trajectory import run_trajectory, run_trajectory_batch
from xai_slm.viz.heatmaps import render_layer_token_heatmap, render_token_token_heatmap
from xai_slm.viz.report import export_json_report, export_markdown_report


class MockTEAdapter(BaseModelAdapter):
    """Deterministic NumPy-only mock adapter with controlled drift, patching, and sink behavior."""

    VOCAB = ["<bos>", "blue", "coat", "red", "coat_prior", "xyz", "_", "code", "portrait"]

    def __init__(self, num_layers: int = 4, hidden_dim: int = 8) -> None:
        self._num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.intended_vec = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        self.prior_vec = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        self.rare_vec = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
        self.unembed_w = np.zeros((hidden_dim, len(self.VOCAB)), dtype=np.float32)
        self.unembed_w[0, 1] = 6.0  # intended -> "blue"
        self.unembed_w[1, 4] = 6.0  # prior -> "coat_prior"
        self.unembed_w[2, 5] = 6.0  # rare -> "xyz"

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def tokenize_with_spans(self, text: str) -> TokenizationResult:
        tokens: list[str] = ["<bos>"]
        spans: list[TokenSpan] = [TokenSpan(0, "<bos>", 0, 0, 0)]
        cursor = 0
        for raw_word in text.split(" "):
            start = text.find(raw_word, cursor)
            end = start + len(raw_word)
            cursor = end
            if raw_word == "xyz_code":
                # Simulate 3-subword split for an unknown custom trigger
                parts = [("xyz", start, start + 3), ("_", start + 3, start + 4), ("code", start + 4, end)]
                for p, s, e in parts:
                    tid = self.VOCAB.index(p) if p in self.VOCAB else len(self.VOCAB) - 1
                    spans.append(TokenSpan(len(tokens), p, tid, s, e))
                    tokens.append(p)
            else:
                tid = self.VOCAB.index(raw_word) if raw_word in self.VOCAB else len(self.VOCAB) - 1
                spans.append(TokenSpan(len(tokens), raw_word, tid, start, end))
                tokens.append(raw_word)
        token_ids = [s.token_id for s in spans]
        return TokenizationResult(text=text, tokens=tokens, token_ids=token_ids, spans=spans)

    def decode_token_id(self, token_id: int) -> str:
        return self.VOCAB[token_id] if 0 <= token_id < len(self.VOCAB) else f"tok_{token_id}"

    def forward_with_hooks(
        self,
        text: str,
        image=None,
        hook_cfg: HookConfig | None = None,
    ) -> ForwardResult:
        cfg = hook_cfg or HookConfig()
        tok = self.tokenize_with_spans(text)
        t_len = len(tok.tokens)
        has_red_context = "red" in tok.tokens

        # Build base hidden states per layer with causal propagation from token 1 -> last token
        hidden_by_layer: dict[int, np.ndarray] = {}
        patches_by_layer: dict[int, list] = {}
        for p in cfg.patches:
            patches_by_layer.setdefault(p.layer, []).append(p)

        prev_h = np.zeros((t_len, self.hidden_dim), dtype=np.float32)
        for i, tok_str in enumerate(tok.tokens):
            if tok_str in ("xyz", "_", "code"):
                prev_h[i] = self.rare_vec.copy()
            elif tok_str == "red":
                prev_h[i] = self.prior_vec.copy()
            else:
                prev_h[i] = self.intended_vec.copy()

        for layer in range(self._num_layers):
            cur_h = prev_h.copy()
            # Layer 1+ mixes token 1 (context) into the final token to simulate contextual drift
            if layer >= 1 and t_len > 2:
                alpha = 0.25 * layer
                cur_h[-1] = (1.0 - alpha) * cur_h[-1] + alpha * prev_h[1]
            if layer in patches_by_layer:
                for patch in patches_by_layer[layer]:
                    if isinstance(patch.token_idx, int):
                        cur_h[patch.token_idx] = np.asarray(patch.value, dtype=np.float32)
                    else:
                        for tidx in patch.token_idx:
                            cur_h[int(tidx)] = np.asarray(patch.value, dtype=np.float32)
            hidden_by_layer[layer] = cur_h
            prev_h = cur_h

        target_layers = set(range(self._num_layers)) if cfg.layers is None else set(cfg.layers)
        out_hidden = (
            {l: hidden_by_layer[l] for l in range(self._num_layers) if l in target_layers}
            if cfg.collect_hidden
            else {}
        )

        # Synthetic 2-head causal attention with heavy sink mass on token 0 (<bos>)
        out_attn: dict[int, np.ndarray] = {}
        if cfg.collect_attn:
            base_attn = np.zeros((2, t_len, t_len), dtype=np.float32)
            for row in range(t_len):
                if row == 0:
                    base_attn[:, row, 0] = 1.0
                else:
                    base_attn[:, row, 0] = 0.70  # Template sink on <bos>
                    base_attn[:, row, 1] = 0.20 if has_red_context else 0.10
                    rem = 1.0 - base_attn[0, row, 0] - base_attn[0, row, 1]
                    base_attn[:, row, row] = rem
            for l in range(self._num_layers):
                if l in target_layers:
                    out_attn[l] = base_attn.copy()

        # Synthetic Gradient x Input: <bos> has ~0 gradient (true sink), semantic tokens have high grad
        in_embeds = None
        in_grads = None
        if cfg.enable_grad_input:
            in_embeds = np.ones((t_len, self.hidden_dim), dtype=np.float32)
            in_grads = np.zeros((t_len, self.hidden_dim), dtype=np.float32)
            in_grads[0] = 0.001  # Sink token: high attention, negligible gradient
            for i in range(1, t_len):
                in_grads[i] = 1.0 if i == 1 else 0.5

        return ForwardResult(
            tokenization=tok,
            hidden_states=out_hidden,
            attentions=out_attn,
            logits=None,
            input_embeds=in_embeds,
            input_grads=in_grads,
        )

    def project_to_dit(self, hidden_states: np.ndarray) -> ProjectionResult:
        # Attenuate rare_vec (dim 2) by 0.2x, amplify intended_vec (dim 0) by 1.5x
        weights = np.array([1.5, 1.0, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        projected = hidden_states * weights[None, :]
        in_norms = np.linalg.norm(hidden_states, axis=-1)
        out_norms = np.linalg.norm(projected, axis=-1)
        gain = out_norms / np.maximum(in_norms, 1e-8)
        return ProjectionResult(
            projected=projected,
            input_norms=in_norms,
            output_norms=out_norms,
            pass_through_gain=gain,
        )

    def unembed_logits(self, hidden_state: np.ndarray) -> np.ndarray:
        return hidden_state @ self.unembed_w


class TestPhase1Mock(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = MockTEAdapter(num_layers=4, hidden_dim=8)

    def test_module1_trajectory_and_projector_gain(self) -> None:
        res = run_trajectory(
            adapter=self.adapter,
            text="red xyz_code coat",
            target_phrases=["xyz_code", "coat"],
            concept_vectors={
                "intended": self.adapter.intended_vec,
                "prior": self.adapter.prior_vec,
            },
            intended_concept="intended",
            prior_concept="prior",
            top_k_logit_lens=3,
            include_projector=True,
            no_viz=True,
        )

        # Subword decomposition: xyz_code splits into 3, coat is 1
        decomps = {d.phrase: d for d in res.subword_decompositions}
        self.assertEqual(decomps["xyz_code"].subword_count, 3)
        self.assertEqual(decomps["coat"].subword_count, 1)

        # Drift matrix shape = (num_layers, num_tokens)
        self.assertEqual(res.drift_matrix.shape, (4, len(res.tokens)))
        # Drift on "coat" increases across layers due to "red" context mixing
        coat_drift = res.phrase_trajectories["coat"]["drift"]
        self.assertGreater(coat_drift[-1], coat_drift[0])

        # Logit lens populated for target phrases
        self.assertIn("coat", res.logit_lens)
        self.assertEqual(len(res.logit_lens["coat"]), 4)
        self.assertEqual(res.logit_lens["coat"][0].top_tokens[0][0], "blue")

        # Projector pass-through gain: rare trigger attenuated (~0.2) vs natural word (>1.0)
        self.assertIsNotNone(res.projector_gain)
        assert res.projector_gain is not None
        self.assertLess(res.projector_gain.phrase_mean_gain["xyz_code"], 0.3)
        self.assertGreater(res.projector_gain.phrase_mean_gain["coat"], 1.0)
        self.assertIsNone(res.heatmap_path)

    def test_module1_no_viz_batch_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "batch_metrics.json"
            records = run_trajectory_batch(
                adapter=self.adapter,
                texts=["blue coat", "red xyz_code coat"],
                target_phrases_per_text=[["coat"], ["xyz_code", "coat"]],
                concept_vectors={"intended": self.adapter.intended_vec},
                intended_concept="intended",
                no_viz=True,
                output_json_path=json_path,
            )
            self.assertEqual(len(records), 2)
            self.assertTrue(json_path.exists())
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["count"], 2)
            # Ensure no PNG files were rendered in --no-viz mode
            self.assertEqual(list(Path(tmp).glob("*.png")), [])

    def test_module2_attention_patching_and_sink_separation(self) -> None:
        def score_fn(fwd: ForwardResult) -> float:
            last_h = fwd.hidden_states[self.adapter.num_layers - 1][-1]
            return float(np.dot(last_h, self.adapter.intended_vec))

        attn_res = extract_token_attention(
            adapter=self.adapter,
            text="red coat portrait",
            target_phrases=["portrait"],
        )
        self.assertEqual(attn_res.token_token_matrix.shape, (len(attn_res.tokens), len(attn_res.tokens)))
        self.assertIn("portrait", attn_res.target_top_sources)

        patch_res = run_activation_patching(
            adapter=self.adapter,
            clean_text="blue coat portrait",
            corrupted_text="red coat portrait",
            score_fn=score_fn,
        )
        self.assertGreater(patch_res.clean_score, patch_res.corrupted_score)
        # Patching token 1 ("red" <- "blue") at layer 0 should recover the output cleanly
        self.assertAlmostEqual(float(patch_res.recovery_matrix[0, 1]), 1.0, places=4)
        # Patching <bos> (token 0) at layer 0 should have ~0 recovery
        self.assertAlmostEqual(float(patch_res.recovery_matrix[0, 0]), 0.0, places=4)

        grad_res = compute_grad_input_attribution(
            adapter=self.adapter,
            text="red coat portrait",
            attention_matrix=attn_res.token_token_matrix,
        )
        self.assertAlmostEqual(float(grad_res.normalized_scores.sum()), 1.0, places=5)
        sink_tokens = [s["token"] for s in grad_res.sink_candidates]
        self.assertIn("<bos>", sink_tokens)

    def test_viz_heatmaps_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            traj = run_trajectory(
                adapter=self.adapter,
                text="red xyz_code coat",
                target_phrases=["xyz_code", "coat"],
                concept_vectors={
                    "intended": self.adapter.intended_vec,
                    "prior": self.adapter.prior_vec,
                },
                intended_concept="intended",
                prior_concept="prior",
                no_viz=False,
                output_dir=out_dir,
            )

            def score_fn(fwd: ForwardResult) -> float:
                last_h = fwd.hidden_states[self.adapter.num_layers - 1][-1]
                return float(np.dot(last_h, self.adapter.intended_vec))

            causal = run_causal_patch(
                adapter=self.adapter,
                clean_text="blue coat portrait",
                corrupted_text="red coat portrait",
                score_fn=score_fn,
                target_phrases=["portrait"],
                no_viz=False,
                output_dir=out_dir,
            )

            # Verify PNG heatmaps exist and have valid PNG signature
            for p_str in (traj.heatmap_path, causal.attn_heatmap_path, causal.patch_heatmap_path):
                self.assertIsNotNone(p_str)
                p = Path(str(p_str))
                self.assertTrue(p.exists())
                self.assertTrue(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            # Verify JSON & Markdown exporters
            json_out = export_json_report({"trajectory": traj.to_dict(), "causal": causal.to_dict()}, out_dir / "report.json")
            self.assertTrue(json_out.exists())
            md_path = out_dir / "report.md"
            md_text = export_markdown_report(
                title="Phase 1 Diagnostic Report",
                trajectory=traj,
                causal=causal,
                heatmap_paths={
                    "Trajectory Layer x Token": str(traj.heatmap_path),
                    "Attention Token x Token": str(causal.attn_heatmap_path),
                    "Patching Layer x Token": str(causal.patch_heatmap_path),
                },
                output_path=md_path,
            )
            self.assertTrue(md_path.exists())
            self.assertIn("Module 1 — Layer-wise Concept Trajectory", md_text)
            self.assertIn("Module 2 — Token Flow & Causal Patching", md_text)
            self.assertIn("Sink Candidate Token", md_text)


if __name__ == "__main__":
    unittest.main()
