"""Local unit tests for PLAN-003 Consumer pipelines (no GPU, no vLLM, no torch required)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from pipelines.caption_vllm import (
    CaptionNormalizationRules,
    main as caption_vllm_main,
    normalize_caption,
    normalize_caption_records,
    prepare_image as vllm_prepare_image,
)
from pipelines.compare_tagger import align_tagger_vs_captions
from pipelines.validate_captions import (
    CaptionItem,
    ScreeningConfig,
    main as validate_captions_main,
    prepare_image as val_prepare_image,
    validate_caption_dataset,
)
from test_phase1_mock import MockTEAdapter
from test_phase2_mock import MockVLMAdapter, _make_test_image


class TestPhase3Pipelines(unittest.TestCase):
    def test_caption_normalization_rules_and_cli(self) -> None:
        rules = CaptionNormalizationRules(
            required_anchors=["silver hair", "blue eyes"],
            anchor_position="prefix",
            replacements={"xyz_code": "navy jacket", "masterpiece": ""},
            forbidden_terms=["worst_quality", "blurry"],
        )
        norm, audit = normalize_caption(
            "masterpiece, wearing xyz_code, blurry, blue eyes, standing",
            rules,
        )
        self.assertIn("silver hair", norm)
        self.assertIn("navy jacket", norm)
        self.assertNotIn("xyz_code", norm)
        self.assertNotIn("blurry", norm)
        self.assertEqual(audit["added_anchors"], ["silver hair"])
        self.assertEqual(audit["removed"], ["blurry"])

        # CLI --mode normalize roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rules_path = tmp_dir / "rules.json"
            rules_path.write_text(
                json.dumps(
                    {
                        "required_anchors": ["silver hair"],
                        "replacements": {"xyz_code": "navy jacket"},
                        "forbidden_terms": ["blurry"],
                    }
                ),
                encoding="utf-8",
            )
            in_jsonl = tmp_dir / "raw.jsonl"
            in_jsonl.write_text(
                json.dumps({"id": "001", "caption": "xyz_code, blurry"}) + "\n",
                encoding="utf-8",
            )
            out_jsonl = tmp_dir / "norm.jsonl"
            rc = caption_vllm_main(
                ["--mode", "normalize", "--input", str(in_jsonl), "--output", str(out_jsonl), "--rules", str(rules_path)]
            )
            self.assertEqual(rc, 0)
            out_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(out_rows), 1)
            self.assertEqual(out_rows[0]["caption"], "silver hair, navy jacket")
            self.assertEqual(out_rows[0]["raw_caption"], "xyz_code, blurry")

    def test_validate_captions_two_pass_screening_and_outlier_viz(self) -> None:
        te_adapter = MockTEAdapter(num_layers=4, hidden_dim=8)
        vlm_adapter = MockVLMAdapter(grid_shape=(2, 2))
        img = _make_test_image(64, 64)

        items = [
            CaptionItem(
                id="good_01",
                caption="blue coat portrait",
                target_phrases=["coat"],
                image=img,
            ),
            CaptionItem(
                id="bad_02",
                caption="red xyz_code coat",
                target_phrases=["xyz_code", "coat"],
                clean_caption="blue xyz_code coat",
                image=img,
            ),
        ]

        def patch_score_fn(fwd):
            return float(np.dot(fwd.hidden_states[te_adapter.num_layers - 1][-1], te_adapter.intended_vec))

        # 1. --no-viz mode: zero PNGs, screening_summary.json written
        with tempfile.TemporaryDirectory() as tmp:
            summary_no_viz = validate_caption_dataset(
                items=items,
                te_adapter=te_adapter,
                output_dir=tmp,
                cfg=ScreeningConfig(
                    concept_vectors={"intended": te_adapter.intended_vec, "prior": te_adapter.prior_vec},
                    intended_concept="intended",
                    prior_concept="prior",
                    outlier_fraction=0.5,
                    viz_outliers=False,
                ),
            )
            self.assertEqual(summary_no_viz["total_captions"], 2)
            self.assertEqual(summary_no_viz["outlier_ids"], ["bad_02"])
            self.assertTrue((Path(tmp) / "screening_summary.json").exists())
            self.assertEqual(list(Path(tmp).rglob("*.png")), [])

        # 2. --viz outlier mode: inspects bad_02 only, renders PNG heatmaps + MD/JSON report
        with tempfile.TemporaryDirectory() as tmp:
            summary_viz = validate_caption_dataset(
                items=items,
                te_adapter=te_adapter,
                vlm_adapter=vlm_adapter,
                output_dir=tmp,
                cfg=ScreeningConfig(
                    concept_vectors={"intended": te_adapter.intended_vec, "prior": te_adapter.prior_vec},
                    intended_concept="intended",
                    prior_concept="prior",
                    outlier_fraction=0.5,
                    viz_outliers=True,
                ),
                patch_score_fn=patch_score_fn,
            )
            self.assertEqual(summary_viz["outlier_ids"], ["bad_02"])
            self.assertEqual(len(summary_viz["outlier_reports"]), 1)
            rep = summary_viz["outlier_reports"][0]
            self.assertTrue(Path(rep["report_md"]).exists())
            self.assertTrue(Path(rep["report_json"]).exists())
            self.assertGreaterEqual(len(list((Path(tmp) / "outliers" / "bad_02").glob("*.png"))), 3)

    def test_vlm_only_mode_cache_reuse_and_max_phrases(self) -> None:
        vlm_adapter = MockVLMAdapter(grid_shape=(2, 2))
        img = _make_test_image(64, 64)

        call_count = 0
        orig_gen = vlm_adapter.generate_with_vision_attn

        def counting_gen(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_gen(*args, **kwargs)

        vlm_adapter.generate_with_vision_attn = counting_gen  # type: ignore[method-assign]

        items = [
            CaptionItem(
                id="img_01",
                caption="dummy",
                target_phrases=["red", "coat", "portrait"],
                image=img,
            ),
        ]

        # VLM-only (te_adapter=None), max_phrases=1 -> 1 base + 1 knockout = 2 calls total (no Pass 2 re-inference)
        with tempfile.TemporaryDirectory() as tmp:
            summary = validate_caption_dataset(
                items=items,
                te_adapter=None,
                vlm_adapter=vlm_adapter,
                output_dir=tmp,
                cfg=ScreeningConfig(
                    outlier_fraction=1.0,
                    max_phrases=1,
                    viz_outliers=True,
                ),
            )
            self.assertEqual(call_count, 2)
            self.assertEqual(summary["total_captions"], 1)
            self.assertIsNone(summary["items"][0]["trajectory"])
            self.assertEqual(len(summary["items"][0]["grounding"]["phrases"]), 1)
            self.assertEqual(len(summary["outlier_reports"]), 1)
            self.assertEqual(len(list((Path(tmp) / "outliers" / "img_01").glob("*.png"))), 1)

        # Validation error when neither adapter/model is provided
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                validate_caption_dataset(items=items, te_adapter=None, vlm_adapter=None, output_dir=tmp)
            with self.assertRaises(ValueError):
                validate_captions_main(["--input", "dummy.json", "--output-dir", tmp])

    def test_te_only_pass2_reuses_pass1_without_reinference(self) -> None:
        te_adapter = MockTEAdapter(num_layers=4, hidden_dim=8)
        forward_calls = 0
        orig_fwd = te_adapter.forward_with_hooks

        def counting_fwd(*args, **kwargs):
            nonlocal forward_calls
            forward_calls += 1
            return orig_fwd(*args, **kwargs)

        te_adapter.forward_with_hooks = counting_fwd  # type: ignore[method-assign]

        items = [
            CaptionItem(id="c1", caption="blue coat portrait", target_phrases=["coat"]),
            CaptionItem(id="c2", caption="red xyz_code coat", target_phrases=["xyz_code"]),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            summary = validate_caption_dataset(
                items=items,
                te_adapter=te_adapter,
                output_dir=tmp,
                cfg=ScreeningConfig(
                    concept_vectors={"intended": te_adapter.intended_vec, "prior": te_adapter.prior_vec},
                    intended_concept="intended",
                    prior_concept="prior",
                    outlier_fraction=0.5,
                    viz_outliers=True,
                ),
            )
            # Only 2 forward passes (1 per item in Pass 1); Pass 2 renders from cached TrajectoryResult
            self.assertEqual(forward_calls, 2)
            self.assertEqual(len(summary["outlier_reports"]), 1)
            self.assertEqual(len(list((Path(tmp) / "outliers" / "c2").glob("*.png"))), 1)

    def test_prepare_image_resize_and_alpha_compositing(self) -> None:
        from PIL import Image

        # 240x120 RGBA image: left half transparent, right half opaque red
        rgba = Image.new("RGBA", (240, 120), (0, 0, 0, 0))
        for x in range(120, 240):
            for y in range(120):
                rgba.putpixel((x, y), (255, 0, 0, 255))

        for fn in (val_prepare_image, vllm_prepare_image):
            # Downscale longest side to 120 + white background for transparent pixels
            out_white = fn(rgba, max_image_size=120, alpha_bg="white")
            self.assertEqual(out_white.mode, "RGB")
            self.assertEqual(out_white.size, (120, 60))
            self.assertEqual(out_white.getpixel((5, 5)), (255, 255, 255))
            self.assertGreater(out_white.getpixel((110, 30))[0], 200)

            # Gray background without upscaling
            out_gray = fn(rgba, max_image_size=500, alpha_bg="gray")
            self.assertEqual(out_gray.size, (240, 120))
            self.assertEqual(out_gray.getpixel((5, 5)), (128, 128, 128))

            # Invalid alpha_bg raises ValueError
            with self.assertRaises(ValueError):
                fn(rgba, alpha_bg="purple")

    def test_compare_tagger_alignment_and_pairwise_cosine(self) -> None:
        te_adapter = MockTEAdapter(num_layers=4, hidden_dim=8)
        rows = [
            {
                "id": "sample_a",
                "tags_text": "1girl, blue coat, portrait",
                "caption": "a girl wearing a blue coat portrait",
            },
            {
                "id": "sample_b",
                "tags_text": "1girl, red xyz_code, coat",
                "caption": "a girl wearing red xyz_code coat",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            summary = align_tagger_vs_captions(
                records=rows,
                te_adapter=te_adapter,
                output_dir=tmp,
                use_projector=True,
                max_tags_per_item=4,
            )
            self.assertEqual(summary["count"], 2)
            self.assertTrue(summary["used_projector"])
            self.assertEqual(summary["pairwise_ids"], ["sample_a", "sample_b"])
            self.assertEqual(len(summary["pairwise_cosine_matrix"]), 2)
            self.assertAlmostEqual(summary["pairwise_cosine_matrix"][0][0], 1.0, places=4)
            self.assertIsNotNone(summary["items"][0]["tag_vs_caption_cosine"])
            self.assertGreater(len(summary["items"][0]["tag_survival"]), 0)
            self.assertTrue((Path(tmp) / "alignment_summary.json").exists())
            self.assertTrue((Path(tmp) / "alignment_report.md").exists())


if __name__ == "__main__":
    unittest.main()
