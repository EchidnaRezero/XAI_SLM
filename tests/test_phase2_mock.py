"""Phase 2 Stage 1 local tests (Pure Python / NumPy / PIL — no PyTorch required).

Verifies Module 3 (vision_grounding: spatial attention aggregation, Visual Knockout
grounded vs hallucinated classification, --no-viz batch JSON), Image Spatial 2D
heatmap overlay rendering, and Before/After Markdown/JSON reports.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xai_slm.adapters.base import (
    BaseModelAdapter,
    ForwardResult,
    HookConfig,
    MaskRegion,
    TokenSpan,
    TokenizationResult,
    VisionAttnResult,
)
from xai_slm.adapters.vlm_qwen import mask_image_regions
from xai_slm.modules.vision_grounding import (
    run_vision_grounding,
    run_vision_grounding_batch,
)
from xai_slm.viz.report import export_json_report, export_markdown_report


def _make_test_image(height: int = 64, width: int = 64) -> np.ndarray:
    """Create a synthetic RGB image with a bright red square in top-right quadrant (patch 0, 1)."""
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    # Top-right quadrant: bright red (represents the grounded object "red hat")
    img[0 : height // 2, width // 2 : width] = np.array([230, 30, 30], dtype=np.uint8)
    return img


class MockVLMAdapter(BaseModelAdapter):
    """Deterministic NumPy-only VLM mock:
    - 'red hat' is visually grounded on the bright red top-right quadrant (patch (0, 1)).
      When that region is masked (red channel drops), 'red hat' disappears from the caption.
    - 'wooden chair' is a language-prior hallucination: it persists with nearly unchanged
      probability regardless of masking.
    """

    def __init__(self, grid_shape: tuple[int, int] = (2, 2)) -> None:
        self.grid_shape = grid_shape

    @property
    def num_layers(self) -> int:
        return 2

    def tokenize_with_spans(self, text: str) -> TokenizationResult:
        words = text.split(" ")
        spans: list[TokenSpan] = []
        cursor = 0
        for idx, w in enumerate(words):
            start = text.find(w, cursor)
            end = start + len(w)
            cursor = end
            spans.append(TokenSpan(idx, w, idx + 1, start, end))
        return TokenizationResult(
            text=text,
            tokens=words,
            token_ids=[s.token_id for s in spans],
            spans=spans,
        )

    def forward_with_hooks(self, text: str, image=None, hook_cfg: HookConfig | None = None) -> ForwardResult:
        tok = self.tokenize_with_spans(text)
        return ForwardResult(tokenization=tok)

    def generate_with_vision_attn(
        self,
        image,
        prompt: str,
        max_new_tokens: int = 32,
        mask_regions: Sequence[MaskRegion] | None = None,
        **kwargs,
    ) -> VisionAttnResult:
        active = mask_image_regions(image, mask_regions, return_pil=False) if mask_regions else np.asarray(image)
        h, w = active.shape[:2]
        top_right = active[0 : h // 2, w // 2 : w]
        # Check if the red visual cue in top-right is still intact
        red_cue_present = float(top_right[..., 0].mean() - top_right[..., 1].mean()) > 80.0

        if red_cue_present:
            caption = "girl wearing red hat near wooden chair"
            tokens = caption.split(" ")
            probs = np.array([0.92, 0.88, 0.91, 0.90, 0.85, 0.78, 0.80], dtype=np.float32)
        else:
            caption = "girl standing near wooden chair"
            tokens = caption.split(" ")
            probs = np.array([0.90, 0.84, 0.85, 0.77, 0.79], dtype=np.float32)

        tok_res = self.tokenize_with_spans(caption)
        g = len(tokens)
        maps = np.full((g, self.grid_shape[0], self.grid_shape[1]), 0.1, dtype=np.float32)
        for idx, tok in enumerate(tokens):
            if tok in ("red", "hat"):
                maps[idx, 0, 1] = 0.85  # Strong attention to top-right red quadrant
            elif tok in ("wooden", "chair"):
                maps[idx, 1, 1] = 0.55  # Attends bottom-right, but actually hallucinated

        return VisionAttnResult(
            prompt=prompt,
            generated_text=caption,
            generated_tokens=tok_res.tokens,
            generated_token_ids=tok_res.token_ids,
            generated_token_probs=probs,
            vision_attn_maps=maps,
            grid_shape=self.grid_shape,
            spans=tok_res.spans,
        )


class TestPhase2Mock(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = MockVLMAdapter(grid_shape=(2, 2))
        self.image = _make_test_image(64, 64)

    def test_mask_image_regions_non_mutating(self) -> None:
        original_copy = self.image.copy()
        region = MaskRegion(patch_coords=((0, 1),), grid_shape=(2, 2), fill_mode="zero")
        masked = mask_image_regions(self.image, [region], return_pil=False)

        # Original image is never mutated
        np.testing.assert_array_equal(self.image, original_copy)
        # Top-right quadrant is zeroed out; bottom-left quadrant is unchanged
        self.assertEqual(int(masked[0:32, 32:64].sum()), 0)
        np.testing.assert_array_equal(masked[32:64, 0:32], original_copy[32:64, 0:32])

    def test_vision_grounding_grounded_vs_hallucinated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            res = run_vision_grounding(
                adapter=self.adapter,
                image=self.image,
                prompt="Describe the image.",
                target_phrases=["red hat", "wooden chair"],
                top_k_patches=1,
                drop_threshold=0.25,
                no_viz=False,
                output_dir=out_dir,
            )

            by_phrase = {p.phrase: p for p in res.phrases}
            self.assertEqual(by_phrase["red hat"].label, "grounded")
            self.assertFalse(by_phrase["red hat"].present_after)
            self.assertEqual(by_phrase["red hat"].peak_patch, (0, 1))

            self.assertEqual(by_phrase["wooden chair"].label, "hallucinated")
            self.assertTrue(by_phrase["wooden chair"].present_after)
            self.assertLess(by_phrase["wooden chair"].relative_drop, 0.1)

            self.assertEqual(res.grounded_count, 1)
            self.assertEqual(res.hallucinated_count, 1)
            self.assertAlmostEqual(res.hallucination_rate, 0.5, places=5)

            # Verify Image Spatial overlay PNGs were generated and valid
            for p in res.phrases:
                self.assertIsNotNone(p.heatmap_path)
                png = Path(str(p.heatmap_path))
                self.assertTrue(png.exists())
                self.assertTrue(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

            # Verify Markdown & JSON reports
            md_path = out_dir / "grounding_report.md"
            md = export_markdown_report(
                title="Phase 2 Grounding Report",
                grounding=res,
                heatmap_paths={p.phrase: str(p.heatmap_path) for p in res.phrases},
                output_path=md_path,
            )
            self.assertTrue(md_path.exists())
            self.assertIn("Module 3 — VLM Vision-Text Grounding & Visual Knockout", md)
            self.assertIn("GROUNDED", md)
            self.assertIn("HALLUCINATED", md)

            json_path = export_json_report(res, out_dir / "grounding_report.json")
            self.assertTrue(json_path.exists())
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["grounded_count"], 1)
            self.assertEqual(loaded["hallucinated_count"], 1)

    def test_vision_grounding_no_viz_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "batch_grounding.json"
            records = run_vision_grounding_batch(
                adapter=self.adapter,
                items=[
                    {
                        "id": "img_001",
                        "image": self.image,
                        "prompt": "Describe the image.",
                        "target_phrases": ["red hat", "wooden chair"],
                    },
                    {
                        "id": "img_002",
                        "image": self.image,
                        "prompt": "Caption:",
                        "target_phrases": ["red hat"],
                    },
                ],
                top_k_patches=1,
                no_viz=True,
                output_json_path=json_path,
            )
            self.assertEqual(len(records), 2)
            self.assertTrue(json_path.exists())
            self.assertEqual(list(Path(tmp).glob("*.png")), [])
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["count"], 2)
            self.assertEqual(loaded["items"][0]["id"], "img_001")


if __name__ == "__main__":
    unittest.main()
