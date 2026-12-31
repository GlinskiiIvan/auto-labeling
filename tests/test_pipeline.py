"""Smoke tests for rendering and the batch pipeline (no SAM 3 weights needed)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from autolabel.config import Config, ConfigError, PromptSpec, normalize_prompts
from autolabel.pipeline import run
from autolabel.types import Prediction


class DummyBackend:
    """Draws two rectangles for 'person' and nothing for any other prompt."""

    def __init__(self, width: int = 64, height: int = 48) -> None:
        self.width = width
        self.height = height

    def set_image(self, image: Image.Image) -> None:
        assert image.size == (self.width, self.height)

    def predict(self, prompt: str) -> Prediction:
        if prompt != "person":
            return Prediction(
                masks=np.zeros((0, self.height, self.width), dtype=bool),
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
            )

        masks = np.zeros((2, self.height, self.width), dtype=bool)
        masks[0, 5:15, 4:14] = True
        masks[1, 20:35, 30:55] = True
        boxes = np.array([[4, 5, 14, 15], [30, 20, 55, 35]], dtype=np.float32)
        scores = np.array([0.9, 0.75], dtype=np.float32)
        return Prediction(masks=masks, boxes=boxes, scores=scores)


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input_dir = self.root / "inputs"
        self.output_dir = self.root / "outputs"
        self.input_dir.mkdir()
        Image.new("RGB", (64, 48), (10, 20, 30)).save(self.input_dir / "sample.png")
        self.config = Config(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            prompts=(
                PromptSpec(label="person", text="person"),
                PromptSpec(label="nothing", text="nothing"),
            ),
            save_instance_masks=True,
            mask_alpha=0.5,
            draw_boxes=True,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_run_writes_expected_files(self) -> None:
        summary = run(self.config, DummyBackend())
        self.assertEqual(summary.images_processed, 1)
        self.assertEqual(summary.images_failed, 0)
        self.assertEqual(summary.instances_total, 2)

        for stem in ("sample__person", "sample__nothing"):
            for kind in ("masks", "overlays", "transparent"):
                self.assertTrue((self.output_dir / kind / f"{stem}.png").is_file())
        self.assertTrue(
            (self.output_dir / "masks_instances" / "sample__person__000.png").is_file()
        )
        self.assertTrue(
            (self.output_dir / "masks_instances" / "sample__person__001.png").is_file()
        )
        self.assertFalse(
            (self.output_dir / "masks_instances" / "sample__nothing__000.png").exists()
        )

        mask = np.asarray(
            Image.open(self.output_dir / "masks" / "sample__person.png")
        )
        self.assertEqual(mask.shape, (48, 64))
        self.assertEqual(mask[10, 8], 255)
        self.assertEqual(mask[0, 0], 0)

        cutout = Image.open(self.output_dir / "transparent" / "sample__person.png")
        self.assertEqual(cutout.mode, "RGBA")
        alpha = np.asarray(cutout.getchannel("A"))
        self.assertEqual(alpha[10, 8], 255)
        self.assertEqual(alpha[0, 0], 0)

        empty_cutout = np.asarray(
            Image.open(self.output_dir / "transparent" / "sample__nothing.png").getchannel(
                "A"
            )
        )
        self.assertEqual(int(empty_cutout.max()), 0)

        metadata = json.loads(
            (self.output_dir / "metadata" / "sample.json").read_text(encoding="utf-8")
        )
        self.assertEqual(list(metadata["prompts"]), ["person", "nothing"])
        person = metadata["prompts"]["person"]
        self.assertEqual(person["num_instances"], 2)
        self.assertEqual(person["instances"][0]["score"], 0.9)
        self.assertEqual(person["outputs"]["mask"], "masks/sample__person.png")
        self.assertEqual(metadata["prompts"]["nothing"]["num_instances"], 0)
        self.assertEqual(metadata["prompts"]["nothing"]["union_area_px"], 0)

    def test_skip_existing(self) -> None:
        backend = DummyBackend()
        run(self.config, backend)
        config = Config(**{**self.config.__dict__, "skip_existing": True})
        summary = run(config, backend)
        self.assertEqual(summary.images_skipped, 1)
        self.assertEqual(summary.images_processed, 0)

    def test_duplicate_prompt_labels_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            normalize_prompts(
                [
                    {"label": "my class", "text": "cat"},
                    {"label": "my_class", "text": "dog"},
                ]
            )


if __name__ == "__main__":
    unittest.main()
