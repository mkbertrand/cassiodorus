"""The training code for the network that redraws blurry letters."""

import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.offline.training.typeface_letters import TYPEFACES_FILE, draw_face
from cassiodorus.shared.core.repository_paths import REPOSITORY_ROOT
from cassiodorus.stages.font_loop.letter_redrawing import AveragedLetter, load_letter_network, redraw_letters
from cassiodorus.stages.font_loop.shape_sharpening import sharpen

ROMAN = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/oldstandard/OldStandard-Regular.otf")
TORCH_PYTHON = REPOSITORY_ROOT / ".venv-kraken" / "bin" / "python"


def run_with_torch(*arguments):
    """A Python module run in the environment with PyTorch, without a graphics card."""
    environment = {**os.environ, "HIP_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2",
                   "PYTHONPATH": str(REPOSITORY_ROOT / "src")}
    return subprocess.run([TORCH_PYTHON, "-m", *map(str, arguments)], cwd=Path(__file__).parent, env=environment,
                          capture_output=True, text=True, timeout=300)


class TypefaceListTest(unittest.TestCase):
    def test_typefaces_are_free_and_kept_apart(self):
        with TYPEFACES_FILE.open(encoding="utf-8", newline="") as f:
            faces = list(csv.DictReader(f))
        self.assertGreater(len(faces), 300)
        self.assertEqual({face["license"] for face in faces}, {"OFL-1.1", "GUST-FL", "Apache-2.0"})
        learned, unseen = ({face["family"] for face in faces if face["split"] == split} for split in ("train", "test"))
        self.assertTrue(learned and unseen)
        self.assertFalse(learned & unseen)


@unittest.skipUnless(ROMAN.exists(), "Old Standard not installed")
class DrawFaceTest(unittest.TestCase):
    def test_letters_have_the_averages_size_and_place(self):
        drawn = draw_face(str(ROMAN))
        self.assertGreater(len(drawn), 100)
        self.assertEqual(drawn["x"].shape, (160, 192))
        rows = np.flatnonzero((drawn["x"] > 0).any(axis=1))
        self.assertAlmostEqual(rows[-1] - rows[0] + 1, 50, delta=1)  # its x-height
        self.assertAlmostEqual(rows[-1], 113, delta=1)  # stands on the baseline
        columns = np.flatnonzero((drawn["x"] > 0).any(axis=0))
        self.assertAlmostEqual((columns[0] + columns[-1]) / 2, 95.5, delta=1)


@unittest.skipUnless(TORCH_PYTHON.exists() and ROMAN.exists(), "the environment with PyTorch is not set up")
class TrainingTest(unittest.TestCase):
    def test_simulator_and_network(self):
        result = run_with_torch("unittest", "letter_training_checks")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_model_is_trained_further_and_used(self):
        """A model of a step or two draws nearly the sharpened letters, through OpenCV as through PyTorch."""
        drawn = draw_face(str(ROMAN))
        with tempfile.TemporaryDirectory() as folder:
            letters, model = Path(folder), Path(folder) / "tried.pt"
            np.save(letters / "distances.npy", np.stack([drawn[c] for c in "abcdefgh"]))
            with (letters / "letters.csv").open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows([("row", "split", "family", "style", "character", "file"),
                                         *((row, "test" if c in "gh" else "train", "Old Standard", "Regular", c, "a.otf")
                                           for row, c in enumerate("abcdefgh"))])
            for steps in (1, 2):
                result = run_with_torch("cassiodorus.offline.training.train_letter_network", letters, model, "--steps",
                                        steps, "--device", "cpu", "--batch", 2)
                self.assertIn(f"step {steps} of {steps}, 2 letters", result.stdout, result.stderr)
            network = load_letter_network(model.with_suffix(".onnx"))
        ink = np.zeros((320, 375), np.float32)
        ink[130:230, 172:202] = 1
        average = cv2.GaussianBlur(ink, (0, 0), 6)
        redrawn = redraw_letters({"l": AveragedLetter(average, sharpen(average, 6), (140.0, 234.0), 50, 14.0)}, 6.0,
                                 1.0, network)["l"]
        self.assertAlmostEqual((redrawn[180] >= 0.5).sum(), 30, delta=2)
        self.assertGreater(((redrawn >= 0.5) & (ink > 0)).sum() / ((redrawn >= 0.5) | (ink > 0)).sum(), 0.9)


if __name__ == "__main__":
    unittest.main()
