"""The rules that bind the network that redraws blurry letters; the network itself is a stand-in here."""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.offline.evaluation.font_simulation import Cut, Grade, rebuild_font, simulate
from cassiodorus.shared.core.stage_runner import MissingTool
from cassiodorus.stages.font_loop import average_shapes, letter_redrawing
from cassiodorus.stages.font_loop.letter_redrawing import AveragedLetter, load_letter_network, redraw_letters
from cassiodorus.stages.font_loop.shape_sharpening import sharpen

ROMAN = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/oldstandard/OldStandard-Regular.otf")
BLUR = 7.0  # canvas pixels
CANVAS_SHAPE = 320, 375


def draw_stem(width=30, has_serif=True, top=130, foot=230):
    """A stem, with a thin serif at its foot, as ink on the font builder's canvas."""
    ink = np.zeros(CANVAS_SHAPE, np.float32)
    left = CANVAS_SHAPE[1] // 2 - width // 2
    ink[top:foot, left:left + width] = 1
    if has_serif:
        ink[foot - 5:foot, left - 18:left + width + 18] = 1
    return ink


def average(ink, solid_ink=1.0):
    """The letter as its prints' average shows it, uneven as print is, and that without its blur."""
    grain = cv2.GaussianBlur(np.random.default_rng(1).normal(size=ink.shape).astype(np.float32), (0, 0), 3)
    blurred = np.clip(cv2.GaussianBlur(ink, (0, 0), BLUR) * solid_ink + 0.03 * grain / grain.std(), 0, None)
    return blurred, sharpen(blurred, BLUR / solid_ink, solid_ink)


def build_letter(ink, print_count=100, solid_ink=1.0):
    blurred, sharpened = average(ink, solid_ink)
    return AveragedLetter(blurred, sharpened, (120.0, 255.0), print_count, 14.0)


def to_network(ink, grown_by=0.0):
    """The ink as a network would draw it, its edges `grown_by` pixels of the network's canvas too far out."""
    reduced = cv2.resize(np.pad(ink, ((0, 0), (4, 5))), (192, 160), interpolation=cv2.INTER_AREA)
    return cv2.resize(letter_redrawing._measure_edge_distances(reduced - 0.5), (192, 160),
                      interpolation=cv2.INTER_AREA) + grown_by


def share_ink(a, b):
    """Intersection over union of two letters' ink."""
    a, b = a >= 0.5, b >= 0.5
    return (a & b).sum() / (a | b).sum()


class LetterRedrawingTest(unittest.TestCase):
    def test_a_lost_serif_comes_back(self):
        truth = draw_stem()
        letter = build_letter(truth)
        redrawn = redraw_letters({"l": letter}, BLUR, 1.0, lambda inputs: to_network(truth))
        self.assertEqual(redrawn["l"].shape, CANVAS_SHAPE)
        self.assertGreater(share_ink(redrawn["l"], truth), 0.9)
        self.assertGreater(share_ink(redrawn["l"], truth), share_ink(letter.sharpened, truth) + 0.03)

    def test_what_the_network_is_shown(self):
        shown = []

        def network(inputs):
            shown.append(inputs)
            return to_network(draw_stem())

        letter = build_letter(draw_stem(), solid_ink=0.8)
        redraw_letters({"l": letter}, 6.0, 0.8, network)
        self.assertEqual(shown[0].shape, (5, 160, 192))
        self.assertEqual(shown[0].dtype, np.float32)
        self.assertAlmostEqual(float(shown[0][0].max()), 1.0, delta=0.05)  # solid ink is 1
        self.assertAlmostEqual(float(shown[0][2, 0, 0]), 6.0 * 0.8 / 2 / 8, places=5)  # the blur
        self.assertAlmostEqual(float(shown[0][3, 0, 0]), 14.0 / 30, places=5)  # the x-height
        self.assertAlmostEqual(float(shown[0][4, 80].sum()), (255 - 120) / 2, delta=0.01)  # between the cuts
        self.assertEqual(float(shown[0][4, 80, 60]), 0.0)

    def test_the_font_keeps_its_weight(self):
        """A network that draws every letter too heavy, or too light, is set right by the averages."""
        truth = draw_stem(has_serif=False)
        letters = {"l": build_letter(truth), "I": build_letter(draw_stem(44, has_serif=False))}
        for grown_by in (0.7, -0.7):
            networks = iter([to_network(truth, grown_by), to_network(draw_stem(44, has_serif=False), grown_by)])
            redrawn = redraw_letters(letters, BLUR, 1.0, lambda inputs: next(networks))
            self.assertAlmostEqual((redrawn["l"][180] >= 0.5).sum(), 30, delta=1.5)
            self.assertAlmostEqual((redrawn["I"][180] >= 0.5).sum(), 44, delta=1.5)

    def test_common_letters_set_the_weight(self):
        """Letters printed once, whose shapes are unsure, do not outvote one that was printed often."""
        truth = draw_stem(has_serif=False)
        letters = {"l": build_letter(truth, 100), "I": build_letter(truth, 1), "J": build_letter(truth, 1)}
        networks = iter([to_network(truth), to_network(truth, 0.9), to_network(truth, 0.9)])
        redrawn = redraw_letters(letters, BLUR, 1.0, lambda inputs: next(networks))
        self.assertAlmostEqual((redrawn["l"][180] >= 0.5).sum(), 30, delta=1.5)

    def test_an_invented_letter_is_refused(self):
        letters = {"l": build_letter(draw_stem()), "o": build_letter(draw_stem(50, has_serif=False), 10)}
        invented = np.zeros(CANVAS_SHAPE, np.float32)
        cv2.circle(invented, (187, 180), 45, 1.0, 12)
        networks = iter([to_network(draw_stem()), to_network(invented)])
        self.assertEqual(set(redraw_letters(letters, BLUR, 1.0, lambda inputs: next(networks))), {"l"})

    def test_half_a_letter_is_refused(self):
        """As where a "t" was drawn as an "l": it has the average's ink, but not all of it."""
        whole = np.maximum(np.roll(draw_stem(20, has_serif=False), -20, axis=1), np.roll(draw_stem(20), 25, axis=1))
        half = np.roll(draw_stem(20), 25, axis=1)
        letters = {"l": build_letter(draw_stem()), "n": build_letter(whole, 10)}
        networks = iter([to_network(draw_stem()), to_network(half)])
        self.assertEqual(set(redraw_letters(letters, BLUR, 1.0, lambda inputs: next(networks))), {"l"})

    def test_a_negative_is_refused(self):
        """Paper for ink and ink for paper: turned round, that would explain the average perfectly."""
        letters = {"l": build_letter(draw_stem()), "I": build_letter(draw_stem(44), 10)}
        networks = iter([to_network(draw_stem()), to_network(1 - draw_stem(44))])
        self.assertEqual(set(redraw_letters(letters, BLUR, 1.0, lambda inputs: next(networks))), {"l"})

    def test_an_empty_drawing_is_refused(self):
        letters = {"l": build_letter(draw_stem())}
        self.assertEqual(redraw_letters(letters, BLUR, 1.0, lambda inputs: np.full((160, 192), -5, np.float32)), {})

    def test_a_missing_model_is_named(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(MissingTool, "none.onnx"):
            load_letter_network(Path(folder) / "none.onnx")


    def test_punctuation_is_left_alone(self):
        letters = {"l": build_letter(draw_stem()), "—": build_letter(draw_stem()), "fi": build_letter(draw_stem())}
        redrawn = redraw_letters(letters, BLUR, 1.0, lambda inputs: to_network(draw_stem()))
        self.assertEqual(set(redrawn), {"l", "fi"})


@unittest.skipUnless(ROMAN.exists() and shutil.which("potrace"), "Old Standard or potrace not installed")
class RedrawnTypeTest(unittest.TestCase):
    """Which type the network is asked to redraw: blurry Antiqua."""

    def count_drawings(self, blur, script=None):
        drawings = []

        def network(inputs):
            drawings.append(inputs)
            return np.full((160, 192), -5, np.float32)

        with tempfile.TemporaryDirectory() as folder:
            made = simulate([Cut(ROMAN)], "the quick brown fox jumps over the lazy dog " * 4,
                            Grade(xheight=20, letters=140, blur=blur), 1, Path(folder))
            for page in made.book.pages:
                for region in page.regions:
                    for line in region.lines:
                        line.script = script
            rebuild_font(made, Path(folder) / "font.otf", network)
        return len(drawings)

    def test_blurry_type_is_redrawn(self):
        self.assertGreater(self.count_drawings(1.6), 15)

    def test_sharp_type_is_not(self):
        self.assertEqual(self.count_drawings(0.4), 0)

    def test_fraktur_is_not(self):
        self.assertEqual(self.count_drawings(1.6, "Latf"), 0)


class ShapeRedrawingTest(unittest.TestCase):
    def test_shapes_take_the_redrawn_letters(self):
        truth = draw_stem()
        blurred, sharpened = average(truth)
        neighbour = blurred.copy()
        neighbour[:, :60] = 1.0  # beyond the columns that were sharpened: it is no part of the letter
        shapes = {key: average_shapes._Shape(key, sharpened.copy(), 9, (120.0, 255.0)) for key in ("l", "l.alt")}
        prints = {"l": [SimpleNamespace(xh=12.0), SimpleNamespace(xh=14.0), SimpleNamespace(xh=20.0)]}
        shown = []

        def network(inputs):
            shown.append(inputs)
            return to_network(truth)

        average_shapes._redraw_shapes(shapes, dict.fromkeys(shapes, neighbour), dict.fromkeys(shapes, slice(70, 305)),
                                      prints, BLUR, 1.0, network)
        self.assertGreater(share_ink(shapes["l"].mean, truth), 0.9)
        self.assertGreater(share_ink(shapes["l.alt"].mean, truth), 0.9)
        np.testing.assert_array_equal(shapes["l"].sharpened, sharpened)  # which says where its parts may be joined
        self.assertAlmostEqual(float(shown[0][3, 0, 0]), 14.0 / 30, places=5)
        self.assertEqual(float(shown[0][0, :, :30].max()), 0.0)


if __name__ == "__main__":
    unittest.main()
