"""Prints of a rare letter that are too high or too low to be that letter (stages/font_loop/average_shapes.py)."""

import unittest

import cv2
import numpy as np

from cassiodorus.shared.model import Box, Line
from cassiodorus.stages.font_loop.average_shapes import (CANVAS_XHEIGHT_PX, _compute_baseline_row, _compute_canvas_size,
                                                         _compute_reduced_size, _find_all_agreements, _has_wrong_height,
                                                         _Print)

LETTER_WIDTH_PX = 80  # canvas pixels
STEM_PX = 20


def draw_letter(label: str, height: float) -> np.ndarray:
    """A letter of block strokes, as high as so many x-heights, on the reduced canvas, as bytes."""
    canvas_width, canvas_height = _compute_canvas_size()
    canvas = np.zeros((canvas_height, canvas_width), np.uint8)
    base = round(_compute_baseline_row())
    top, x_top, left = base - round(height * CANVAS_XHEIGHT_PX), base - CANVAS_XHEIGHT_PX, canvas_width // 2 - 40
    right, middle = left + LETTER_WIDTH_PX, left + LETTER_WIDTH_PX // 2
    strokes = {"b": [(left, top, left + STEM_PX, base), (left, x_top, right, x_top + STEM_PX),
                     (left, base - STEM_PX, right, base), (right - STEM_PX, x_top, right, base)],
               "d": [(right - STEM_PX, top, right, base), (left, x_top, right, x_top + STEM_PX),
                     (left, base - STEM_PX, right, base), (left, x_top, left + STEM_PX, base)],
               "H": [(left, top, left + STEM_PX, base), (right - STEM_PX, top, right, base),
                     (left, (top + base) // 2 - 10, right, (top + base) // 2 + 10)],
               "I": [(middle - STEM_PX // 2, top, middle + STEM_PX // 2, base), (left, top, right, top + STEM_PX),
                     (left, base - STEM_PX, right, base)]}
    for x0, y0, x1, y1 in strokes[label]:
        canvas[y0:y1, x0:x1] = 255
    return cv2.resize(canvas, _compute_reduced_size(), interpolation=cv2.INTER_AREA)


def make_prints(label: str, heights: list[float]) -> tuple[list[_Print], np.ndarray]:
    line = Line("l", Box(0, 0, 1000, 100), [])
    prints = [_Print(0, line, label, 0, LETTER_WIDTH_PX, CANVAS_XHEIGHT_PX, True, None, center_x=LETTER_WIDTH_PX / 2)
              for _ in heights]
    return prints, np.stack([draw_letter(label, height) for height in heights])


class LetterHeightTest(unittest.TestCase):
    def find_fitting(self, known: dict[str, float], heights: list[float]) -> list[bool]:
        """Which of an I's prints show it, in a font with ten prints of each known letter, of the given heights."""
        letters = {label: make_prints(label, [height] * 10) for label, height in known.items()}
        letters["I"] = make_prints("I", heights)
        _find_all_agreements({label: prints for label, (prints, _) in letters.items()},
                             {label: crops for label, (_, crops) in letters.items()})
        return [print_.fits and print_.group == 0 for print_ in letters["I"][0]]

    def test_letters_of_larger_type_are_left_out(self):
        """The Missale's small bold had an I, a Q and three figures of the text's type, 2.2 x-heights high."""
        known = {"b": 1.45, "d": 1.45, "H": 1.4}
        self.assertEqual(self.find_fitting(known, [1.4, 1.4, 2.1, 2.1, 2.1]), [True, True, False, False, False])

    def test_a_face_of_high_capitals_keeps_them(self):
        known = {"b": 2.0, "d": 2.0, "H": 2.0}
        self.assertEqual(self.find_fitting(known, [1.3, 2.1, 2.1, 2.1]), [False, True, True, True])

    def test_few_known_letters_tell_no_height(self):
        self.assertEqual(self.find_fitting({"b": 1.4, "d": 1.4}, [1.4, 1.4, 2.1, 2.1, 2.1]), [False] * 2 + [True] * 3)

    def test_which_letters_have_a_highest_height(self):
        for label, top, is_wrong in (("I", 1.9, True), ("k", 1.9, True), ("3", 1.9, True), ("I", 1.7, False),
                                     ("3", 1.0, False), ("É", 1.9, False), ("ß", 1.9, False), ("x", 1.0, False)):
            self.assertEqual(_has_wrong_height(label, top, 0.0, False, 1.8), is_wrong, label)


if __name__ == "__main__":
    unittest.main()
