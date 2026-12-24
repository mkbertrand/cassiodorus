"""Boxes of words are cut to the word (stages/first_read/loose_boxes.py)."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.first_read.loose_boxes import fit_word_boxes


def _fit(box: Box, *inked_rows: tuple[int, int, int], text: str = "OMNIUM") -> Word:
    """The word after the step, in a page of lines 50 pixels high; inked_rows: (top, bottom, width) of the ink."""
    is_white = np.full((1000, 1000), 255, np.uint8)
    for top, bottom, width in inked_rows:
        is_white[top:bottom, 110:110 + width] = 0
    letters = [Glyph(c, Box(box.x + 60 * i, box.y, 50, box.h)) for i, c in enumerate(text)]
    line = Line("a", box, [Word(text, box, 0.9, glyphs=letters)])
    around = [Line(f"l{n}", Box(100, 400 + 60 * n, 500, 50), [Word("Dómine", Box(100, 400 + 60 * n, 500, 50))])
              for n in range(8)]
    with tempfile.TemporaryDirectory() as folder:
        cv2.imwrite(f"{folder}/bilevel.png", is_white)
        page = Page(0, 1000, 1000, 300, PageImages("", "", "bilevel.png"),
                    regions=[Region("r", RegionType.TEXT, Box(0, 0, 900, 900), [line, *around])])
        fitted = fit_word_boxes(Book("b", "b", "b", pages=[page]), Workspace(Path(folder)), 1).pages[0].regions[0]
    assert fitted.lines[1:] == around
    assert fitted.lines[0].box == fitted.lines[0].words[0].box
    return fitted.lines[0].words[0]


class LooseBoxTest(unittest.TestCase):
    def test_the_vine_below_a_heading_is_not_the_headings(self):
        word = _fit(Box(100, 50, 400, 190), (52, 150, 300), (185, 238, 380))
        self.assertEqual(word.box, Box(100, 50, 400, 100))
        self.assertEqual({(g.box.y, g.box.h) for g in word.glyphs}, {(50, 100)})

    def test_ends_of_the_row_above_are_not_the_words(self):
        word = _fit(Box(100, 50, 400, 90), (50, 58, 30), (100, 138, 300))
        self.assertEqual(word.box, Box(100, 100, 400, 40))

    def test_accents_and_cedillas_are_the_letters(self):
        box = Box(100, 50, 400, 120)
        self.assertEqual(_fit(box, (52, 62, 20), (70, 150, 300), (160, 168, 15)).box, box)

    def test_a_rule_with_more_ink_than_the_letters_is_none(self):
        self.assertEqual(_fit(Box(100, 50, 400, 80), (52, 80, 20), (120, 126, 380), text="a").box,
                         Box(100, 50, 400, 30))
        box = Box(100, 50, 400, 80)
        self.assertEqual(_fit(box, (52, 58, 20), (120, 126, 380), text="a").box, box)  # no letters at all

    def test_a_box_of_the_usual_height_is_not_looked_at(self):
        box = Box(100, 50, 400, 60)
        self.assertEqual(_fit(box, (52, 72, 300), (98, 106, 300)).box, box)


if __name__ == "__main__":
    unittest.main()
