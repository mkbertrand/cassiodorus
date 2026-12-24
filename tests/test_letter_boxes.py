"""The boxes of a short line's letters, measured on their own ink."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.font_loop.letter_boxes import find_letter_boxes, fit_letter_boxes

SMALL_HEIGHT, TALL_HEIGHT, LETTER_WIDTH, GAP = 23, 35, 14, 5


class LetterBoxesTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((200, 900), bool)

    def print_word(self, text: str, x: int = 40, foot: int = 100) -> tuple[Word, list[Box]]:
        """A word of upright bars, with a dot over each i; its letters' boxes are the reader's: each the next one's."""
        boxes = []
        for letter in text:
            height = TALL_HEIGHT if letter.isupper() or letter in "bdhlt" or letter.isdecimal() else SMALL_HEIGHT
            self.ink[foot - height:foot, x:x + LETTER_WIDTH] = True
            if letter == "i":
                self.ink[foot - TALL_HEIGHT:foot - TALL_HEIGHT + 5, x + 4:x + 9] = True
                height = TALL_HEIGHT
            boxes.append(Box(x, foot - height, LETTER_WIDTH, height))
            x += LETTER_WIDTH + GAP
        shifted = boxes[1:] + boxes[:1]
        word_box = Box(boxes[0].x - 2, foot - 45, x - boxes[0].x, 50)
        return Word(text, word_box, glyphs=[Glyph(c, box) for c, box in zip(text, shifted)]), boxes

    def test_each_letter_gets_its_own_piece_with_its_dot(self):
        word, boxes = self.print_word("Introitus")
        self.assertEqual(find_letter_boxes(self.ink, word), boxes)

    def test_letters_that_touch_tell_nothing(self):
        word, boxes = self.print_word("nuon")
        self.ink[90:93, boxes[1].x:boxes[2].right] = True
        self.assertIsNone(find_letter_boxes(self.ink, word))
        # nor when a letter of the line above, which reaches into the word's box, makes up the number
        self.ink[52:52 + SMALL_HEIGHT, boxes[0].x:boxes[0].right] = True
        word.box = Box(word.box.x, 50, word.box.w, 55)
        self.assertIsNone(find_letter_boxes(self.ink, word))

    def test_a_broken_letter_does_not_make_up_for_two_that_touch(self):
        word, boxes = self.print_word("unIno")
        self.ink[90:93, boxes[0].x:boxes[1].right] = True  # the u and the n are one piece, so the I gets the next...
        self.ink[:, boxes[4].x + 6:boxes[4].x + 8] = False  # ...and the o is two
        self.assertIsNone(find_letter_boxes(self.ink, word))

    def test_small_letters_of_two_heights_tell_nothing(self):
        word, boxes = self.print_word("nuon")
        self.ink[boxes[1].y:boxes[1].y + 8, boxes[1].x:boxes[1].right] = False
        self.assertIsNone(find_letter_boxes(self.ink, word))

    def test_a_tall_letter_as_low_as_the_small_ones_tells_nothing(self):
        word, _ = self.print_word("nun")
        for glyph, letter in zip(word.glyphs, "nIn"):  # misread
            glyph.text = letter
        self.assertIsNone(find_letter_boxes(self.ink, word))

    def test_specks_are_no_letters(self):
        word, boxes = self.print_word("nIn")
        self.ink[60:62, 55:58] = True  # beside the letters: above one it would count as its accent
        self.assertEqual(find_letter_boxes(self.ink, word), boxes)

    def test_only_lines_that_tell_nothing_and_page_numbers_with_a_wrong_box_are_measured(self):
        short, short_boxes = self.print_word("Introitus")
        number, number_boxes = self.print_word("303", foot=160)
        number.glyphs[1].box = Box(number_boxes[1].x, 160 - 2 * TALL_HEIGHT, LETTER_WIDTH, 2 * TALL_HEIGHT)
        other_number, other_boxes = self.print_word("222", x=400, foot=160)
        for glyph, box in zip(other_number.glyphs, other_boxes):
            glyph.box = Box(box.x, box.y - 2, box.w, box.h + 2)
        long, _ = self.print_word("nosnosnos", x=400)
        for glyph_idx, glyph in enumerate(long.glyphs):  # boxes all alike would be parts of the word's
            glyph.box = Box(glyph.box.x, glyph.box.y, glyph.box.w + glyph_idx % 3, glyph.box.h)
        kept = [glyph.box for word in (long, other_number) for glyph in word.glyphs]
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(str(Path(folder) / "bilevel.png"), np.where(self.ink, 0, 255).astype(np.uint8))
            lines = [Line(f"l{i}", word.box, [word]) for i, word in enumerate((short, number, long, other_number))]
            page = Page(0, 900, 200, 300.0, PageImages("m.png", bilevel="bilevel.png"),
                        regions=[Region("r", RegionType.TEXT, Box(0, 0, 900, 200), lines)])
            self.assertEqual(fit_letter_boxes(Book("b", "", "", pages=[page]), Workspace(Path(folder))), 2)
        self.assertEqual([glyph.box for glyph in short.glyphs], short_boxes)
        self.assertEqual([glyph.box for glyph in number.glyphs], number_boxes)
        self.assertEqual([glyph.box for word in (long, other_number) for glyph in word.glyphs], kept)


if __name__ == "__main__":
    unittest.main()
