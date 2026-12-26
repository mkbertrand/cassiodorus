"""Letters that the reader left out at the end of a title's word (stages/special_blocks/title_letters.py)."""

from __future__ import annotations

import unittest

import numpy as np

from cassiodorus.shared.model import Box, Glyph, Line, Page, PageImages, Region, RegionType, Word, find_enclosing_box
from cassiodorus.stages.special_blocks.title_letters import take_in_missed_letters

LINE_HEIGHT = 40.0
LETTER_WIDTH, LETTER_STEP, TITLE_Y, TITLE_HEIGHT = 50, 60, 200, 90


def _title_word(text: str, x: int) -> Word:
    glyphs = [Glyph(letter, Box(x + LETTER_STEP * i, TITLE_Y, LETTER_WIDTH, TITLE_HEIGHT))
              for i, letter in enumerate(text)]
    return Word(text, find_enclosing_box([glyph.box for glyph in glyphs]), glyphs=glyphs)


class MissedTitleLettersTest(unittest.TestCase):
    def setUp(self):
        self.ink = np.zeros((600, 1200), bool)

    def draw(self, box: Box) -> None:
        self.ink[box.y:box.bottom, box.x:box.right] = True

    def take_in(self, *words: Word) -> list[Word]:
        """The words of a title after the letters drawn were taken in; each word's own are drawn too."""
        for word in words:
            for glyph in word.glyphs:
                self.draw(glyph.box)
        line = Line("l", find_enclosing_box([word.box for word in words]), list(words))
        page = Page(0, 1200, 600, 300.0, PageImages(""), regions=[Region("r", RegionType.TEXT, line.box, [line])])
        page = take_in_missed_letters(page, self.ink, LINE_HEIGHT)
        new_line = page.regions[0].lines[0]
        self.assertEqual(new_line.box, find_enclosing_box([word.box for word in new_line.words]))
        return new_line.words

    def test_the_last_letter_is_taken_in(self):
        """Tesseract read "EPISCOPU" in a box that ends before the "S"."""
        self.draw(Box(300 + 8 * LETTER_STEP, TITLE_Y + 2, LETTER_WIDTH, TITLE_HEIGHT - 3))
        word = self.take_in(_title_word("EPISCOPU", 300))[0]
        self.assertEqual((word.box.x, word.box.right), (300, 300 + 8 * LETTER_STEP + LETTER_WIDTH))
        self.assertEqual(word.glyphs[-1].box, Box(300 + 7 * LETTER_STEP, TITLE_Y, LETTER_STEP + LETTER_WIDTH,
                                                  TITLE_HEIGHT))
        self.assertEqual(word.glyphs[0].box, Box(300, TITLE_Y, LETTER_WIDTH, TITLE_HEIGHT))

    def test_the_first_letter_is_taken_in(self):
        self.draw(Box(300 - LETTER_STEP, TITLE_Y, LETTER_WIDTH, TITLE_HEIGHT))
        word = self.take_in(_title_word("PISCOPUS", 300))[0]
        self.assertEqual((word.box.x, word.glyphs[0].box.x), (300 - LETTER_STEP,) * 2)
        self.assertEqual(word.glyphs[0].box.right, 300 + LETTER_WIDTH)

    def test_what_is_no_letter_of_the_word_stays_out(self):
        end = 300 + 4 * LETTER_STEP - (LETTER_STEP - LETTER_WIDTH)
        for name, box in (("far", Box(end + 40, TITLE_Y, LETTER_WIDTH, TITLE_HEIGHT)),
                          ("far before", Box(300 - 40 - LETTER_WIDTH, TITLE_Y, LETTER_WIDTH, TITLE_HEIGHT)),
                          ("higher", Box(end + 10, TITLE_Y - 30, LETTER_WIDTH, TITLE_HEIGHT + 30)),
                          ("lower", Box(end + 10, TITLE_Y + 40, LETTER_WIDTH, TITLE_HEIGHT - 40)),
                          ("broad", Box(end + 10, TITLE_Y, 200, TITLE_HEIGHT)),
                          ("a rule", Box(end + 10, TITLE_Y, 4, TITLE_HEIGHT))):
            with self.subTest(name):
                self.setUp()
                self.draw(box)
                word_box = self.take_in(_title_word("PIUS", 300))[0].box
                self.assertEqual((word_box.x, word_box.right), (300, end))

    def test_a_letter_of_another_word_stays_there(self):
        words = _title_word("PIUS", 100), _title_word("V", 100 + 4 * LETTER_STEP)
        self.assertEqual([word.box for word in self.take_in(*words)], [word.box for word in words])

    def test_only_words_in_large_capitals_take_letters_in(self):
        for text, scale in (("dayin", 1.0), ("PI", 1.0), ("PIUS", 0.5)):
            with self.subTest(text):
                self.setUp()
                word = _title_word(text, 300)
                if scale < 1:
                    word.box = Box(word.box.x, word.box.y, word.box.w, int(TITLE_HEIGHT * scale))
                    word.glyphs = [Glyph(g.text, Box(g.box.x, g.box.y, g.box.w, word.box.h)) for g in word.glyphs]
                self.draw(Box(word.box.right + 10, TITLE_Y, LETTER_WIDTH, word.box.h))
                self.assertEqual(self.take_in(word)[0].box, word.box)


if __name__ == "__main__":
    unittest.main()
