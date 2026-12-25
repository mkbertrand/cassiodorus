"""Words whose box holds only the start of their print are joined with the rest (complete_read/split_words.py)."""

import unittest
from pathlib import Path

from cassiodorus.shared.model import (Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word,
                                      find_enclosing_box)
from cassiodorus.stages.complete_read.double_reads import drop_double_reads
from cassiodorus.stages.complete_read.split_words import find_split_words

USUAL_HEIGHT = 40


def _line(line_id: str, y: int, *words: tuple[str, int, int], height: int = 40) -> Line:
    """A line of words, each with its left end and its width."""
    placed_words = [Word(text, Box(x, y, width, height)) for text, x, width in words]
    return Line(line_id, find_enclosing_box([w.box for w in placed_words]), placed_words)


def _usual_lines(count: int = 5) -> list[Line]:
    """Lines of letters 20 pixels wide, five words in each."""
    return [_line(f"u{n}", 400 + 50 * n, *(("donum", 100 + 120 * k, 100) for k in range(5))) for n in range(count)]


class SplitWordsTest(unittest.TestCase):
    def _find(self, *lines: Line, usual_lines: int = 5) -> list[tuple[str, str, int, int]]:
        return [(s.head.text, s.tail.text, s.box.x, s.box.w)
                for s in find_split_words([*lines, *_usual_lines(usual_lines)], USUAL_HEIGHT)]

    def test_the_rest_of_a_word_is_joined_with_its_start(self):
        self.assertEqual(self._find(_line("a", 100, ("donabo", 100, 40), ("nabo", 142, 78))),
                         [("donabo", "nabo", 100, 120)])
        self.assertEqual(self._find(_line("a", 100, ("Donum", 100, 48), ("Donum", 150, 50))),
                         [("Donum", "Donum", 100, 100)])

    def test_words_that_are_printed_twice_stay(self):
        for words in ((("donum", 100, 100), ("donum", 215, 100)),  # both as wide as they should be
                      (("donum", 100, 90), ("m", 195, 20)),  # the first is as wide as it should be
                      (("donum", 100, 60), ("donum", 170, 100)),  # too wide together
                      (("donum", 100, 20), ("m", 125, 15)),  # too narrow together: more of the print is unread
                      (("donum", 100, 60), ("num.x", 165, 40)),  # other letters
                      (("donum", 160, 60), ("num", 100, 55)),  # to the left of it
                      (("ad", 100, 15), ("ad", 118, 22))):  # too short to judge
            self.assertEqual(self._find(_line("a", 100, *words)), [], words)

    def test_thin_letters_take_less_room(self):
        self.assertEqual(self._find(_line("a", 100, ("illi", 100, 38), ("illi", 142, 38))), [])
        self.assertEqual(self._find(_line("a", 100, ("dddd", 100, 38), ("dddd", 142, 38))),
                         [("dddd", "dddd", 100, 80)])

    def test_the_line_says_how_wide_its_letters_are(self):
        small_words = [("donum", 300 + 60 * n, 50) for n in range(3)]
        doubled = ("donum", 100, 50), ("donum", 155, 50)
        self.assertEqual(self._find(_line("a", 100, *doubled, *small_words)), [])
        self.assertEqual(self._find(_line("a", 100, *doubled)), [("donum", "donum", 100, 105)])

    def test_a_page_of_few_words_is_left_alone(self):
        line = _line("a", 100, ("donabo", 100, 40), ("nabo", 142, 78))
        self.assertEqual(self._find(line, usual_lines=3), [])

    def test_the_rest_may_be_a_line_of_its_own_in_the_same_row(self):
        for y, height, is_joined in ((104, 40, True), (108, 10, True), (125, 40, False)):
            found = self._find(_line("a", 100, ("Festo", 100, 50)), _line("b", y, ("Festo", 152, 48), height=height))
            self.assertEqual(bool(found), is_joined, (y, height))

    def test_a_box_that_holds_a_second_row_does_not_part_the_words_of_a_line(self):
        line = _line("a", 100, ("donabo", 100, 40), ("nabo", 142, 78))
        line.words[0] = Word("donabo", Box(100, 60, 40, 80))
        self.assertEqual(self._find(line), [("donabo", "nabo", 100, 120)])

    def test_a_rest_is_joined_with_one_word_only(self):
        found = self._find(_line("a", 100, ("Festo", 100, 50), ("Festo", 125, 40), ("sto", 160, 40)))
        self.assertEqual(len(found), 1)

    def test_the_book_has_the_whole_word_in_the_box_of_both(self):
        head_line = _line("a", 100, ("donabo", 100, 40), ("tibi", 300, 60))
        head_line.words[0].glyphs += [Glyph("d", Box(100, 100, 10, 40)), Glyph("onabo", Box(110, 100, 30, 40))]
        lines = [head_line, _line("b", 95, ("nabo", 142, 78)), *_usual_lines()]
        region = Region("r", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines=lines)
        book, line_heirs, flags = drop_double_reads(
            Book("b", "b", "b", pages=[Page(4, 1000, 1000, 300.0, PageImages("", "", ""), regions=[region])]), Path())
        first_line, next_line, *_ = book.pages[0].regions[0].lines
        self.assertEqual((first_line.text, next_line.id), ("donabo tibi", "u0"))
        self.assertEqual((first_line.words[0].box, first_line.box), (Box(100, 95, 120, 45), Box(100, 95, 260, 45)))
        self.assertEqual([g.box for g in first_line.words[0].glyphs], [Box(100, 95, 30, 45), Box(130, 95, 90, 45)])
        self.assertEqual((line_heirs, [f.reason for f in flags]), ({(4, "b"): "a"}, ["1 words read twice, kept once"]))

    def test_words_are_joined_once_the_lines_read_twice_are_gone(self):
        """The start of "Festo" was read in "a" and in "c"; the line "d" has the rest, as "b" has, and goes for it."""
        lines = [_line("a", 100, ("Festo", 100, 50)), _line("b", 100, ("Festo", 152, 48)),
                 _line("c", 100, ("Festo", 100, 50), ("Junii", 300, 80)),
                 _line("d", 100, ("esto", 152, 48)), *_usual_lines()]
        region = Region("r", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), lines=lines)
        book, line_heirs, flags = drop_double_reads(
            Book("b", "b", "b", pages=[Page(4, 1000, 1000, 300.0, PageImages("", "", ""), regions=[region])]), Path())
        first_line, next_line, *_ = book.pages[0].regions[0].lines
        self.assertEqual((first_line.text, first_line.words[0].box, next_line.id),
                         ("Festo Junii", Box(100, 100, 100, 40), "u0"))
        self.assertEqual(line_heirs, {(4, "a"): "c", (4, "b"): "c", (4, "d"): "c"})
        self.assertEqual([f.reason for f in flags], ["3 words read twice, kept once"])


if __name__ == "__main__":
    unittest.main()
