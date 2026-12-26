"""Headings in capitals, sorted by the typefaces they are printed in."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.font_loop import heading_designs
from cassiodorus.stages.font_loop.heading_designs import sort_headings
from cassiodorus.stages.font_loop.type_sizes import TypeSize, measure_headings

HEIGHT, WIDTH, STROKE = 90, 60, 14
# each letter's strokes on a grid of three by three points: enough for letters unlike each other
STROKES = {"I": ["12", "02"], "L": ["00", "02", "22"], "N": ["02", "00", "22", "20"],
           "O": ["00", "20", "22", "02", "00"], "U": ["00", "02", "22", "20"], "Z": ["00", "20", "02", "22"]}


def draw_letter(letter: str, design: str) -> np.ndarray:
    """The letter's darkness: plain, "light" with thin strokes, "leaning", or "ornamented" with a white line inside each
    stroke."""
    ink = np.zeros((HEIGHT, WIDTH), np.uint8)
    stroke = 5 if design == "light" else STROKE
    points = [(int(a) * (WIDTH - stroke) // 2 + stroke // 2, int(b) * (HEIGHT - stroke) // 2 + stroke // 2)
              for a, b in STROKES[letter]]
    if letter == "I":
        points = [(WIDTH // 2, stroke // 2), (WIDTH // 2, HEIGHT - stroke // 2 - 1)]
    for start, end in zip(points, points[1:]):
        cv2.line(ink, start, end, 255, stroke)
    if design == "leaning":
        half = np.float32([[0.6, 0.35, 0], [0, 1, 0]])  # as much ink, and as long an outline
        half[0, 2] = 0.5 * (WIDTH - 0.6 * WIDTH - 0.35 * HEIGHT)
        return cv2.warpAffine(ink, half, (WIDTH, HEIGHT))
    if design == "ornamented":
        for start, end in zip(points, points[1:]):
            cv2.line(ink, start, end, 0, 4)
    return ink


class HeadingDesignsTest(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((2400, 1200), 240, np.uint8)
        self.lines: list[Line] = []
        self.rng = np.random.default_rng(4)

    def print_heading(self, text: str, design: str = "plain", is_touching: bool = False,
                      reader_shift: int = 0) -> Line:
        """A line of its own; reader_shift: pixels by which the reader's boxes stand left of the letters."""
        y, x, glyphs = 20 + 130 * len(self.lines), 40, []
        for letter in text:
            ink = draw_letter(letter, design)
            self.gray[y:y + HEIGHT, x:x + WIDTH] = 240 - (ink * 0.8).astype(np.uint8)
            glyphs.append(Glyph(letter, Box(x - reader_shift, y, WIDTH, HEIGHT)))
            x += WIDTH + 12
        if is_touching:
            self.gray[y + 40:y + 44, 40:x - 12] = 20
        box = Box(36, y - 4, x - 40, HEIGHT + 8)
        self.lines.append(Line(f"l{len(self.lines)}", box, [Word(text, box, glyphs=glyphs)]))
        return self.lines[-1]

    def wear(self, line: Line, patches: int) -> None:
        """Other parts of each letter are worn away every time, none through a whole stroke: each stays in one piece."""
        for glyph in line.words[0].glyphs:
            box = glyph.box
            letter = self.gray[box.y:box.bottom, box.x:box.right]
            inked = np.argwhere(letter < 128)
            for y, x in inked[self.rng.integers(0, len(inked), patches)]:
                worn = letter.copy()
                worn[y:y + 7, x:x + 7] = 240
                if cv2.connectedComponents((worn < 128).astype(np.uint8))[0] == 2:
                    letter[:] = worn

    def sort(self, noise: float = 0.0, pages: list[int] | None = None, text_line_count: int = 0) -> list[int | str]:
        """Each heading's fount, "text" if it is in the text's, or "none". pages: the page of each, if not all of 0;
        text_line_count: how many of the lines, the last ones, are of the text."""
        gray = np.clip(self.gray + self.rng.normal(0, noise, self.gray.shape), 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(str(Path(folder) / "gray.png"), gray)
            cv2.imwrite(str(Path(folder) / "bilevel.png"), np.where(self.gray < 128, 0, 255).astype(np.uint8))
            pages = pages or [0] * len(self.lines)
            book = Book("b", "", "", pages=[
                Page(index, 1200, 2400, 300.0, PageImages("m.png", gray="gray.png", bilevel="bilevel.png"),
                     regions=[Region("r", RegionType.TEXT, Box(0, 0, 1200, 2400),
                                     [line for line, of_page in zip(self.lines, pages) if of_page == index])])
                for index in sorted(set(pages))])
            heading_count = len(self.lines) - text_line_count
            size_by_line = {id(line): 0 for line in self.lines[heading_count:]}
            types = sort_headings(book, Workspace(Path(folder)), measure_headings(book, size_by_line),
                                  [TypeSize(60.0, 58.0, 62.0, 500)], size_by_line)
        return [types.fount_by_line.get(id(line), "text" if id(line) in types.size_by_line else "none")
                for line in self.lines[:heading_count]]

    def test_two_typefaces_of_one_size_are_two_founts(self):
        """The Missale's "PROPRIUM" is ornamented, and was set with a plain U."""
        for text, design in (("LUNOZ", "plain"), ("ZONUL", "ornamented"), ("NULLO", "plain"), ("UNZOL", "ornamented")):
            self.print_heading(text, design)
        self.assertEqual(self.sort(), [0, 1, 0, 1])

    def test_light_or_leaning_letters_are_another_fount(self):
        for other in ("light", "leaning"):
            self.setUp()
            for text, design in (("LUNOZ", "plain"), ("ZONUL", other), ("NULLO", "plain"), ("UNZOL", other)):
                self.print_heading(text, design)
            self.assertEqual(self.sort(), [0, 1, 0, 1], other)

    def test_worn_print_of_one_typeface_is_one_fount(self):
        """Where no two headings are quite alike, only one far less like the others is of another typeface."""
        for text in ("LUNOZ", "ZONUL", "NULLO", "UNZOL"):
            self.wear(self.print_heading(text), 25)
        self.assertEqual(self.sort(noise=8), [0, 0, 0, 0])

    def test_letters_stored_once_for_a_page_do_not_tell_what_is_usual(self):
        """A page's letters may all be one picture (DjVu, JBIG2): alike there, and not on the next page."""
        for page in range(3):
            first = self.print_heading("LUNOZ")
            self.wear(first, 25)
            again = self.print_heading("LUNOZ")
            box, copy = first.words[0].box, again.words[0].box
            self.gray[copy.y:copy.bottom, copy.x:copy.right] = self.gray[box.y:box.bottom, box.x:box.right]
        self.assertEqual(self.sort(pages=[0, 0, 1, 1, 2, 2]), [0] * 6)

    def test_ornament_shows_in_worn_print(self):
        for text, design in (("LUNOZ", "plain"), ("ZONUL", "ornamented"), ("NULLO", "plain"), ("UNZOL", "ornamented"),
                             ("OZNUL", "plain"), ("LOZUN", "ornamented")):
            self.wear(self.print_heading(text, design), 12)
        self.assertEqual(self.sort(noise=8), [0, 1] * 3)

    def test_two_headings_unlike_each_other_are_two_founts(self):
        """No other heading tells there what is usual."""
        self.print_heading("LUNOZLUNOZ")
        self.print_heading("ZONULZONUL", "leaning")
        self.assertEqual(self.sort(), [0, 1])

    def test_a_line_in_a_typeface_of_its_own_is_a_fount(self):
        """Nearly every line of a title page is."""
        for text, design in (("LUNOZLUN", "plain"), ("ZONULZO", "ornamented"), ("UNZOLUNZOLUN", "light"),
                             ("LUN", "leaning"), ("NULLO", "plain"), ("ZONUL", "plain")):
            self.print_heading(text, design)
        founts = self.sort(pages=[0, 0, 0, 0, 1, 1])
        self.assertEqual(founts, [0, 2, 1, "none", 0, 0])  # three letters are too few for a font

    def test_headings_that_share_no_letters_are_joined_by_others(self):
        for text in ("LUNLUNLUNLUN", "OZIOZIOZIOZI", "NOON", "NZZN"):
            self.print_heading(text)
        self.assertEqual(self.sort(), [0, 0, 0, 0])

    def test_a_worn_heading_of_few_letters_stays_with_the_one_most_like_it(self):
        for text in ("LUNOZ", "NULLO", "ZONUL", "UNZOL"):
            self.print_heading(text)
        self.wear(self.print_heading("LUNOZ"), 12)
        with patch.object(heading_designs, "MAX_WORN_CORRELATION_LOSS", 0.0):
            self.assertEqual(self.sort(), [0, 0, 0, 0, 1])
        self.assertEqual(self.sort(), [0, 0, 0, 0, 0])

    def test_a_heading_like_the_capitals_of_the_text_is_set_in_its_font(self):
        self.print_heading("LUNOZ")
        self.print_heading("ZONUL", "ornamented")
        for _ in range(2):
            line = self.print_heading("LUNOZ")
            line.words.append(Word("nunc", Box(900, line.box.y, 100, 60)))
        with patch.object(heading_designs, "MIN_DISPLAY_CAPITAL_HEIGHT_PX", 100):
            self.assertEqual(self.sort(text_line_count=2), ["text", 0])
        self.assertEqual(self.lines[0].x_height, 60.0)

    def test_letters_are_cut_where_their_ink_is(self):
        """The reader's boxes for "DIE" were those of ")I", "IE" and half an "E"."""
        for text, shift in (("LUNOZ", 0), ("ZONUL", 35), ("NULLO", 0), ("UNZOL", 35)):
            self.print_heading(text, reader_shift=shift)
        self.print_heading("LUNOZ", "ornamented")
        self.assertEqual(self.sort(), [0, 0, 0, 0, 1])

    def test_letters_that_touch_are_cut_apart(self):
        for text in ("LUNOZ", "ZONUL", "NULLO"):
            self.print_heading(text)
        self.print_heading("NUL", is_touching=True)
        self.print_heading("ZOLUN", "ornamented")
        self.assertEqual(self.sort(), [0, 0, 0, 0, 1])

    def test_a_heading_under_a_rule_is_as_large_as_its_letters(self):
        """The boxes of "IN NATIVITATE" of a missal reached up to a rule, a third of its height above it, and the last
        one ended beyond the letters: the heading was set too high, and then too wide."""
        usual, ruled = self.print_heading("LUNOZLUN"), self.print_heading("LUNOZLUN")
        box, usual_box = ruled.words[0].box, usual.words[0].box
        inked_columns = np.flatnonzero((self.gray[box.y:box.bottom] < 128).any(0))
        self.gray[box.y - 26:box.y - 22, box.x:box.right] = 30
        for boxed in (ruled, ruled.words[0], *ruled.words[0].glyphs):
            boxed.box = Box(boxed.box.x, box.y - 28, boxed.box.w, boxed.box.bottom - box.y + 28)
        for boxed in (ruled, ruled.words[0]):
            boxed.box = replace(boxed.box, w=boxed.box.w + 70)
        self.assertEqual(self.sort(), [0, 0])
        self.assertAlmostEqual(ruled.x_height, usual.x_height, delta=0.02 * usual.x_height)
        self.assertEqual(ruled.words[0].box,
                         Box(inked_columns[0], box.y + 4, np.ptp(inked_columns) + 1, HEIGHT))
        self.assertEqual(ruled.box, ruled.words[0].box)
        self.assertEqual(usual.words[0].box, usual_box)

    def test_a_heading_of_one_known_letter_goes_by_that(self):
        for text, design in (("LUNOZ", "plain"), ("NULLO", "plain"), ("ZONUL", "ornamented"), ("UNZOL", "ornamented"),
                             ("OOOO", "ornamented"), ("LLL", "plain")):
            self.print_heading(text, design)
        founts = self.sort()
        self.assertEqual(founts, [founts[0], founts[0], founts[2], founts[2], founts[2], founts[0]])
        self.assertNotEqual(founts[0], founts[2])


if __name__ == "__main__":
    unittest.main()
