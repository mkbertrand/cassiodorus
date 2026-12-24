"""Headings of one height and width that are printed in different typefaces."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Glyph, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.font_loop import heading_designs
from cassiodorus.stages.font_loop.heading_designs import split_founts_by_design

HEIGHT, WIDTH, STROKE = 90, 60, 14
# each letter's strokes on a grid of three by three points: enough for letters unlike each other
STROKES = {"I": ["12", "02"], "L": ["00", "02", "22"], "N": ["02", "00", "22", "20"], "O": ["00", "20", "22", "02", "00"],
           "U": ["00", "02", "22", "20"], "Z": ["00", "20", "02", "22"]}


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

    def print_heading(self, text: str, design: str = "plain", is_touching: bool = False) -> Line:
        y, x, glyphs = 20 + 130 * len(self.lines), 40, []
        for letter in text:
            ink = draw_letter(letter, design)
            self.gray[y:y + HEIGHT, x:x + WIDTH] = 240 - (ink * 0.8).astype(np.uint8)
            glyphs.append(Glyph(letter, Box(x, y, WIDTH, HEIGHT)))
            x += WIDTH + 12
        if is_touching:
            self.gray[y + 40:y + 44, 40:x - 12] = 20
        box = Box(36, y - 4, x - 40, HEIGHT + 8)
        self.lines.append(Line(f"l{len(self.lines)}", box, [Word(text, box, glyphs=glyphs)]))
        return self.lines[-1]

    def wear(self, line: Line, patches: int) -> None:
        """Other parts of each letter are worn away every time, none through a whole stroke: letters stay in one piece."""
        for glyph in line.words[0].glyphs:
            box = glyph.box
            letter = self.gray[box.y:box.bottom, box.x:box.right]
            inked = np.argwhere(letter < 128)
            for y, x in inked[self.rng.integers(0, len(inked), patches)]:
                worn = letter.copy()
                worn[y:y + 7, x:x + 7] = 240
                if cv2.connectedComponents((worn < 128).astype(np.uint8))[0] == 2:
                    letter[:] = worn

    def split(self, founts: dict[int, int] | None = None, noise: float = 0.0, pages: list[int] | None = None
              ) -> list[int]:
        """Each heading's fount after the split; before it all are of one. pages: the page of each, if not all of 0."""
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
            split = split_founts_by_design(book, Workspace(Path(folder)),
                                           founts or {id(line): 0 for line in self.lines})
        return [split[id(line)] for line in self.lines]

    def test_two_typefaces_of_one_size_are_two_founts(self):
        """The Missale's "PROPRIUM" is ornamented, and was set with a plain U."""
        for text, design in (("LUNOZ", "plain"), ("ZONUL", "ornamented"), ("NULLO", "plain"), ("UNZOL", "ornamented")):
            self.print_heading(text, design)
        self.assertEqual(self.split(), [0, 1, 0, 1])

    def test_light_or_leaning_letters_are_another_fount(self):
        for other in ("light", "leaning"):
            self.setUp()
            for text, design in (("LUNOZ", "plain"), ("ZONUL", other), ("NULLO", "plain"), ("UNZOL", other)):
                self.print_heading(text, design)
            self.assertEqual(self.split(), [0, 1, 0, 1], other)

    def test_worn_print_of_one_typeface_is_one_fount(self):
        """Where no two headings are quite alike, only one far less like the others is of another typeface."""
        for text in ("LUNOZ", "ZONUL", "NULLO", "UNZOL"):
            self.wear(self.print_heading(text), 25)
        self.assertEqual(self.split(noise=8), [0, 0, 0, 0])

    def test_letters_stored_once_for_a_page_do_not_tell_what_is_usual(self):
        """A page's letters may all be one picture (DjVu, JBIG2): alike there, and not on the next page."""
        for page in range(3):
            first = self.print_heading("LUNOZ")
            self.wear(first, 25)
            again = self.print_heading("LUNOZ")
            box, copy = first.words[0].box, again.words[0].box
            self.gray[copy.y:copy.bottom, copy.x:copy.right] = self.gray[box.y:box.bottom, box.x:box.right]
        self.assertEqual(self.split(pages=[0, 0, 1, 1, 2, 2]), [0] * 6)

    def test_ornament_shows_in_worn_print(self):
        for text, design in (("LUNOZ", "plain"), ("ZONUL", "ornamented"), ("NULLO", "plain"), ("UNZOL", "ornamented"),
                             ("OZNUL", "plain"), ("LOZUN", "ornamented")):
            self.wear(self.print_heading(text, design), 12)
        self.assertEqual(self.split(noise=8), [0, 1] * 3)

    def test_two_headings_unlike_each_other_are_two_founts(self):
        """No other heading tells there what is usual."""
        self.print_heading("LUNOZLUNOZ")
        self.print_heading("ZONULZONUL", "leaning")
        self.assertEqual(self.split(), [0, 1])

    def test_a_typeface_of_few_letters_stays_with_the_one_most_like_it(self):
        for text, design in (("LUNOZ", "plain"), ("NULLO", "plain"), ("ZONUL", "ornamented"), ("UNZOL", "ornamented"),
                             ("LUN", "light")):
            self.print_heading(text, design)
        founts = self.split()
        self.assertEqual(founts[:4], [0, 0, 1, 1])
        self.assertIn(founts[4], (0, 1))

    def test_a_heading_of_one_known_letter_goes_by_that(self):
        for text, design in (("LUNOZ", "plain"), ("NULLO", "plain"), ("ZONUL", "ornamented"), ("UNZOL", "ornamented"),
                             ("OOOO", "ornamented"), ("LLL", "plain"), ("NUL", "plain")):
            self.print_heading(text, design, is_touching=text == "NUL")
        self.assertEqual(self.split()[4:6], [1, 0])

    def test_a_letter_like_both_designs_goes_by_its_outline(self):
        """The Missale's "URBANUS PAPA VIII." is plain, but has letters more like the ornamented ones in shape."""
        plain, ornamented = (heading_designs._scale_letter(draw_letter("O", design) / np.float32(255))
                             for design in ("plain", "ornamented"))
        between = heading_designs._LetterPrint((0.4 * plain.darkness + 0.6 * ornamented.darkness).astype(np.uint8),
                                               plain.outline)
        to_plain, to_ornamented = (heading_designs._measure_likeness({"O": [between]}, {"O": [other]})
                                   for other in (plain, ornamented))
        self.assertGreater(to_plain, to_ornamented)

    def test_other_founts_keep_their_order(self):
        a, b, c = (self.print_heading(text) for text in ("LUNOZ", "NULLO", "ZONUL"))
        self.assertEqual(self.split({id(a): 2, id(b): 0, id(c): 1}), [2, 0, 1])


if __name__ == "__main__":
    unittest.main()
