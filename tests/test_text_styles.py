import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.stages.font_loop import bold_words, text_styles
from cassiodorus.stages.font_loop.heading_designs import HeadingTypes
from cassiodorus.stages.font_loop.loop_control import LabelPolicy
from cassiodorus.stages.font_loop.text_styles import measure_word_slant, measure_word_stroke


def _strokes(angle: float, stroke_px: int = 4) -> np.ndarray:
    """Five vertical strokes, sheared to lean right by `angle` degrees."""
    ink = np.zeros((40, 120), np.float32)
    for x in range(20, 100, 18):
        ink[5:35, x:x + stroke_px] = 1.0
    t = np.tan(np.radians(angle))
    m = np.float32([[1, -t, t * 40], [0, 1, 0]])  # the top moves right: a forward lean
    return cv2.warpAffine(ink, m, (120 + 40, 40))


def _get_equal_xheights(book: Book) -> dict[int, float]:
    return {id(line): 30.0 for page in book.pages for region in page.regions for line in region.lines}


class WordSlant(unittest.TestCase):
    def test_upright_strokes_measure_zero(self):
        self.assertEqual(measure_word_slant(_strokes(0)), 0.0)

    def test_italic_lean_is_measured(self):
        self.assertAlmostEqual(measure_word_slant(_strokes(15)), 15.0, delta=1.0)

    def test_empty_image(self):
        self.assertEqual(measure_word_slant(np.zeros((0, 5), np.float32)), 0.0)


class WordStroke(unittest.TestCase):
    def test_stroke_width(self):
        ink = np.zeros((40, 120), np.uint8)
        for x in range(20, 100, 20):
            ink[5:35, x:x + 6] = 1  # strokes 6 px wide
        self.assertAlmostEqual(measure_word_stroke(ink), 6.0, delta=1.0)

    def test_bold_is_heavier(self):
        regular, bold = np.zeros((40, 120), np.uint8), np.zeros((40, 120), np.uint8)
        for x in range(20, 100, 20):
            regular[5:35, x:x + 4] = 1
            bold[5:35, x:x + 8] = 1
        self.assertGreater(measure_word_stroke(bold), 1.5 * measure_word_stroke(regular))

    def test_no_ink(self):
        self.assertEqual(measure_word_stroke(np.zeros((10, 10), np.uint8)), 0.0)

    def test_a_smudge_is_not_bold(self):
        self.assertEqual(measure_word_stroke(np.ones((4, 30), np.uint8)), 0.0)


class SlantStylesTest(unittest.TestCase):
    def test_italic_words_get_their_style_with_one_worker_or_two(self):
        found = []
        for workers in (1, 2):
            with tempfile.TemporaryDirectory() as d, patch.object(text_styles, "MIN_WORDS_FOR_PROCESSES", 1):
                book = Book("b", "", "")
                for n in range(2):
                    words = [Word("nunc", Box(160 * i, 0, 160, 40)) for i in range(4)]
                    ink = np.hstack([_strokes(15 if i == n else 0) for i in range(4)])
                    cv2.imwrite(str(Path(d) / f"{n}.png"), np.where(ink >= 0.5, 0, 255).astype(np.uint8))
                    line = Line("l", Box(0, 0, 640, 40), words)
                    region = Region(f"r{n}", RegionType.TEXT, Box(0, 0, 640, 40), lines=[line])
                    book.pages.append(Page(n, 640, 40, 300.0, PageImages(f"{n}.png", bilevel=f"{n}.png"),
                                           regions=[region]))
                labels = text_styles.SlantStyles(workers).assign(book, [], LabelPolicy(0.02, 2), Workspace(Path(d)))
            self.assertEqual([s.id for s in labels.styles], ["s0", "s1"])
            found.append([w.style_id for p in book.pages for w in p.regions[0].lines[0].words])
        self.assertEqual(found, [["s1", "s0", "s0", "s0", "s0", "s1", "s0", "s0"]] * 2)

    def assign_styles(self, texts: str, slanting: str, heavy: str = "") -> list[str | None]:
        """The styles of the words of some lines (parted by "/"), of which these have slanting or heavy strokes."""
        with tempfile.TemporaryDirectory() as folder:
            lines, rows = [], []
            for line_idx, line_text in enumerate(texts.split("/")):
                y, line_words = 40 * line_idx, line_text.split()
                rows.append(np.hstack([_strokes(15 if word in slanting.split() else 0,
                                                9 if word in heavy.split() else 4) for word in line_words]))
                lines.append(Line(f"l{line_idx}", Box(0, y, 160 * len(line_words), 40),
                                  [Word(word, Box(160 * i, y, 160, 40)) for i, word in enumerate(line_words)]))
            width = max(row.shape[1] for row in rows)
            ink = np.vstack([np.pad(row, ((0, 0), (0, width - row.shape[1]))) for row in rows])
            cv2.imwrite(str(Path(folder) / "b.png"), np.where(ink >= 0.5, 0, 255).astype(np.uint8))
            page = Page(0, width, len(ink), 300.0, PageImages("b.png", bilevel="b.png"),
                        regions=[Region("r", RegionType.TEXT, Box(0, 0, width, len(ink)), lines=lines)])
            text_styles.SlantStyles().assign(Book("b", "", "", pages=[page]), [], LabelPolicy(0.02, 1),
                                             Workspace(Path(folder)))
        return [word.style_id for line in lines for word in line.words]

    def test_round_letters_make_no_italic_in_a_book_without(self):
        """The Missale's "ego" and "ergo" are upright."""
        self.assertEqual(self.assign_styles("ego nunc/ergo dum/nunc grege/minimum nunc", "ego ergo grege minimum"),
                         ["s0"] * 6 + ["s1", "s0"])

    def test_round_letters_are_italic_in_a_book_with_italic(self):
        self.assertEqual(self.assign_styles("ego nunc/minimum dum/nunc tantum", "ego minimum tantum"),
                         ["s1", "s0", "s1", "s0", "s0", "s1"])

    def test_round_letters_beside_a_slanting_word_are_italic(self):
        self.assertEqual(self.assign_styles("versa voce minimum versa/nunc ego/ergo dum/grege dum/gressa nunc/age dum",
                                            "versa voce minimum ego ergo grege gressa age"),
                         ["s1"] * 4 + ["s0"] * 10)

    def test_a_few_bold_lines_are_a_style_but_blots_are_none(self):
        plain = "/nunc dum tantum" * 6
        with (patch.object(bold_words, "MIN_BOLD_WORDS_SHARE", 0.9),
              patch.object(bold_words, "MIN_WORDS_OF_BOLD_LINES", 2),
              patch.object(text_styles, "_measure_line_xheights", _get_equal_xheights)):
            self.assertEqual(self.assign_styles("Statio Petrum" + plain, "", "Statio Petrum"),
                             ["s2"] * 2 + ["s0"] * 18)
            self.assertNotIn("s2", self.assign_styles("Statio nunc/dum Petrum" + plain, "", "Statio Petrum"))

    def test_a_fount_of_capitals_borrows_no_letters_of_the_text(self):
        lines = [Line(f"l{n}", Box(0, 50 * n, 640, 40), [Word("DEUS", Box(0, 50 * n, 160, 40))]) for n in range(3)]
        book = Book("b", "", "", pages=[Page(0, 640, 150, 300.0, PageImages("m.png"), regions=[
            Region("r", RegionType.TEXT, Box(0, 0, 640, 150), lines=lines)])])
        types = HeadingTypes({id(lines[1]): 0, id(lines[2]): 1}, {})
        with patch.object(text_styles, "sort_headings", return_value=types), tempfile.TemporaryDirectory() as folder:
            labels = text_styles.SlantStyles().assign(book, [], LabelPolicy(0.02, 2), Workspace(Path(folder)))
        self.assertEqual({s.id: s.kin for s in labels.styles}, {"s0": [], "c0": [], "c1": []})
        self.assertEqual([s.id for s in labels.styles if s.is_heading_fount], ["c0", "c1"])
        self.assertEqual([line.words[0].style_id for line in lines], ["s0", "c0", "c1"])

    def test_a_heading_in_the_type_of_the_text_is_not_bold(self):
        plain = "/nunc dum tantum" * 6

        def sort_first_line(book: Book, *_) -> HeadingTypes:
            return HeadingTypes({}, {id(book.pages[0].regions[0].lines[0]): 0})

        for sort_headings, style in ((sort_first_line, "s0"), (lambda *_: HeadingTypes({}, {}), "s2")):
            with (patch.object(bold_words, "MIN_BOLD_WORDS_SHARE", 0.9),
                  patch.object(bold_words, "MIN_WORDS_OF_BOLD_LINES", 2),
                  patch.object(text_styles, "_measure_line_xheights", _get_equal_xheights),
                  patch.object(text_styles, "sort_headings", sort_headings)):
                self.assertEqual(self.assign_styles("Statio Petrum/magna cum" + plain, "", "Statio Petrum magna cum"),
                                 [style] * 2 + ["s2"] * 2 + ["s0"] * 18)


if __name__ == "__main__":
    unittest.main()
