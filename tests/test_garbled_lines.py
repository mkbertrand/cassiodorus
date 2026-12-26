"""Lines whose text is not what is printed there become pictures (font_loop/garbled_lines.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Book, Box, Font, Line, Page, PageImages, Region, RegionType, TextStyle,
                                      find_enclosing_box)
from cassiodorus.shared.model.ink_claims import find_page_pieces
from cassiodorus.stages.font_loop import garbled_lines, word_check
from cassiodorus.stages.font_loop.garbled_lines import replace_garbled_lines
from cassiodorus.stages.font_loop.glyph_clusters import build_font_loop_parts
from test_word_check import EM, XHEIGHT, _font_file, _word

LINE_HEIGHT = 48.0  # pixels, about


class GarbledLineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.font = ImageFont.truetype(_font_file(folder.name), EM)
        patch = mock.patch.object(word_check, "XHEIGHT_EM", XHEIGHT)
        patch.start()
        self.addCleanup(patch.stop)

    def make_book(self, *rows: list[tuple[str, str, float]]) -> Book:
        """A page with a block of lines; each word as printed, as read, and the reader's confidence. A word printed as
        "*" is an ornament."""
        image = Image.new("L", (1000, 100 * len(rows) + 60), 255)
        draw, lines = ImageDraw.Draw(image), []
        for row_idx, row in enumerate(rows):
            x, baseline, words = 60.0, 100 * row_idx + 90, []
            for printed, read, confidence in row:
                if printed == "*":
                    draw.rectangle((x, baseline - 54, x + 180, baseline + 14), fill=0)
                    for bead_x in (x + 15, x + 75, x + 135):
                        draw.ellipse((bead_x, baseline - 30, bead_x + 22, baseline - 8), fill=255)
                else:
                    draw.text((x, baseline), printed, font=self.font, fill=0, anchor="ls")
                words.append(_word(read, x, baseline, self.font, confidence))
                x += max(self.font.getlength(printed), self.font.getlength(read), 180 if printed == "*" else 0) + 25
            lines.append(Line(f"l{row_idx}", find_enclosing_box([w.box for w in words]), words))
        gray = np.asarray(image)
        for name, pixels in (("gray.png", gray), ("bilevel.png", np.where(gray < 128, 0, 255).astype(np.uint8))):
            cv2.imwrite(str(self.root / name), pixels)
        page = Page(0, image.width, image.height, 300, PageImages("gray.png", "gray.png", "bilevel.png"), regions=[
            Region("r", RegionType.TEXT, find_enclosing_box([line.box for line in lines]), lines)])
        return Book("b", "x.pdf", "0", pages=[page], styles=[TextStyle("s0", font_id="f")])

    def replace_lines(self, book: Book) -> list[str]:
        """What is left of the text; checks the count of the lines that went."""
        line_count = sum(len(r.lines) for r in book.pages[0].regions)
        count = replace_garbled_lines(book, [Font("f", "x", "s0", path="font.ttf")], Workspace(self.root))
        texts = [" ".join(w.text for w in line.words) for r in book.pages[0].regions for line in r.lines]
        self.assertEqual(count, line_count - len(texts))
        return texts

    def test_an_ornament_read_as_letters_becomes_a_picture(self):
        book = self.make_book([("roi", "roi", 0.99), ("nous", "nous", 0.99)], [("*", "gernu", 0.3)],
                              [("reine", "reine", 0.99)])
        self.assertEqual(self.replace_lines(book), ["roi nous", "reine"])
        text, layer = book.pages[0].regions
        self.assertEqual((text.id, layer.type), ("r", RegionType.FIGURE))
        alpha = cv2.imread(str(self.root / layer.fallback_image), cv2.IMREAD_UNCHANGED)[..., 3]
        ink = cv2.imread(str(self.root / "bilevel.png"), cv2.IMREAD_GRAYSCALE) < 128
        shown = np.zeros(ink.shape, bool)
        shown[layer.box.y:layer.box.bottom, layer.box.x:layer.box.right] = alpha > 0
        self.assertTrue(shown[110:206][ink[110:206]].all())
        self.assertFalse(shown[:110].any() or shown[206:].any())
        self.assertFalse(find_page_pieces(book.pages[0], self.root, LINE_HEIGHT).free(LINE_HEIGHT).any())

    def test_a_right_reading_stays_however_unsure(self):
        book = self.make_book([("reine", "reine", 0.0), ("nous", "naus", 0.1)])
        self.assertEqual(self.replace_lines(book), ["reine naus"])
        self.assertEqual(len(book.pages[0].regions), 1)

    def test_a_line_with_a_well_read_word_stays(self):
        for confidence, texts in ((0.6, ["gernu gernu"]), (0.4, [])):
            book = self.make_book([("*", "gernu", 0.3), ("*", "gernu", confidence)])
            self.assertEqual(self.replace_lines(book), texts)

    def test_the_words_unlike_the_print_have_most_of_the_lines_width(self):
        book = self.make_book([("*", "gernu", 0.3), ("reines", "reines", 0.3), ("nous", "nous", 0.3)])
        self.assertEqual(self.replace_lines(book), ["gernu reines nous"])
        book = self.make_book([("*", "gernu", 0.3), ("roi", "roi", 0.3)])
        self.assertEqual(self.replace_lines(book), [])

    def test_a_line_after_an_initial_and_a_table_stay(self):
        for field, value in (("initial", "Q"), ("table", object())):
            book = self.make_book([("*", "gernu", 0.3)])
            region = book.pages[0].regions[0]
            setattr(region.lines[0] if field == "initial" else region, field, value)
            self.assertEqual(self.replace_lines(book), ["gernu"], field)

    def test_ink_of_other_words_is_no_part_of_the_picture(self):
        """The line's box runs over the letters of the next, and marks stand around it."""
        book = self.make_book([("*", "gernu", 0.3)], [("reine", "reine", 0.99)])
        garbled = book.pages[0].regions[0].lines[0]
        garbled.box = garbled.box.union(Box(60, 100, 400, 100))
        for name in ("gray.png", "bilevel.png"):
            image = cv2.imread(str(self.root / name), cv2.IMREAD_GRAYSCALE)
            image[50:90, 600:640] = image[50:90, 15:50] = image[220:250, 100:140] = image[2:22, 100:140] = 0
            cv2.imwrite(str(self.root / name), image)
        self.assertEqual(self.replace_lines(book), ["reine"])
        layer_box = book.pages[0].regions[1].box
        self.assertTrue(55 < layer_box.x and layer_box.right < 600 and 25 < layer_box.y and layer_box.bottom < 110)

    def test_dust_read_as_letters_leaves_no_picture(self):
        book = self.make_book([("roi", "roi", 0.99)], [("*", "gernu", 0.3)])
        for name in ("gray.png", "bilevel.png"):
            image = cv2.imread(str(self.root / name), cv2.IMREAD_GRAYSCALE)
            image[110:] = 255
            for x in range(70, 240, 30):
                image[160:165, x:x + 5] = 0
            cv2.imwrite(str(self.root / name), image)
        with mock.patch.object(garbled_lines, "measure_word_distances", lambda *_: [0.9]):
            self.assertEqual(self.replace_lines(book), ["roi"])
        self.assertEqual([r.id for r in book.pages[0].regions], ["r"])

    def test_a_stain_read_as_letters_leaves_no_picture(self):
        book = self.make_book([("roi", "roi", 0.99)], [("*", "gernu", 0.3)])
        gray = cv2.imread(str(self.root / "gray.png"), cv2.IMREAD_GRAYSCALE)
        gray[110:][gray[110:] < 128] = 150
        cv2.imwrite(str(self.root / "gray.png"), gray)
        self.assertEqual(self.replace_lines(book), ["roi"])
        self.assertEqual([r.id for r in book.pages[0].regions], ["r"])

    def test_a_word_that_cannot_be_measured_says_nothing(self):
        with mock.patch.object(garbled_lines, "measure_word_distances", lambda *_: [None]):
            self.assertEqual(self.replace_lines(self.make_book([("*", "gernu", 0.3)])), ["gernu"])
        with mock.patch.object(garbled_lines, "measure_word_distances", lambda *_: [float("inf")]):
            self.assertEqual(self.replace_lines(self.make_book([("*", "gernu", 0.3)])), [])

    def test_the_loop_has_it_with_the_word_check(self):
        self.assertIsNotNone(build_font_loop_parts(has_fonts=True).garbled)
        self.assertIsNone(build_font_loop_parts(has_fonts=True, has_word_check=False).garbled)
        self.assertIsNone(build_font_loop_parts().garbled)


if __name__ == "__main__":
    unittest.main()
