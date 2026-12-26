"""Notes in the margin told from the text beside them before the page is read (shared/engines/margin_notes.py)."""

import unittest

import cv2
import numpy as np

from cassiodorus.shared.engines.margin_notes import find_note_gaps
from cassiodorus.shared.engines.ruled_columns import PagePart, split_page_into_parts
from cassiodorus.shared.engines.tesseract_reader import _build_blocks
from cassiodorus.shared.model import Box, RegionType

HEIGHT, WIDTH = 2200, 1500
TEXT_LEFT, TEXT_RIGHT, TEXT_TOP, TEXT_BOTTOM = 300, 1300, 200, 2000
TEXT_LINE_PX, NOTE_LINE_PX = 44, 32  # from one line to the next


def draw_line(ink: np.ndarray, left: int, right: int, y: int, letter_height: int, seed: int = 0) -> None:
    """Words of upright strokes, each a letter 10 px wide, whose last one ends at the line's right end."""
    rng = np.random.default_rng(seed)
    x = left
    while x + 10 <= right:
        for _ in range(int(rng.integers(3, 9))):
            if x + 10 > right:
                break
            tall = letter_height * 3 // 2 if rng.random() < 0.3 else letter_height
            cv2.rectangle(ink, (x, y - tall), (x + 9, y - 1), 1, 2)
            x += 14
        x += 12
    cv2.rectangle(ink, (right - 10, y - letter_height), (right - 1, y - 1), 1, 2)


def draw_text(ink: np.ndarray, left: int = TEXT_LEFT, right: int = TEXT_RIGHT) -> None:
    for line_idx, y in enumerate(range(TEXT_TOP, TEXT_BOTTOM, TEXT_LINE_PX)):
        is_short = line_idx % 8 == 7  # the last line of a paragraph
        is_first = line_idx % 8 == 0
        draw_line(ink, left + 50 * is_first, right - 400 * is_short, y, 20, seed=line_idx)


def draw_notes(ink: np.ndarray, left: int, right: int, letter_height: int = 15, line_count: int = 4) -> None:
    """Three notes, whose lines do not stand level with the text's."""
    for note_idx, top in enumerate((400, 900, 1500)):
        for line_idx in range(line_count):
            draw_line(ink, left, right - 20 * (line_idx % 2), top + line_idx * NOTE_LINE_PX, letter_height,
                      seed=100 + 10 * note_idx + line_idx)


def draw_page(**notes) -> np.ndarray:
    ink = np.zeros((HEIGHT, WIDTH), np.uint8)
    draw_text(ink)
    if notes:
        draw_notes(ink, **notes)
    return ink


def lean(ink: np.ndarray, px_per_row: float) -> np.ndarray:
    turned = np.float32([[1, px_per_row, -px_per_row * HEIGHT / 2], [0, 1, 0]])
    return cv2.warpAffine(ink, turned, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST)


class NoteGapsTest(unittest.TestCase):
    def test_notes_close_beside_the_text_are_told_from_it(self):
        for left, right, are_left in ((110, 280, True), (1320, 1480, False)):
            gap, = find_note_gaps(draw_page(left=left, right=right))
            self.assertEqual(are_left, gap.are_notes_left)
            middle = gap.start + gap.lean * HEIGHT / 2
            self.assertTrue(280 <= middle <= 300 if are_left else 1300 <= middle <= 1320, gap)

    def test_the_gap_leans_with_the_page(self):
        gap, = find_note_gaps(lean(draw_page(left=110, right=280), 0.008))
        self.assertAlmostEqual(0.008, gap.lean, delta=0.003)

    def test_a_letter_that_touches_the_gap_does_not_hide_the_notes(self):
        ink = draw_page(left=110, right=280)
        cv2.rectangle(ink, (280, 980), (305, 1000), 1, 2)
        self.assertEqual(1, len(find_note_gaps(ink)))

    def test_text_without_notes_has_no_gap(self):
        self.assertEqual([], find_note_gaps(draw_page()))

    def test_what_is_no_note(self):
        for name, notes in {"line numbers": {"left": 230, "right": 280}, "a column of letters as large as the text's":
                            {"left": 110, "right": 280, "letter_height": 20},
                            "the dark edge of the scan": {"left": 10, "right": 180}}.items():
            with self.subTest(name):
                self.assertEqual([], find_note_gaps(draw_page(**notes)))

    def test_the_numbers_of_a_list_with_two_lines_before_it(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        draw_text(ink)
        for y in (900, 950):
            draw_line(ink, 110, 280, y, 15, seed=y)
        for y in range(1000, 2000, 200):
            draw_line(ink, 250, 280, y, 15)
        self.assertEqual([], find_note_gaps(ink))

    def test_a_printed_line_in_the_gap_or_in_the_text(self):
        for x in (290, 800):
            ink = draw_page(left=110, right=280)
            ink[150:2050, x - 12:x + 14] = 0
            ink[150:2050, x:x + 3] = 1
            self.assertEqual([], find_note_gaps(ink), x)

    def test_dirt_at_the_edge_of_the_scan_with_a_speck_near_the_text(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        draw_text(ink)
        draw_notes(ink, 5, 150)
        draw_line(ink, 200, 280, 700, 15)
        self.assertEqual([], find_note_gaps(ink))

    def test_a_page_with_few_lines_of_text(self):
        ink = draw_page(left=110, right=280)
        ink[600:, TEXT_LEFT - 5:] = 0
        self.assertEqual([], find_note_gaps(ink))

    def test_the_ends_of_words_that_the_binding_bends(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        draw_text(ink)
        for line_idx, y in enumerate(range(TEXT_TOP, TEXT_BOTTOM, TEXT_LINE_PX)):
            draw_line(ink, 1320, 1430 if line_idx in (5, 15, 25) else 1345, y, 15, seed=line_idx)
        self.assertEqual([], find_note_gaps(ink))

    def test_a_column_of_smaller_type(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        draw_text(ink, left=700)
        for y in range(TEXT_TOP, TEXT_BOTTOM, NOTE_LINE_PX):
            draw_line(ink, 110, 680, y, 15, seed=y)
        self.assertEqual([], find_note_gaps(ink))

    def test_a_table_whose_rows_do_not_begin_at_the_gap(self):
        ink = np.zeros((HEIGHT, WIDTH), np.uint8)
        for line_idx, y in enumerate(range(TEXT_TOP, TEXT_BOTTOM, TEXT_LINE_PX)):
            draw_line(ink, 340 + 40 * (line_idx % 3), TEXT_RIGHT, y, 20, seed=line_idx)
        draw_notes(ink, 110, 320)
        self.assertEqual([], find_note_gaps(ink))


class PagePartsTest(unittest.TestCase):
    def test_the_text_is_read_before_the_notes_of_each_margin(self):
        ink = draw_page(left=110, right=280)
        draw_notes(ink, 1320, 1480)
        text, left_notes, right_notes = split_page_into_parts(ink)
        self.assertEqual([False, True, True], [part.is_margin for part in (text, left_notes, right_notes)])
        self.assertTrue(280 <= text.box.x <= 300 and 1300 <= text.box.right <= 1321, text.box)
        self.assertLessEqual(left_notes.box.right, 301)
        self.assertGreaterEqual(right_notes.box.x, 1299)

    def test_no_part_shows_the_print_of_another(self):
        ink = lean(draw_page(left=110, right=280), 0.01)
        parts = split_page_into_parts(ink)
        self.assertEqual(2, len(parts))
        self.assertEqual(int(ink.sum()), sum(int(part.cut(ink, 0).sum()) for part in parts))

    def test_a_page_without_notes_stays_whole(self):
        part, = split_page_into_parts(draw_page())
        self.assertEqual((0, 0, WIDTH, HEIGHT), (part.box.x, part.box.y, part.box.w, part.box.h))
        self.assertFalse(part.is_margin)

    def test_what_is_read_in_a_margin_is_a_note(self):
        parts = (PagePart(Box(300, 0, 1200, 2200)), PagePart(Box(0, 0, 300, 2200), is_margin=True))
        hocr = ('<html xmlns="http://www.w3.org/1999/xhtml"><body><div class="ocr_carea" title="bbox 0 0 200 40">'
                '<span class="ocr_line" title="bbox 0 0 200 40"><span class="ocrx_word" title="bbox 0 0 200 40; '
                'x_wconf 90">Luogo</span></span></div></body></html>')
        blocks = _build_blocks(parts, ((hocr, None), (hocr, None)), (), "p")
        self.assertEqual([RegionType.TEXT, RegionType.MARGINALIA], [region_type for _, _, region_type, _ in blocks])


if __name__ == "__main__":
    unittest.main()
