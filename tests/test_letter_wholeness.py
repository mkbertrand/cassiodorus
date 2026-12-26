"""Whole letters (font_loop/letter_wholeness.py): pieces and holes, and what mends them."""

import unittest
from unittest import mock

import cv2
import numpy as np

from cassiodorus.stages.font_loop import letter_wholeness
from cassiodorus.stages.font_loop.average_shapes import (
    ALTERNATE_SUFFIX, compute_baseline_row, _compute_canvas_size, _Shape
)
from cassiodorus.stages.font_loop.letter_outlines import _extract_glyph_bitmap
from cassiodorus.stages.font_loop.letter_wholeness import (
    count_expected_holes, count_expected_pieces, mend_letters, merge_incomplete_shapes
)

WIDTH, HEIGHT = _compute_canvas_size()
BASELINE_ROW, MIDDLE = int(compute_baseline_row()), WIDTH // 2


def _draw(*strokes: tuple[tuple[int, int], tuple[int, int], int, float]) -> np.ndarray:
    """A mean of strokes: from a point to a point (right of the middle and up from the baseline), width, darkness."""
    mean = np.zeros((HEIGHT, WIDTH), np.float32)
    for start, end, width, darkness in strokes:
        drawing = np.zeros_like(mean)
        points = [(MIDDLE + x, BASELINE_ROW - y) for x, y in (start, end)]
        cv2.line(drawing, *points, float(darkness), width)
        mean = np.maximum(mean, drawing)
    return mean


def _count(bitmap: np.ndarray) -> tuple[int, int]:
    """Its pieces and holes."""
    paper = cv2.copyMakeBorder(1 - bitmap, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    return (cv2.connectedComponents(bitmap, connectivity=8)[0] - 1,
            cv2.connectedComponents(paper, connectivity=4)[0] - 2)


def _mend(label: str, mean: np.ndarray, is_fraktur: bool = False) -> tuple[np.ndarray, int]:
    shape = _Shape(label, mean, 10, (MIDDLE - 60, MIDDLE + 60))
    changed_count = mend_letters({label: shape}, is_fraktur)
    return _extract_glyph_bitmap(shape), changed_count


LEFT_STEM, RIGHT_STEM = ((-30, 0), (-30, 95), 16, 1.0), ((30, 0), (30, 95), 16, 1.0)


def _draw_outlined(*extra: tuple[tuple[int, int], tuple[int, int], int, float]) -> np.ndarray:
    """An "A" with a small bowl and white lines inside its strokes."""
    mean = _draw(((-30, 0), (-5, 130), 24, 1.0), ((30, 0), (5, 130), 24, 1.0), ((-20, 40), (20, 40), 14, 1.0),
                 ((-14, 80), (14, 80), 26, 1.0), *extra)
    for start, end in (((-29, 10), (-25, 32)), ((-19, 62), (-15, 84)), ((29, 10), (25, 32)), ((19, 62), (15, 84))):
        cv2.line(mean, *((MIDDLE + x, BASELINE_ROW - y) for x, y in (start, end)), 0.0, 3)
    return mean


class ExpectedShapeTest(unittest.TestCase):
    def test_pieces(self):
        for text, count in (("o", 1), ("i", 2), ("í", 2), ("ï", 3), ("é", 2), ("ấ", 3), ("ç", 2), ("fi", 3), (";", 2),
                            ("5", 1), ("æ", 1), ("đ", 1), ("ő", 3), ("ĳ", 4)):
            self.assertEqual(count_expected_pieces(text), count, text)
        for text in "✠\U000F1234Ξ":
            self.assertIsNone(count_expected_pieces(text), text)

    def test_holes(self):
        self.assertEqual([count_expected_holes(text) for text in ("e", "é", "B", "å", "n", "ob")], [1, 1, 2, 2, 0, 2])


class OrnamentedLettersTest(unittest.TestCase):
    """The Missale's title is outlined; filling its cracks also filled the bowls of its "A" and "R"."""

    def test_their_holes_stay(self):
        mean = _draw_outlined()
        bitmap, changed_count = _mend("A", mean)
        self.assertEqual((_count(bitmap)[1], changed_count), (_count((mean >= 0.5).astype(np.uint8))[1], 0))

    def test_a_worn_letter_among_plain_ones_is_mended(self):
        shapes = {"A": _Shape("A", _draw_outlined(), 10, (MIDDLE - 60, MIDDLE + 60))}
        shapes |= {letter: _Shape(letter, _draw(LEFT_STEM), 10, (MIDDLE - 60, MIDDLE + 60)) for letter in "IL"}
        self.assertEqual(mend_letters(shapes), 1)
        self.assertLess(_count(_extract_glyph_bitmap(shapes["A"]))[1], 4)

    def test_what_stands_beside_them_goes_and_loose_ornament_within_stays(self):
        beside, within = ((56, 60), (56, 72), 5, 1.0), ((0, 8), (0, 16), 5, 1.0)
        plain, extended = (_mend("A", _draw_outlined(*extra))[0] for extra in ((), (beside, within)))
        self.assertEqual(_count(extended)[0], _count(plain)[0] + 1)
        self.assertTrue(extended[BASELINE_ROW - 12, MIDDLE])
        self.assertFalse(extended[BASELINE_ROW - 66, MIDDLE + 56])

    def test_a_strip_of_a_rule_above_them_goes(self):
        with_strip = _draw_outlined(((-55, 170), (55, 170), 8, 1.0))
        np.testing.assert_array_equal(_mend("A", with_strip)[0], _mend("A", _draw_outlined())[0])

    def test_one_drawn_anew_is_the_prints_again(self):
        shape = _Shape("A", _draw(LEFT_STEM), 10, (MIDDLE - 60, MIDDLE + 60), sharpened=_draw_outlined())
        with mock.patch.object(letter_wholeness, "_are_ornamented", return_value=True):
            mend_letters({"A": shape})
        np.testing.assert_array_equal(shape.mean, _draw_outlined())
        self.assertIsNone(shape.sharpened)


class MendedLetterTest(unittest.TestCase):
    def test_a_strip_of_a_rule_above_or_below_a_capital_goes(self):
        """A rule stands above "IN NATIVITATE" of a missal, and each letter of its font had a dash over it."""
        stem = ((0, 0), (0, 140), 24, 1.0)
        plain, _ = _mend("I", _draw(stem))
        for height in (175, -40):
            strip = ((-50, height), (50, height), 8, 1.0)
            for label in "I1":
                np.testing.assert_array_equal(_mend(label, _draw(stem, strip))[0], plain, f"{label} {height}")
            self.assertEqual(_count(_mend("h", _draw(stem, strip))[0])[0], 2)  # in small letters it may be a mark
        accent = ((-15, 185), (15, 205), 12, 1.0)
        self.assertEqual(_count(_mend("Í", _draw(stem, accent))[0])[0], 2)
        serif = ((-20, 160), (20, 160), 10, 1.0)  # broken off, but near
        self.assertEqual(_count(_mend("I", _draw(stem, serif))[0])[0], 2)

    def test_a_whole_letter_stays_as_it_is(self):
        mean = _draw(LEFT_STEM, RIGHT_STEM, ((-30, 90), (30, 90), 6, 1.0))
        bitmap, changed_count = _mend("n", mean)
        self.assertEqual(changed_count, 0)
        np.testing.assert_array_equal(bitmap, (mean >= 0.5).astype(np.uint8))

    def test_a_pale_hairline_joins_two_stems_with_the_ink_it_has(self):
        bitmap, _ = _mend("n", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.4)))
        self.assertEqual(_count(bitmap), (1, 0))
        across = bitmap[BASELINE_ROW - 95:BASELINE_ROW - 65, MIDDLE].sum()  # 14 pixels of 0.4 are 5.6 black ones
        self.assertTrue(4 <= across <= 8, across)

    def test_parts_with_nothing_between_them_are_left_alone(self):
        bitmap, changed_count = _mend("n", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.15)))
        self.assertEqual((_count(bitmap)[0], changed_count), (2, 0))

    def test_specks_go_and_dots_stay(self):
        speck = ((25, 40), (25, 46), 6, 1.0)
        bitmap, _ = _mend("i", _draw(((0, 0), (0, 95), 16, 1.0), ((0, 130), (0, 136), 14, 1.0), speck))
        self.assertEqual(_count(bitmap)[0], 2)
        self.assertTrue(bitmap[BASELINE_ROW - 133, MIDDLE])
        self.assertFalse(bitmap[BASELINE_ROW - 43, MIDDLE + 25])

    def test_only_dark_ink_joins_a_speck(self):
        stem, speck = ((0, 0), (0, 95), 16, 1.0), ((24, 90), (24, 92), 5, 1.0)
        for darkness, is_kept in ((0.27, False), (0.42, True)):
            bitmap, _ = _mend("l", _draw(stem, speck, ((0, 91), (24, 91), 8, darkness)))
            self.assertEqual((_count(bitmap)[0], bool(bitmap[BASELINE_ROW - 91, MIDDLE + 24])), (1, is_kept), darkness)

    def test_a_speck_larger_than_the_dots_does_not_take_their_place(self):
        dots = [((x, 125), (x, 129), 5, 1.0) for x in (-20, 20)]
        bitmap, _ = _mend("ü", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 5), (30, 5), 8, 1.0), *dots,
                                     ((0, 60), (0, 64), 8, 1.0)))
        self.assertTrue(all(bitmap[BASELINE_ROW - 127, MIDDLE + x] for x in (-20, 20)))
        self.assertFalse(bitmap[BASELINE_ROW - 62, MIDDLE])

    def test_an_accent_is_joined_to_nothing(self):
        accent, shade = ((0, 115), (20, 135), 10, 1.0), ((-28, 90), (0, 115), 12, 0.45)
        bitmap, _ = _mend("ń", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.3), accent, shade))
        self.assertEqual(_count(bitmap)[0], 2)
        self.assertEqual(bitmap[BASELINE_ROW - 60, MIDDLE - 30], 1)
        self.assertEqual(_count(bitmap[BASELINE_ROW - 98:])[0], 1)

    def test_a_bowl_joined_on_one_side_is_closed_on_the_other(self):
        bowl = LEFT_STEM, RIGHT_STEM, ((-30, 92), (30, 92), 12, 0.42), ((-30, 4), (30, 4), 12, 0.3)
        self.assertEqual(_count(_mend("o", _draw(*bowl))[0]), (1, 1))
        self.assertEqual(_count(_mend("n", _draw(*bowl))[0]), (1, 0))

    def test_an_e_is_closed_at_its_bar_only(self):
        around = [((-30, 0), (-30, 95), 16, 1.0), ((-30, 92), (30, 92), 8, 1.0), ((30, 92), (30, 60), 14, 1.0),
                  ((-30, 4), (30, 4), 8, 1.0)]
        shaded_mouth = ((30, 4), (30, 60), 8, 0.4)
        self.assertEqual(_count(_mend("e", _draw(*around, shaded_mouth))[0])[1], 0)
        bitmap, _ = _mend("e", _draw(*around, shaded_mouth, ((-30, 52), (30, 52), 8, 0.3)))
        self.assertEqual(_count(bitmap), (1, 1))
        self.assertTrue(bitmap[BASELINE_ROW - 60:BASELINE_ROW - 45, MIDDLE].any())

    def test_cracks_are_filled_and_eyes_are_not(self):
        mean = _draw(((0, 0), (0, 95), 60, 1.0))
        mean[BASELINE_ROW - 60:BASELINE_ROW - 52, MIDDLE - 4:MIDDLE + 4] = 0
        self.assertEqual(_count(_mend("l", mean)[0])[1], 0)
        self.assertEqual(_count(_mend("e", mean)[0])[1], 1)  # it has a hole, if a small one
        mean[BASELINE_ROW - 70:BASELINE_ROW - 40, MIDDLE - 10:MIDDLE + 10] = 0
        self.assertEqual(_count(_mend("l", mean)[0])[1], 1)  # too large for a crack

    def test_a_stroke_that_closes_a_bowl_leaves_no_cracks(self):
        def close_bowl(mean, shown, bitmap, *_):
            mean[BASELINE_ROW - 50, MIDDLE] = bitmap[BASELINE_ROW - 50, MIDDLE] = 0  # where it does not quite fit
            return False

        with mock.patch.object(letter_wholeness, "_close_bowl", close_bowl):
            bitmap, changed_count = _mend("l", _draw(((0, 0), (0, 95), 60, 1.0)))
        self.assertEqual((_count(bitmap), changed_count), ((1, 0), 1))

    def test_what_stands_loose_under_an_overhang_is_a_neighbor_but_not_in_a_ligature(self):
        letter = ((-30, 0), (-30, 130), 16, 1.0), ((-30, 130), (30, 130), 14, 1.0)
        loose_stem = (20, 0), (20, 80), 14, 1.0
        for label, expected_count in (("f", 1), ("ſ", 1), ("Ť", 1), ("fi", 2), ("ffi", 2)):
            with self.subTest(label):
                self.assertEqual(_count(_mend(label, _draw(*letter, loose_stem))[0]), (expected_count, 0))

    def test_capitals_of_fraktur_may_have_loose_strokes(self):
        mean = _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.4))
        self.assertEqual([_count(_mend(label, mean, is_fraktur=True)[0])[0] for label in "Nn"], [2, 1])

    def test_nothing_is_done_to_signs_it_does_not_know(self):
        self.assertEqual(_mend("✠", _draw(LEFT_STEM, RIGHT_STEM, ((-30, 80), (30, 80), 14, 0.4)))[1], 0)

    def test_the_next_letter_under_a_hook_is_left_out(self):
        letter = [((0, 0), (0, 130), 16, 1.0), ((0, 125), (45, 125), 16, 1.0)]
        next_letter = ((45, 5), (45, 60), 12, 1.0)
        whole, _ = _mend("f", _draw(*letter))
        for text, part_count in (("f", 1), ("T", 1), ("r", 2)):
            bitmap, _ = _mend(text, _draw(*letter, next_letter))
            self.assertEqual(_count(bitmap)[0], part_count, text)
        np.testing.assert_array_equal(_mend("f", _draw(*letter, next_letter))[0], whole)
        np.testing.assert_array_equal(_mend("f", _draw(*letter, ((-45, 5), (-45, 60), 12, 1.0)))[0], whole)

    def test_a_hook_broken_off_stays(self):
        bitmap, _ = _mend("f", _draw(((0, 0), (0, 110), 16, 1.0), ((30, 125), (45, 125), 16, 1.0)))
        self.assertEqual(_count(bitmap)[0], 2)


class RedrawnLetterTest(unittest.TestCase):
    """Letters that a network drew anew, all ink or paper, and what their prints show."""

    HAIRLINE = (-30, 80), (30, 80), 14, 0.4
    THIN_STEMS = ((-30, 0), (-30, 95), 8, 1.0), ((30, 0), (30, 95), 8, 1.0)

    def _mend(self, label: str, redrawn: np.ndarray, sharpened: np.ndarray) -> tuple[_Shape, int]:
        shapes = {label: _Shape(label, redrawn, 10, (MIDDLE - 60, MIDDLE + 60), sharpened=sharpened)}
        changed_count = mend_letters(shapes)
        self.assertIsNone(shapes[label].sharpened)
        return shapes[label], changed_count

    def _is_ink(self, shape: _Shape, x: int, y: int) -> bool:
        return bool(_extract_glyph_bitmap(shape)[BASELINE_ROW - y, MIDDLE + x])

    def test_its_parts_are_joined_where_the_prints_show_a_stroke(self):
        shape, changed_count = self._mend("n", _draw(*self.THIN_STEMS), _draw(LEFT_STEM, RIGHT_STEM, self.HAIRLINE))
        self.assertEqual((_count(_extract_glyph_bitmap(shape)), changed_count), ((1, 0), 1))
        self.assertEqual([self._is_ink(shape, x, 40) for x in (-30, -37)], [True, False])
        across = _extract_glyph_bitmap(shape)[:, MIDDLE].sum()  # 14 pixels of 0.4 are 5.6 black ones
        self.assertTrue(4 <= across <= 8, across)

    def test_its_bowl_is_closed_where_the_prints_show_a_stroke(self):
        foot = (-30, 10), (30, 10), 8, 1.0
        shape, _ = self._mend("o", _draw(*self.THIN_STEMS, foot), _draw(LEFT_STEM, RIGHT_STEM, foot, self.HAIRLINE))
        self.assertEqual(_count(_extract_glyph_bitmap(shape)), (1, 1))
        self.assertFalse(self._is_ink(shape, -37, 40))

    def test_the_prints_letter_takes_its_place_where_it_has_fewer_faults(self):
        bars = [((-30, y), (30, y), 8, 1.0) for y in (10, 80)]  # at the feet of the redrawn "n", which has run together
        shape, changed_count = self._mend("n", _draw(*self.THIN_STEMS, *bars), _draw(LEFT_STEM, RIGHT_STEM, bars[1]))
        self.assertEqual((_count(_extract_glyph_bitmap(shape)), changed_count), ((1, 0), 0))
        self.assertTrue(self._is_ink(shape, -37, 40))
        blob, block = ((0, 150), (0, 150), 40, 1.0), ((0, 0), (0, 95), 70, 1.0)
        for label, redrawn, printed, expected, expected_change in (
                ("n", (*self.THIN_STEMS, bars[1], blob), (bars[1],), (1, 0), 0),  # ink of the row above
                ("o", (block,), tuple(bars), (1, 1), 0),  # its eye has run in
                ("n", (*self.THIN_STEMS, *bars), (self.HAIRLINE,), (1, 0), 1)):  # its prints' letter is mended too
            shape, changed_count = self._mend(label, _draw(*redrawn), _draw(LEFT_STEM, RIGHT_STEM, *printed))
            self.assertEqual((_count(_extract_glyph_bitmap(shape)), changed_count), (expected, expected_change))

    def test_a_letter_as_good_stays_as_it_was_drawn(self):
        bars = [((-30, y), (30, y), 8, 1.0) for y in (10, 80)]
        for label, strokes in (("n", (bars[1],)), ("n", tuple(bars)), ("✠", ())):  # right, as wrong, not known
            shape, _ = self._mend(label, _draw(*self.THIN_STEMS, *strokes), _draw(LEFT_STEM, RIGHT_STEM, *strokes))
            self.assertFalse(self._is_ink(shape, -37, 40), label)


class SecondShapeTest(unittest.TestCase):
    STEM, DOT = ((0, 0), (0, 95), 16, 1.0), ((0, 125), (0, 130), 16, 1.0)

    def _merge(self, letter: str, first: np.ndarray, second: np.ndarray) -> tuple[dict[str, _Shape], list[str]]:
        shapes = {label: _Shape(label, mean, 10, (MIDDLE - 60, MIDDLE + 60))
                  for label, mean in ((letter, first), (letter + ALTERNATE_SUFFIX, second))}
        return shapes, merge_incomplete_shapes(shapes)

    def test_the_shape_without_its_dot_goes(self):
        dotted, dotless = _draw(self.STEM, self.DOT), _draw(self.STEM)
        for first, second in ((dotted, dotless), (dotless, dotted)):
            shapes, merged_letters = self._merge("i", first, second)
            self.assertEqual((merged_letters, list(shapes), shapes["i"].label), (["i"], ["i"], "i"))
            np.testing.assert_array_equal(shapes["i"].mean, dotted)

    def test_two_designs_stay(self):
        dotted, slim = _draw(self.STEM, self.DOT), _draw(((0, 0), (0, 95), 10, 1.0), self.DOT)
        self.assertEqual(self._merge("i", dotted, slim)[1], [])
        self.assertEqual(self._merge("l", _draw(self.STEM), dotted)[1], [], "the extra piece is a speck")


if __name__ == "__main__":
    unittest.main()
