"""The letters of a word in capitals are cut out by its pieces of ink, though some touch or are broken."""

import unittest

import numpy as np

from cassiodorus.stages.font_loop.capital_cuts import cut_capitals, find_capital_cuts

TOP, FOOT = 10, 60  # rows of the capitals


def _draw(*spans: tuple[int, int], top: int = TOP, foot: int = FOOT, ink: np.ndarray | None = None) -> np.ndarray:
    """Ink of a word 400 columns wide: a block for each of these columns."""
    ink = np.zeros((80, 400), np.uint8) if ink is None else ink
    for left, right in spans:
        ink[top:foot, left:right] = 1
    return ink


def _join(ink: np.ndarray, left: int, right: int) -> np.ndarray:
    ink[FOOT - 3:FOOT, left:right] = 1  # a serif that reaches over to the next letter
    return ink


class CapitalCutsTest(unittest.TestCase):
    def _cut(self, letters: str, ink: np.ndarray) -> list[tuple[str, int, int, bool]]:
        return [(cut.letter, cut.box.x, cut.box.right, cut.is_alone) for cut in cut_capitals(ink > 0, letters)]

    def test_letters_that_touch_are_cut_where_the_ink_is_least(self):
        """SUMTIBUS of a missal's title page: its "U" touches the "M"."""
        ink = _join(_draw((10, 50), (60, 100), (106, 158), (170, 210), (220, 242)), 100, 106)
        cuts = find_capital_cuts(ink, "SUMTI")
        self.assertEqual([cuts[0], cuts[1], *cuts[3:]], [10, 55, 164, 215, 242])
        self.assertTrue(100 <= cuts[2] <= 106, cuts)
        self.assertEqual([is_alone for _, _, _, is_alone in self._cut("SUMTI", ink)], [True, False, False, True, True])

    def test_letters_that_touch_may_end_elsewhere_than_usual(self):
        ink = _join(_draw((10, 45), (50, 110), (130, 180)), 45, 50)
        (_, _, right, _), (_, left, _, _), _ = self._cut("LUN", ink)
        self.assertEqual(left, right)
        self.assertTrue(45 <= left <= 50, left)

    def test_a_broken_letter_is_one(self):
        """The "M" of a missal's small headings is in two pieces, as wide together as an "M"."""
        self.assertEqual(self._cut("LUN", _draw((10, 70), (90, 115), (125, 150), (170, 230))),
                         [("L", 10, 70, True), ("U", 90, 150, True), ("N", 170, 230, True)])

    def test_a_ring_inside_another_is_no_letter(self):
        ink = _draw((10, 60), (80, 130))
        ink[TOP + 2:FOOT - 2, 12:58] = 0
        _draw((15, 55), top=TOP + 4, foot=FOOT - 4, ink=ink)
        self.assertEqual(self._cut("OL", ink), [("O", 10, 60, True), ("L", 80, 130, True)])

    def test_a_piece_too_wide_for_its_letters_is_left_out(self):
        ink = _draw((10, 50), (90, 130), (170, 210), (250, 360))
        self.assertEqual([letter for letter, *_ in self._cut("LUNO", ink)], ["L", "U", "N"])
        self.assertIsNone(find_capital_cuts(ink, "LUNO"))
        few_right = _draw((0, 30), (130, 160), (260, 268), (368, 376), (476, 566), ink=np.zeros((80, 600), np.uint8))
        self.assertEqual(self._cut("LUNOZ", few_right), [])

    def test_the_mark_after_a_word_has_a_cut_of_its_own(self):
        letters = (10, 50), (60, 100)
        ink = _draw((110, 118), top=FOOT - 8, ink=_draw(*letters))
        self.assertEqual(find_capital_cuts(ink, "LU."), [10, 55, 105, 118])
        self.assertIsNone(find_capital_cuts(_draw(*letters), "LU."))
        self.assertEqual(find_capital_cuts(_draw(*letters), "LU"), [10, 55, 100])

    def test_only_words_in_capitals_are_cut(self):
        for letters in ("Lu", "L.", "12", "L-U"):
            self.assertIsNone(find_capital_cuts(_draw((10, 50), (60, 100)), letters), letters)
        self.assertEqual(cut_capitals(np.zeros((80, 400), bool), "LU"), [])


if __name__ == "__main__":
    unittest.main()
