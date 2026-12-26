"""The letters of a word in capitals, cut out by its pieces of ink where some of them touch or are broken.

The reader's boxes do not do for a heading. Where letters touch they are often those of the wrong ones: "DIE" of the
Missale of 1852 had boxes of ")I", "IE" and half an "E". Nor does what the loop does for the text, which moves cuts to
where the letters fit their average shapes: those are of other typefaces, and "SUMTIBUS", whose "U" touches the "M", was
cut through the middle of the "I" and the last "U".

So the pieces of ink are matched with the letters such that each piece is about as wide as its letters usually are. One
may hold several letters that touch, which are then cut where the ink is least near where each should end; and a broken
letter may be in up to three pieces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from cassiodorus.shared.model import Box
from .letter_pieces import MARKS_AFTER_WORDS, find_gap, find_mark_columns

# height of a capital's piece of ink as a share of its word's usual one: the loose parts inside ornamented letters are
# lower. The usual one is that of the pieces so high as this share of the highest, which may be a Q with its tail
MIN_CAPITAL_HEIGHT_SHARE, MIN_TALL_HEIGHT_SHARE = 0.8, 0.6
USUAL_WIDTH_BY_CAPITAL = {"I": 0.55, "J": 0.8, "M": 1.3, "W": 1.4, "Æ": 1.4, "Œ": 1.4}  # to that of the others
MAX_LETTER_WIDTH_RATIO = 1.6  # width of a piece of ink over that of the letters in it, or the other way round
MAX_LETTER_PIECES = 3  # that a letter may be broken into
MAX_CUT_SHIFT_SHARE = 0.4  # share of a letter's width by which it may end elsewhere than usual, where letters touch


@dataclass(frozen=True)
class CutCapital:
    """A letter, its box on the word's ink, and whether no other letter touches it."""

    letter: str
    box: Box
    is_alone: bool


def cut_capitals(ink: np.ndarray, letters: Sequence[str]) -> list[CutCapital]:
    """The capitals of a word, without those whose piece of ink is much too wide or narrow for them; none where most
    are. ink: true where the word's rows and columns are inked."""
    pieces = _find_standing_pieces(ink)
    if not letters or not pieces:
        return []
    letter_width = sum(piece.w for piece in pieces) / sum(map(_get_usual_width, letters))
    found = []
    for box, in_box in _match_pieces(pieces, letters, letter_width):
        width_ratio = box.w / sum(map(_get_usual_width, in_box)) / letter_width
        if not 1 / MAX_LETTER_WIDTH_RATIO <= width_ratio <= MAX_LETTER_WIDTH_RATIO:
            continue
        columns = _cut_piece(ink[box.y:box.bottom, box.x:box.right].sum(0),
                             [_get_usual_width(letter) for letter in in_box])
        found += [CutCapital(letter, Box(box.x + left, box.y, right - left, box.h), len(in_box) == 1)
                  for letter, left, right in zip(in_box, columns, columns[1:])]
    return found if 2 * len(found) >= len(letters) else []


def find_capital_cuts(ink: np.ndarray, letters: Sequence[str]) -> list[int] | None:
    """The columns at which a word in capitals is cut, one more than it has letters, or None where its pieces of ink do
    not tell all. Its last letter may be a full stop or a comma."""
    has_mark = letters[-1] in MARKS_AFTER_WORDS
    capitals = letters[:len(letters) - has_mark]
    if len(capitals) < 2 or not all(letter.isupper() for letter in capitals):
        return None
    boxes = [capital.box for capital in cut_capitals(ink, capitals)]
    if len(boxes) != len(capitals):
        return None
    spans = [(box.x, box.right) for box in boxes]
    if has_mark:
        mark = find_mark_columns(ink, spans[-1][1], float(np.median([box.h for box in boxes])))
        if mark is None:
            return None
        spans.append(mark)
    column_ink = ink.sum(0, dtype=np.int64)
    cuts = [spans[0][0], *(find_gap(column_ink, right, next_left) for (_, right), (next_left, _)
                           in zip(spans, spans[1:])), spans[-1][1]]
    return cuts if all(a < b for a, b in zip(cuts, cuts[1:])) else None


def _find_standing_pieces(ink: np.ndarray) -> list[Box]:
    """The pieces of a word's ink that are as high as its capitals, from left to right; none inside another, as the
    inner ring of an outlined "O" is."""
    if not ink.size:
        return []
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(ink, np.uint8), connectivity=8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    tall_heights = heights[heights >= MIN_TALL_HEIGHT_SHARE * heights.max(initial=0)]
    min_height = MIN_CAPITAL_HEIGHT_SHARE * float(np.median(tall_heights)) if len(tall_heights) else 0.0
    pieces = [Box(x, y, w, h) for x, y, w, h, _ in stats[1:].tolist() if h >= min_height]
    return sorted((piece for piece in pieces if not any(_is_within(piece, other) for other in pieces)),
                  key=lambda piece: piece.x)


def _is_within(box: Box, other: Box) -> bool:
    return box != other and (box.x >= other.x and box.right <= other.right
                             and box.y >= other.y and box.bottom <= other.bottom)


def _match_pieces(pieces: list[Box], letters: Sequence[str], letter_width: float) -> list[tuple[Box, list[str]]]:
    """Which letters each piece of ink holds, one or several that touch, or which pieces a broken letter is in: such
    that all are about as wide as these letters usually are, a common one being letter_width. Nothing if they cannot
    be."""
    ends = np.cumsum([0.0, *map(_get_usual_width, letters)]) * letter_width  # of the letters, set close
    misfits = np.full((len(pieces) + 1, len(letters) + 1), np.inf)  # of so many pieces with so many letters
    misfits[0, 0] = 0.0
    steps: dict[tuple[int, int], tuple[int, int]] = {}  # the pieces and letters without the last match
    for piece_end in range(1, len(pieces) + 1):
        for letter_end in range(1, len(letters) + 1):
            starts = [(piece_end - 1, letter_start) for letter_start in range(letter_end)]
            starts += [(piece_end - count, letter_end - 1) for count in range(2, min(MAX_LETTER_PIECES, piece_end) + 1)]
            for piece_start, letter_start in starts:
                width = _join_boxes(pieces[piece_start:piece_end]).w
                misfit = misfits[piece_start, letter_start] + (ends[letter_end] - ends[letter_start] - width) ** 2
                if misfit < misfits[piece_end, letter_end]:
                    misfits[piece_end, letter_end] = misfit
                    steps[piece_end, letter_end] = piece_start, letter_start
    matched, end = [], (len(pieces), len(letters))
    while end in steps:
        start = steps[end]
        matched.append((_join_boxes(pieces[start[0]:end[0]]), letters[start[1]:end[1]]))
        end = start
    return matched[::-1]


def _join_boxes(boxes: list[Box]) -> Box:
    left, top = min(box.x for box in boxes), min(box.y for box in boxes)
    return Box(left, top, max(box.right for box in boxes) - left, max(box.bottom for box in boxes) - top)


def _cut_piece(column_ink: np.ndarray, usual_widths: list[float]) -> list[int]:
    """The columns at which a piece of ink is cut into letters of these widths, its ends among them: those with the
    least ink near where the letters should end."""
    ends = np.cumsum(usual_widths) / sum(usual_widths) * len(column_ink)
    reach = MAX_CUT_SHIFT_SHARE * len(column_ink) / len(usual_widths)
    cuts = [0]
    for end in ends[:-1]:
        first = max(int(end - reach), cuts[-1] + 1)
        near = column_ink[first:max(int(end + reach) + 1, first + 1)]
        least = np.flatnonzero(near == near.min()) if len(near) else np.zeros(1, int)
        cuts.append(min(first + int(least[len(least) // 2]), len(column_ink) - 1))
    return [*cuts, len(column_ink)]


def _get_usual_width(letter: str) -> float:
    """How wide a capital is, in no unit but that of the others."""
    return USUAL_WIDTH_BY_CAPITAL.get(letter, 1.0)
