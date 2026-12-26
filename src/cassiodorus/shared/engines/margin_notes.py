"""Notes in the margin, told from the text beside them before the page is read.

Histories and statutes have short notes in small type beside the paragraphs they sum up. Often only a narrow gap parts
them from the text, and Tesseract reads across it: words of both are mixed in one line, and notes that stand between two
lines of text are lost. What tells them is an upright gap over the whole page with no letter in it, a straight edge of
the text on one side, and a few lines of a smaller type close by on the other. Line numbers have too few letters for a
line, the columns of a table letters of one size, and the dark edge of a scan lies farther off. A page with an upright
line printed in its text or in the gap has a table, columns or a frame, and is left as it is."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LEANS = np.arange(-0.012, 0.0121, 0.002)  # pixels to the right per row down that a gap is looked for at
# height and width of what may be a letter: in pixels, and as shares of the page's height and width
MIN_LETTER_HEIGHT_PX, MIN_LETTER_WIDTH_PX = 8, 3
MAX_LETTER_HEIGHT_SHARE, MAX_LETTER_WIDTH_SHARE = 0.05, 0.12
MIN_MAX_LETTER_HEIGHT_RATIO = 0.45, 3.2  # height of a letter against the page's median one
MIN_MAX_GAP_X_HEIGHTS = 0.35, 4.0  # width of the gap between text and notes, in median letters' heights
MAX_CROSSING_LETTERS_SHARE = 0.002  # share of the page's letters that may stand in the gap: dirt, or a wide letter...
MIN_CROSSING_LETTERS_ALLOWED = 1  # ...though this many always may
MIN_RULE_HEIGHT_SHARE, MIN_RULE_PIECE_SHARE = 0.25, 1 / 40  # of the page's height: a printed line, and its whole pieces
MIN_NOTE_LINES, MIN_LETTERS_IN_NOTE_LINE = 3, 5  # full lines a margin's notes have at least, and letters in one...
MIN_LETTERS_IN_LINES_SHARE = 0.7  # ...and share of the letters in full lines: specks and the ends of words have few
MAX_NOTE_WIDTH_SHARE = 0.35  # ...and width of the widest at most, as a share of the text's
MAX_NOTE_DISTANCE_X_HEIGHTS = 4.0  # median distance of the notes' lines from the gap, at most
MAX_NOTE_TYPE_RATIO = 0.96  # height of the notes' letters against the text's, at most
MIN_TEXT_LETTERS = 150  # letters of the text beside them, at least
MIN_LINES_AT_EDGE_SHARE, MIN_LINES_AT_EDGE = 0.55, 10  # of the text's lines, how many begin, or end, at the gap
MAX_EDGE_DISTANCE_X_HEIGHTS = 1.2  # how far from the gap they may do so
LINE_HEIGHT_X_HEIGHTS = 2.2  # height of the rows of the page that stand for lines


@dataclass(frozen=True)
class NoteGap:
    """The gap between the text and the notes in one margin."""

    are_notes_left: bool
    start: float  # its middle at row 0 of the page
    lean: float  # pixels to the right per row down
    width: float  # pixels


@dataclass(frozen=True)
class _Letters:
    """A page's letters: their edges and middles, by letter."""

    left: np.ndarray
    right: np.ndarray
    middle_y: np.ndarray
    height: np.ndarray
    x_height: float  # the median letter's height


def find_note_gaps(ink: np.ndarray) -> list[NoteGap]:
    """The gaps between a page's text and the notes in its margins, from left to right (ink: uint8, 1 for ink)."""
    letters = _find_letters(ink)
    if letters is None or _has_rule_in_text(ink, letters):
        return []
    max_crossing = max(MIN_CROSSING_LETTERS_ALLOWED, int(MAX_CROSSING_LETTERS_SHARE * len(letters.left)))
    clearest_gaps: dict[bool, NoteGap] = {}
    for allowed_crossing in range(max_crossing + 1):
        gaps = [gap for lean in LEANS for gap in _find_gaps(letters, lean, allowed_crossing, *ink.shape)
                if gap.are_notes_left not in clearest_gaps]
        for gap in sorted(gaps, key=lambda gap: gap.width):
            clearest_gaps[gap.are_notes_left] = gap
        if len(clearest_gaps) == 2:
            break
    return [clearest_gaps[is_left] for is_left in (True, False) if is_left in clearest_gaps]


def _find_letters(ink: np.ndarray) -> _Letters | None:
    """The page's letters; None when there are too few."""
    height, width = ink.shape
    x, y, w, h = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:, :4].T
    is_letter = ((h >= MIN_LETTER_HEIGHT_PX) & (h < MAX_LETTER_HEIGHT_SHARE * height)
                 & (w >= MIN_LETTER_WIDTH_PX) & (w < MAX_LETTER_WIDTH_SHARE * width))
    if is_letter.sum() < MIN_TEXT_LETTERS:
        return None
    x_height = float(np.median(h[is_letter]))
    lowest, highest = (ratio * x_height for ratio in MIN_MAX_LETTER_HEIGHT_RATIO)
    is_letter &= (h > lowest) & (h < highest)
    return _Letters(x[is_letter], (x + w)[is_letter], (y + h / 2)[is_letter], h[is_letter], x_height)


def _has_rule_in_text(ink: np.ndarray, letters: _Letters) -> bool:
    """Whether a long upright line is printed among the page's letters."""
    min_piece_height = max(int(MIN_RULE_PIECE_SHARE * ink.shape[0]), 15)
    strokes = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((min_piece_height, 1), np.uint8))
    x, _, w, h = cv2.connectedComponentsWithStats(strokes, connectivity=8)[2][1:, :4].T
    is_inside = (x > np.quantile(letters.left, 0.02)) & (x + w < np.quantile(letters.right, 0.98))
    return bool((is_inside & (h >= MIN_RULE_HEIGHT_SHARE * ink.shape[0])).any())


def _find_gaps(letters: _Letters, lean: float, allowed_crossing: int, page_height: int, page_width: int
               ) -> list[NoteGap]:
    """The gaps with this lean, and at most so many letters in any column of them, that part notes from the text."""
    shift = lean * (letters.middle_y - page_height / 2)
    left, right = np.rint(letters.left - shift).astype(int), np.rint(letters.right - shift).astype(int)
    changes = np.zeros(page_width + 1, np.int32)  # in the number of letters that stand over a column of pixels
    np.add.at(changes, np.clip(left, 0, page_width), 1)
    np.add.at(changes, np.clip(right, 0, page_width), -1)
    crossing = np.cumsum(changes)[:page_width]
    is_free = crossing <= allowed_crossing
    is_free[:max(left.min(), 0)] = is_free[max(right.max(), 0):] = False
    ends = np.flatnonzero(np.diff(np.concatenate([[0], is_free.astype(int), [0]])))
    narrowest, widest = (ratio * letters.x_height for ratio in MIN_MAX_GAP_X_HEIGHTS)
    gaps = []
    for start, end in zip(ends[::2], ends[1::2]):
        if not narrowest <= end - start <= widest:
            continue
        clearest_columns = start + np.flatnonzero(crossing[start:end] == crossing[start:end].min())
        middle = float(np.median(clearest_columns)) + 0.5
        is_left = (left + right) / 2 < middle
        for are_notes_left in (True, False):
            is_note = is_left if are_notes_left else ~is_left
            text_edge, note_edge = (end, start) if are_notes_left else (start, end)
            text_distances = _measure_line_distances(letters, left, right, ~is_note, text_edge, not are_notes_left)
            note_distances = _measure_line_distances(letters, left, right, is_note, note_edge, are_notes_left)
            if (_are_notes(letters, left, right, is_note) and _is_straight_edge(text_distances)
                    and np.median(note_distances) <= MAX_NOTE_DISTANCE_X_HEIGHTS):
                gaps.append(NoteGap(are_notes_left, middle - lean * page_height / 2, float(lean), float(end - start)))
    return gaps


def _are_notes(letters: _Letters, left: np.ndarray, right: np.ndarray, is_note: np.ndarray) -> bool:
    """Whether these letters are a margin's notes, and the others the text they stand beside."""
    if (~is_note).sum() < MIN_TEXT_LETTERS:
        return False
    rows = (letters.middle_y[is_note] / (LINE_HEIGHT_X_HEIGHTS * letters.x_height)).astype(int)
    line_letters = np.unique(rows, return_counts=True)[1]
    is_full_line = line_letters >= MIN_LETTERS_IN_NOTE_LINE
    if (is_full_line.sum() < MIN_NOTE_LINES
            or line_letters[is_full_line].sum() < MIN_LETTERS_IN_LINES_SHARE * line_letters.sum()):
        return False
    note_width = right[is_note].max() - left[is_note].min()
    text_width = np.quantile(right[~is_note], 0.98) - np.quantile(left[~is_note], 0.02)
    note_heights, text_heights = (np.quantile(letters.height[some], (0.4, 0.75)) for some in (is_note, ~is_note))
    return (note_width <= MAX_NOTE_WIDTH_SHARE * text_width
            and float((note_heights / text_heights).mean()) <= MAX_NOTE_TYPE_RATIO)


def _measure_line_distances(letters: _Letters, left: np.ndarray, right: np.ndarray, is_on_side: np.ndarray,
                            edge: int, is_left_of_gap: bool) -> np.ndarray:
    """How far from the gap's edge each line on one side of it stops, in x-heights."""
    if not is_on_side.any():
        return np.array([np.inf])
    rows = (letters.middle_y[is_on_side] / (LINE_HEIGHT_X_HEIGHTS * letters.x_height)).astype(int)
    distances = edge - right[is_on_side] if is_left_of_gap else left[is_on_side] - edge
    nearest = np.full(rows.max() + 1, np.inf)
    np.minimum.at(nearest, rows, distances)
    return nearest[np.isfinite(nearest)] / letters.x_height


def _is_straight_edge(line_distances: np.ndarray) -> bool:
    """Whether many of the text's lines begin (or end) at the gap: where few do, it is a gap in a table."""
    is_at_edge = np.abs(line_distances) <= MAX_EDGE_DISTANCE_X_HEIGHTS
    return bool(is_at_edge.sum() >= MIN_LINES_AT_EDGE and is_at_edge.mean() >= MIN_LINES_AT_EDGE_SHARE)
