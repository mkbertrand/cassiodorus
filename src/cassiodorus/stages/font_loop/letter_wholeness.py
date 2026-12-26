"""Whole letters: a rebuilt letter has as many pieces and holes as its kind has in type, and no specks.

The mean of a letter's prints is cut at half darkness. Where a scan is pale, a hairline ("n" from its stem to its arch,
the ends of an "S") is paler than that along part of its way, and the letter falls into two. A mean of few prints also
keeps their specks and cracks. In published typefaces every letter is of one piece, but for dots, accents and a few
signs, so more pieces are a fault, and the mean itself tells how to mend it:

- two parts with paler ink between them are joined along its darkest path, by a stroke that holds as much ink as the
  mean shows across that path: a hairline that the scan blurred is wide and pale in it, and narrow and black again;
- specks beyond the letter's number of pieces go, and other small parts that nothing dark leads to. A large part stays:
  it may be the letter's design, or another letter;
- a crack, a small hole in a letter that has fewer holes, is filled;
- a bowl that is open ("p" joined to its stem above, but not below) is closed where a hole shows when the mean is cut at
  a lower darkness, if the letter is one that always has it.

A rule above a heading, where the heading's box reaches up to it, leaves a strip over each of its letters: over
"IN NATIVITATE" of a missal they stood as a row of dashes. What stands wholly above or below a capital or a figure, and
well apart from it, goes first, however large it is.

A letter that a network drew anew (letter_redrawing.py) is all ink or paper, so what its prints show in between is taken
from the sharpened letter, and where that one has fewer faults in the end, it is the letter.

Capitals of Fraktur are made of strokes that stand apart in some designs, and are only rid of specks.

So are ornamented letters, as titles have them: outlined, with a white line inside each stroke, or with curls in their
bowls. Each has many holes and loose parts, and none is a fault: filling its small holes as cracks also filled the bowls
of the "A" and the "R" of "MISSALE ROMANUM". A font is ornamented when most of its letters have such holes; a worn
letter of a plain one has one or two.
"""

from __future__ import annotations

import heapq
import unicodedata
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import ALTERNATE_CODE_POINT_OFFSET
from .average_shapes import ALTERNATE_SUFFIX, CANVAS_XHEIGHT_PX, compute_baseline_row, _is_alternate, _Shape
from .letter_outlines import _extract_glyph_bitmap

SQUARE_X_HEIGHT_PX = CANVAS_XHEIGHT_PX ** 2  # canvas pixels
MAX_NOISE_AREA_SQUARE_X_HEIGHTS = 0.002  # a part this small is a speck, whatever is beside it...
MAX_SPECK_AREA_SQUARE_X_HEIGHTS = 0.01  # ...and one this small, a quarter of an "i"'s dot, if nothing dark leads to it
MAX_LOOSE_PART_SHARE = 0.04  # share of a letter's ink that a part it is not joined to has at most, to be left out
OVERHANGING_LETTERS = frozenset("fſFPTVWY7")  # nothing but their foot stands under their hook, arm or bowl
MAX_NEIGHBOR_TOP_X_HEIGHTS = 0.95  # a loose part beside that foot that ends below this is the next letter's
MAX_CRACK_AREA_SQUARE_X_HEIGHTS = 0.015  # the eye of an "e" has three times that
MIN_STRIP_GAP_X_HEIGHTS = 0.15  # between a capital and a strip of a rule: a serif that broke off stands nearer
# the palest point of the path between two parts: ink shows there, if too little of it. A speck needs more
MIN_JOIN_DARKNESS, MIN_SPECK_JOIN_DARKNESS = 0.2, 0.35
JOIN_WIDTH_RANGE_X_HEIGHTS = 0.03, 0.12  # what a join may measure across: from a fine hairline to a thin stroke
MAX_JOIN_LENGTH_X_HEIGHTS = 0.6
CLOSING_DARKNESS_STEPS = 0.45, 0.4, 0.35, 0.3, 0.25, 0.2  # darknesses at which a missing hole is looked for
MIN_HOLE_AREA_SQUARE_X_HEIGHTS = 0.02  # what counts as one
MAX_RIM_TO_INK_X_HEIGHTS = 0.08  # from the rim of a hole, cut at a lower darkness, to the ink around it: a blurred edge
# x-heights above the baseline between which a letter's hole lies, where it could be closed in the wrong place too
BOWL_RANGES_X_HEIGHTS = {"e": (0.3, 1.1), "a": (-0.1, 0.8)}
# x-heights above the baseline: what stands above is the mark of a small letter, or of a capital
MARK_FOOT_X_HEIGHTS = 0.92, 1.3
JOIN_PROFILE_REACH_X_HEIGHTS = 0.15  # x-heights to either side of the path in which its ink is added up
MIN_ORNAMENT_HOLES = 3  # holes beyond those of its kind that a letter of an ornamented typeface has...
MIN_ORNAMENT_HOLE_AREA_SQUARE_X_HEIGHTS = 0.0005  # ...each at least this large...
MIN_ORNAMENTED_LETTERS_SHARE = 0.5  # ...as this share of the font's letters have
DRAWING_ENLARGEMENT = 4  # times the canvas that a join is drawn at, for its edges to be smooth

# Latin letters and figures not named here have one piece and no hole; of other characters nothing is known
PIECES_BY_CHARACTER = {**dict.fromkeys(".,-–—'’‘()[]/&§", 1), **dict.fromkeys('ij:;!?"«»=“”„', 2), "%": 3}
HOLES_BY_CHARACTER = {**dict.fromkeys("ADOPRabdeopq0469Œ", 1), **dict.fromkeys("BQg8&Ææœ", 2), "§": 3}
CLOSED_LETTERS = {**dict.fromkeys("ADOPQRabdegopq069ÆŒ", 1), **dict.fromkeys("B8æœ", 2)}  # holes they never lack
DOUBLE_MARKS, RING = "\u0308\u030b\u030f", "\u030a"  # diaeresis, double acute and double grave: two pieces each
COMBINING_CLASS_ABOVE = 230  # Unicode's combining class of marks above the letter

Pixel = tuple[int, int]  # row, column


def mend_letters(shapes: dict[str, _Shape], is_fraktur: bool = False) -> int:
    """Mend the means of a font's letters before they are traced; how many were changed. A letter that was drawn anew
    (letter_redrawing.py) and has more faults even so than the one its prints give becomes that one."""
    if _are_ornamented(shapes):
        return sum([_clean_ornamented_letter(shape) for shape in shapes.values()])
    mended_count = 0
    for label, shape in shapes.items():
        has_changed = _mend_letter(shape, is_fraktur)
        if shape.sharpened is not None:
            printed_shape = replace(shape, mean=shape.sharpened, sharpened=None)
            is_mended = _mend_letter(printed_shape, is_fraktur)
            if _count_faults(shape) > _count_faults(printed_shape):
                shapes[label], has_changed = printed_shape, is_mended
            shape.sharpened = None  # not kept: a book has many fonts
        mended_count += has_changed
    return mended_count


def merge_incomplete_shapes(shapes: dict[str, _Shape]) -> list[str]:
    """Where one of a letter's two shapes lacks a piece that the other has, keep only the other: an "i" without its dot
    is no design of its own, but prints whose dot was faint. Returns the letters that have one shape now."""
    merged_letters = []
    for label in [label for label in shapes if _is_alternate(label) and label[0] in shapes]:
        letter = label[0]
        expected_count = count_expected_pieces(letter) or 0
        first_count, second_count = (min(_count_pieces(shapes[key]), expected_count) for key in (letter, label))
        if first_count == second_count:
            continue
        second_shape = shapes.pop(label)
        if second_count > first_count:
            shapes[letter] = replace(second_shape, label=letter)
        merged_letters.append(letter)
    return merged_letters


def count_expected_pieces(text: str) -> int | None:
    """How many pieces these letters have at most in type; None if it is not known."""
    count = 0
    for character in unicodedata.normalize("NFKC", text):  # "ĳ" and "ﬁ" have the pieces of their letters
        base, *marks = unicodedata.normalize("NFD", character)
        if base not in PIECES_BY_CHARACTER and not base.isdigit() and "LATIN" not in unicodedata.name(base, ""):
            return None
        count += PIECES_BY_CHARACTER.get(base, 1) + sum(2 if mark in DOUBLE_MARKS else 1 for mark in marks)
        if base in "ij" and any(unicodedata.combining(mark) == COMBINING_CLASS_ABOVE for mark in marks):
            count -= 1  # the accent takes the dot's place
    return count


def count_expected_holes(text: str) -> int:
    """How many holes these letters have at most in type."""
    return sum(HOLES_BY_CHARACTER.get(character, 0) + (character == RING)
               for character in unicodedata.normalize("NFD", text))


def count_closed_holes(text: str) -> int:
    """How many holes these letters never lack in roman and italic type."""
    return sum(CLOSED_LETTERS.get(character, 0) for character in unicodedata.normalize("NFD", text))


def _are_ornamented(shapes: dict[str, _Shape]) -> bool:
    """Whether a font's letters are, by the holes that most of them have beyond those of their kind."""
    min_area = MIN_ORNAMENT_HOLE_AREA_SQUARE_X_HEIGHTS * SQUARE_X_HEIGHT_PX
    has_ornament = []
    for shape in shapes.values():
        text = _spell_label(shape.label)
        if text.isalpha() and count_expected_pieces(text) is not None:
            _, areas = _label_paper(_extract_glyph_bitmap(shape))
            hole_count = sum(area >= min_area for area in areas.values())
            has_ornament.append(hole_count - count_expected_holes(text) >= MIN_ORNAMENT_HOLES)
    return sum(has_ornament) > MIN_ORNAMENTED_LETTERS_SHARE * len(has_ornament)


def _clean_ornamented_letter(shape: _Shape) -> bool:
    """Take out specks, and small parts beside the letter, which are its neighbours': a loose part within it is of its
    design. Whether there were any."""
    if shape.sharpened is not None:  # drawn anew by a network that has learned plain type alone
        shape.mean, shape.sharpened = shape.sharpened, None
    bitmap = _extract_glyph_bitmap(shape)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=8)
    if len(stats) < 3:
        return False
    left, top, width, height, area = stats.T
    letter_idx = 1 + int(np.argmax(area[1:]))
    is_beside = ((left + width <= left[letter_idx]) | (left >= left[letter_idx] + width[letter_idx])
                 | (top + height <= top[letter_idx]) | (top >= top[letter_idx] + height[letter_idx]))
    is_dropped = ((area <= MAX_NOISE_AREA_SQUARE_X_HEIGHTS * SQUARE_X_HEIGHT_PX)
                  | is_beside & (area <= MAX_LOOSE_PART_SHARE * np.count_nonzero(bitmap)))
    if _is_unmarked_capital(_spell_label(shape.label)):
        is_dropped |= _find_strips(stats, letter_idx)
    is_dropped[[0, letter_idx]] = False
    if not is_dropped.any():
        return False
    mean = shape.mean.copy()
    _take_out(mean, bitmap, is_dropped[labels])
    shape.mean = mean
    return True


def _mend_letter(shape: _Shape, is_fraktur: bool) -> bool:
    text = _spell_label(shape.label)
    piece_count = count_expected_pieces(text)
    bitmap = _extract_glyph_bitmap(shape)
    if piece_count is None or not bitmap.any():
        return False
    if is_fraktur and text == "-":
        piece_count = 2  # its hyphen is a double stroke
    mark_count, mark_foot = _find_marks(text)
    plain_text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    mean = shape.mean.copy()
    # what the prints show between a letter's parts: one drawn anew is all ink or paper, and shows nothing there
    shown = mean if shape.sharpened is None else np.maximum(mean, shape.sharpened)
    reachable = shape.own_area > 0 if shape.own_area is not None else np.ones(bitmap.shape, bool)
    has_loose_strokes = is_fraktur and text[:1].isupper()
    has_changed = _is_unmarked_capital(text) and _drop_strips(mean, bitmap)
    has_changed |= plain_text in OVERHANGING_LETTERS and _drop_neighbors_under_overhang(mean, bitmap)
    for max_dropped_area, min_darkness in (
            (MAX_NOISE_AREA_SQUARE_X_HEIGHTS * SQUARE_X_HEIGHT_PX, MIN_SPECK_JOIN_DARKNESS),
            (MAX_SPECK_AREA_SQUARE_X_HEIGHTS * SQUARE_X_HEIGHT_PX, MIN_JOIN_DARKNESS)):
        has_changed |= _drop_parts(mean, bitmap, piece_count, max_dropped_area, mark_count, mark_foot)
        while (not has_loose_strokes
               and _join_darkest_gap(mean, shown, bitmap, piece_count, reachable, mark_foot, min_darkness)):
            has_changed = True
    if not has_loose_strokes:
        max_dropped_area = MAX_LOOSE_PART_SHARE * np.count_nonzero(bitmap)
        has_changed |= _drop_parts(mean, bitmap, piece_count, max_dropped_area, mark_count, mark_foot)
    if not is_fraktur:
        bowl_range = BOWL_RANGES_X_HEIGHTS.get(plain_text, (-1.0, 2.0))
        while _close_bowl(mean, shown, bitmap, count_closed_holes(text), bowl_range):
            has_changed = True
    has_changed |= _fill_cracks(mean, bitmap, count_expected_holes(text))  # last: a stroke drawn in may leave some
    if has_changed:
        mean[(mean >= shape.level) & (bitmap == 0)] = 0  # else a neighbour's ink could pass for a part of it now
        shape.mean = mean
    return has_changed


def _count_faults(shape: _Shape) -> int:
    """How many pieces and holes a letter has too many or too few."""
    text = _spell_label(shape.label)
    expected_count = count_expected_pieces(text)
    if expected_count is None:
        return 0
    hole_count = len(_label_paper(_extract_glyph_bitmap(shape))[1])
    return (abs(_count_pieces(shape) - expected_count) + max(count_closed_holes(text) - hole_count, 0)
            + max(hole_count - count_expected_holes(text), 0))


def _count_pieces(shape: _Shape) -> int:
    return cv2.connectedComponents(_extract_glyph_bitmap(shape), connectivity=8)[0] - 1


def _spell_label(label: str) -> str:
    """The letters a shape shows; a letter's second shape shows the same."""
    return "".join(chr(ord(c) - ALTERNATE_CODE_POINT_OFFSET) if ord(c) >= ALTERNATE_CODE_POINT_OFFSET else c
                   for c in label.removesuffix(ALTERNATE_SUFFIX))


def _find_marks(text: str) -> tuple[int, int]:
    """How many pieces a letter has above itself, accents and dots, and the row above which they end; rows count from
    the top of the canvas. A letter without any has none, and row 0."""
    marks = [c for c in unicodedata.normalize("NFD", text) if unicodedata.combining(c) == COMBINING_CLASS_ABOVE]
    mark_count = sum(2 if mark in DOUBLE_MARKS else 1 for mark in marks) or sum(text.count(letter) for letter in "ij")
    if not mark_count:
        return 0, 0
    foot_x_heights = MARK_FOOT_X_HEIGHTS[text[:1].isupper()]
    return mark_count, int(compute_baseline_row() - foot_x_heights * CANVAS_XHEIGHT_PX)


def _is_unmarked_capital(text: str) -> bool:
    """Whether this is a capital without an accent or a cedilla, or a figure: each of one piece."""
    return (text.isupper() or text.isdigit()) and count_expected_pieces(text) == 1


def _drop_strips(mean: np.ndarray, bitmap: np.ndarray) -> bool:
    """Take what stands wholly above or below the letter out of the mean and the bitmap, if anything does."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=8)
    is_strip = _find_strips(stats, 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    if not is_strip.any():
        return False
    _take_out(mean, bitmap, is_strip[labels])
    return True


def _find_strips(stats: np.ndarray, letter_idx: int) -> np.ndarray:
    """Which of the parts, by OpenCV's statistics of them, stand wholly above or below the letter, and apart from it."""
    top, foot = stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT]
    min_gap = MIN_STRIP_GAP_X_HEIGHTS * CANVAS_XHEIGHT_PX
    is_strip = (foot <= top[letter_idx] - min_gap) | (top >= foot[letter_idx] + min_gap)
    is_strip[0] = False  # the paper
    return is_strip


def _drop_parts(mean: np.ndarray, bitmap: np.ndarray, piece_count: int, max_area: float, mark_count: int,
                mark_foot: int) -> bool:
    """Take the smallest parts beyond so many out of the mean and the bitmap, if they are no larger than this. The
    letter's marks, which end above the row `mark_foot`, are counted by themselves: specks may be larger than dots."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    is_mark = stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT] <= mark_foot
    by_area = np.argsort(areas)
    marks, bodies = by_area[is_mark[by_area]], by_area[~is_mark[by_area]]
    extra_idxs = [*marks[:max(len(marks) - mark_count, 0)], *bodies[:max(len(bodies) - piece_count + mark_count, 0)]]
    dropped_idxs = [i for i in extra_idxs if areas[i] <= max_area]
    if not dropped_idxs:
        return False
    _take_out(mean, bitmap, np.isin(labels, np.array(dropped_idxs) + 1))
    return True


def _drop_neighbors_under_overhang(mean: np.ndarray, bitmap: np.ndarray) -> bool:
    """Take out what stands loose beside the foot of a letter that hangs over its neighbours: their ink, which its
    prints have in common when the same few letters always follow it (the round ones after an "f"). Not for ligatures:
    the "i" of an "ffi" may stand loose there."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=8)
    letter_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    top_row = int(compute_baseline_row() - MAX_NEIGHBOR_TOP_X_HEIGHTS * CANVAS_XHEIGHT_PX)
    foot_columns = np.flatnonzero((labels[top_row:] == letter_idx).any(axis=0))
    if not len(foot_columns):
        return False
    left, top, width = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_WIDTH]
    is_neighbor = (top >= top_row) & ((left > foot_columns[-1]) | (left + width <= foot_columns[0]))
    is_neighbor[[0, letter_idx]] = False
    if not is_neighbor.any():
        return False
    _take_out(mean, bitmap, is_neighbor[labels])
    return True


def _take_out(mean: np.ndarray, bitmap: np.ndarray, is_dropped: np.ndarray) -> None:
    """Whiten these pixels, and in the mean the grey edge around them."""
    bitmap[is_dropped] = 0
    mean[(cv2.dilate(is_dropped.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (bitmap == 0)] = 0


def _join_darkest_gap(mean: np.ndarray, shown: np.ndarray, bitmap: np.ndarray, piece_count: int,
                      reachable: np.ndarray, mark_foot: int, min_darkness: float) -> bool:
    """Join the two parts with the darkest path between them, if there are too many parts and it is dark enough in what
    the prints show. Parts that end above the row `mark_foot` are accents, or dots, and are joined to nothing."""
    label_count, labels, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=8)
    if label_count - 1 <= piece_count:
        return False
    is_mark = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] <= mark_foot
    is_mark[0] = False
    reachable = reachable & ~is_mark[labels]
    paths = [_find_darkest_path(shown, labels, part_idx, reachable) for part_idx in range(1, label_count)
             if not is_mark[part_idx]]
    darkness, path = max(paths, key=lambda darkness_and_path: darkness_and_path[0], default=(0.0, []))
    if not path or darkness < min_darkness:
        return False
    _add_join(mean, shown, bitmap, labels, path)
    return True


def _close_bowl(mean: np.ndarray, shown: np.ndarray, bitmap: np.ndarray, hole_count: int,
                bowl_range: tuple[float, float]) -> bool:
    """Close the darkest gap in a bowl, if the letter has fewer holes than it always has. `shown`: what the prints show;
    `bowl_range`: the x-heights above the baseline between which its hole lies."""
    if len(_find_holes(bitmap)) >= hole_count:
        return False
    outside = _find_outside(bitmap)
    ink_distance = cv2.distanceTransform(1 - bitmap, cv2.DIST_L2, 5)
    bottom_row, top_row = (compute_baseline_row() - x_heights * CANVAS_XHEIGHT_PX for x_heights in bowl_range)
    for darkness in CLOSING_DARKNESS_STEPS:
        for hole in _find_holes(((shown >= darkness) | (bitmap > 0)).astype(np.uint8)):
            hole_rows = np.nonzero(hole.any(axis=1))[0]
            if not outside[hole].any() or hole_rows[0] < top_row or hole_rows[-1] > bottom_row:
                continue  # it is closed already, or no hole of this letter
            rim = (cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~hole
            ends = _find_opening_ends(rim, ink_distance, bitmap)
            reachable = ~hole & ((bitmap == 0) | (ends > 0))
            paths = [_find_darkest_path(shown, ends, end_idx, reachable) for end_idx in range(1, ends.max() + 1)]
            for _, path in sorted(paths, key=lambda darkness_and_path: -darkness_and_path[0]):
                closed_mean, closed_bitmap = mean.copy(), bitmap.copy()
                if path:
                    _add_join(closed_mean, shown, closed_bitmap, ends, path)
                    if len(_find_holes(closed_bitmap)) > len(_find_holes(bitmap)):
                        mean[:], bitmap[:] = closed_mean, closed_bitmap
                        return True
    return False


def _find_opening_ends(rim: np.ndarray, ink_distance: np.ndarray, bitmap: np.ndarray) -> np.ndarray:
    """The ink at the ends of the widest opening in the rim of a hole, each end with a number of its own."""
    max_distance = min(MAX_RIM_TO_INK_X_HEIGHTS * CANVAS_XHEIGHT_PX, float(ink_distance[rim].max()) / 2)
    _, openings = cv2.connectedComponents((rim & (ink_distance > max_distance)).astype(np.uint8), connectivity=8)
    opening = openings == openings.flat[np.argmax(ink_distance * rim)]
    beside = (cv2.dilate(opening.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & rim & ~opening
    end_count, rim_ends = cv2.connectedComponents(beside.astype(np.uint8), connectivity=8)
    ends = np.zeros(rim.shape, np.int32)
    reach = 2 * int(max_distance) + 3
    for end_idx in range(1, end_count):
        near_end = cv2.dilate((rim_ends == end_idx).astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
        ends[near_end & (bitmap > 0)] = end_idx
    return ends


def _add_join(mean: np.ndarray, shown: np.ndarray, bitmap: np.ndarray, labels: np.ndarray, path: list[Pixel]) -> None:
    """Draw a stroke along the path into the mean and the bitmap, as wide as the ink that the prints show there."""
    join = _draw_join(path, _measure_join_width(shown, labels, path), mean.shape)
    np.maximum(mean, join, out=mean)
    bitmap[join >= 0.5] = 1
    for row, column in path:
        bitmap[row, column] = 1  # joined for certain, however fine it is
        mean[row, column] = 1


def _find_darkest_path(mean: np.ndarray, labels: np.ndarray, part_idx: int, reachable: np.ndarray
                       ) -> tuple[float, list[Pixel]]:
    """The way from this part to another whose palest pixel is darkest, and that pixel's darkness; no path if it is
    paler than MIN_JOIN_DARKNESS or too long."""
    height, width = labels.shape
    part = labels == part_idx
    rim = (cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~part
    queue: list[tuple[float, int, Pixel, Pixel | None]] = [
        (-float(mean[row, column]), 1, (row, column), None) for row, column in np.argwhere(rim).tolist()]
    heapq.heapify(queue)
    came_from: dict[Pixel, Pixel | None] = {}
    while queue:
        negative_darkness, length, pixel, previous = heapq.heappop(queue)
        if -negative_darkness < MIN_JOIN_DARKNESS:
            break
        if pixel in came_from:
            continue
        came_from[pixel] = previous
        if labels[pixel]:
            path = [pixel]
            while (previous := came_from[path[-1]]) is not None:
                path.append(previous)
            is_short = length <= MAX_JOIN_LENGTH_X_HEIGHTS * CANVAS_XHEIGHT_PX
            return (-negative_darkness, path) if is_short else (0.0, [])
        for row in range(max(pixel[0] - 1, 0), min(pixel[0] + 2, height)):
            for column in range(max(pixel[1] - 1, 0), min(pixel[1] + 2, width)):
                if (row, column) not in came_from and labels[row, column] != part_idx and reachable[row, column]:
                    darkness = 1.0 if labels[row, column] else float(mean[row, column])
                    heapq.heappush(queue, (max(negative_darkness, -darkness), length + 1, (row, column), pixel))
    return 0.0, []


def _measure_join_width(mean: np.ndarray, labels: np.ndarray, path: list[Pixel]) -> float:
    """How wide a black stroke along the path holds the ink that the mean shows across it, in canvas pixels."""
    points = np.array(path, np.float32)
    ahead, behind = points[np.minimum(np.arange(len(points)) + 2, len(points) - 1)], points[
        np.maximum(np.arange(len(points)) - 2, 0)]
    widths = []
    reach = int(JOIN_PROFILE_REACH_X_HEIGHTS * CANVAS_XHEIGHT_PX)
    for (row, column), (row_step, column_step) in zip(path, ahead - behind):
        if labels[row, column]:
            continue
        step_length = float(np.hypot(row_step, column_step)) or 1.0
        width = float(mean[row, column])
        for side in (-1, 1):
            last_darkness = float(mean[row, column])
            for distance in range(1, reach + 1):
                y = int(round(row + side * distance * column_step / step_length))
                x = int(round(column - side * distance * row_step / step_length))
                if not (0 <= y < mean.shape[0] and 0 <= x < mean.shape[1]) or mean[y, x] > last_darkness + 0.02:
                    break  # from there on it is another stroke's ink
                last_darkness = float(mean[y, x])
                width += last_darkness
        widths.append(width)
    low, high = JOIN_WIDTH_RANGE_X_HEIGHTS
    return float(np.clip(np.median(widths) if widths else 0, low * CANVAS_XHEIGHT_PX, high * CANVAS_XHEIGHT_PX))


def _draw_join(path: list[Pixel], width: float, shape: tuple[int, int]) -> np.ndarray:
    """The darkness of a black stroke of this width along the path, smoothed, on a canvas of this shape."""
    points = np.array(path, np.float32)[:, ::-1]  # as x and y
    if len(points) > 4:
        padded = np.vstack([points[:1], points[:1], points, points[-1:], points[-1:]])
        points = np.stack([np.convolve(padded[:, axis], np.full(5, 0.2), "valid") for axis in (0, 1)], axis=1)
    drawing = np.zeros((shape[0] * DRAWING_ENLARGEMENT, shape[1] * DRAWING_ENLARGEMENT), np.uint8)
    corners = np.rint((points + 0.5) * DRAWING_ENLARGEMENT).astype(np.int32)
    cv2.polylines(drawing, [corners.reshape(-1, 1, 2)], False, 255, max(int(round(width * DRAWING_ENLARGEMENT)), 1))
    return cv2.resize(drawing, shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _fill_cracks(mean: np.ndarray, bitmap: np.ndarray, hole_count: int) -> bool:
    """Fill the smallest holes beyond so many, if they are small."""
    labels, areas = _label_paper(bitmap)
    hole_idxs = sorted(areas, key=lambda i: areas[i])
    cracks = [i for i in hole_idxs[:max(len(hole_idxs) - hole_count, 0)]
              if areas[i] <= MAX_CRACK_AREA_SQUARE_X_HEIGHTS * SQUARE_X_HEIGHT_PX]
    if not cracks:
        return False
    is_crack = np.isin(labels, cracks)
    bitmap[is_crack] = 1
    mean[is_crack] = 1
    return True


def _find_holes(bitmap: np.ndarray) -> list[np.ndarray]:
    """Where a letter's holes are, but for cracks."""
    labels, areas = _label_paper(bitmap)
    return [labels == i for i, area in areas.items() if area >= MIN_HOLE_AREA_SQUARE_X_HEIGHTS * SQUARE_X_HEIGHT_PX]


def _find_outside(bitmap: np.ndarray) -> np.ndarray:
    labels, areas = _label_paper(bitmap)
    return (bitmap == 0) & ~np.isin(labels, list(areas))


def _label_paper(bitmap: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Which hole each pixel of paper lies in, and the holes' areas; the paper around the letter is none of them."""
    paper = cv2.copyMakeBorder(1 - bitmap, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    areas = {i: int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, len(stats)) if i != labels[0, 0]}
    return labels[1:-1, 1:-1], areas
