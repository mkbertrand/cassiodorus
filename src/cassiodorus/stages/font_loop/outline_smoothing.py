"""Bumps that a letter's prints do not agree on, taken out of its outline.

The outline of a letter's average print still has bumps: of a letter printed a few times, the wear and the uneven ink of
those prints. A typeface may also have an uneven outline of its own, as those cut by hand or drawn to look so, and that
must stay. The prints tell the two apart. What the typeface has is in every print; what a print has from its ink is in
that one only, and makes the darkness there differ from print to print. From how much it differs follows how far off the
edge of the average may be (its standard error, estimate_edge_errors). Of a letter with few prints, the font's other
letters say how far a print's edge usually strays.

So the outline is smoothed: every point is set on the curve that fits the outline around it best, corners left as they
are. What this takes away is then given back in part: all of it where it is far larger than the error of the edge, none
of it where it is as small. On simulated books this brings the letters of clean typefaces nearer to the true ones, and
leaves those of an uneven one (IM Fell) as near as they were; smoothing all alike took them farther away."""

from __future__ import annotations

import functools

import cv2
import numpy as np

Contour = list[tuple]  # its commands with their points: ("M", p), ("L", p), ("C", p, p, p)

POINT_STEP_UPM = 4.0  # font units (thousandths of the em) between the points that stand for an outline
POINTS_PER_CURVE = 12  # points a curve is drawn with before they are spread evenly
SMOOTHED_LENGTH_UPM = 240.0  # length of outline around a point that says where it belongs...
MAX_SMOOTHED_CONTOUR_SHARE = 1 / 3  # ...at most this share of the contour: small rounds would lose their shape
MIN_CONTOUR_LENGTH_UPM = 160.0  # shorter contours are left as they are
MIN_POINTS_FOR_FIT = 7  # points that a place on the outline is worked out from, at least
CORNER_ARM_POINTS, MIN_CORNER_TURN_DEG = 3, 38.0  # points to either side of a corner, and by how much it turns there
MIN_PRINTS_FOR_USUAL_SPREAD = 8  # prints of a letter whose edges tell how far the font's prints usually stray...
USUAL_SPREAD_PRINTS = 4  # ...which counts for as much as this many prints of a letter's own
EDGE_DARKNESS_RANGE = 0.3, 0.7  # darkness of an average's edge, as shares of its darkest pixel's
KEPT_UNEVENNESS_TO_ERROR = 0.5  # an unevenness that is this many times the edge's error, or smaller, is taken out
ERROR_REACH_POINTS = 4  # points to either side over which the edge's error is averaged
MAX_EDGE_ERROR_UPM = 40.0  # font units: an error above it says that there is no edge
MAX_CURVE_DEVIATION_UPM = 0.5  # font units that the written curves may stand off the points


def estimate_edge_errors(means: dict[str, np.ndarray], mean_squares: dict[str, np.ndarray],
                         print_counts: dict[str, int]) -> dict[str, np.ndarray]:
    """How far, in pixels, the edge of each average of a font's prints may be off, pixel by pixel. mean_squares: the
    averages of the prints' squared darkness."""
    spreads = {key: _measure_edge_spread(mean, mean_squares[key], print_counts[key]) for key, mean in means.items()}
    usual_spreads = []
    for key, mean in means.items():
        lightest, darkest = (share * mean.max() for share in EDGE_DARKNESS_RANGE)
        is_edge = (mean >= lightest) & (mean <= darkest)
        if print_counts[key] >= MIN_PRINTS_FOR_USUAL_SPREAD and is_edge.any():
            usual_spreads.append(float(np.median(spreads[key][is_edge])))
    usual_variance = float(np.median(usual_spreads)) ** 2 if usual_spreads else 0.0
    errors = {}
    for key, spread in spreads.items():
        own_prints = print_counts[key] - 1  # the first one says nothing about the spread
        usual_prints = USUAL_SPREAD_PRINTS if usual_spreads else 0
        variance = ((own_prints * spread ** 2 + usual_prints * usual_variance)
                    / max(own_prints + usual_prints, 1))
        errors[key] = np.sqrt(variance / print_counts[key]).astype(np.float32)
    return errors


def smooth_contour(contour: Contour, measure_errors) -> Contour:
    """The contour without the unevenness that its edge's error explains. measure_errors: the error, in font units, at
    each of an array of points."""
    points = _spread_points(contour)
    if len(points) * POINT_STEP_UPM < MIN_CONTOUR_LENGTH_UPM:
        return contour
    corners = _find_corners(points)
    half_window = int(min(SMOOTHED_LENGTH_UPM / POINT_STEP_UPM, MAX_SMOOTHED_CONTOUR_SHARE * len(points)) / 2)
    smoothed = _fit_points(points, corners, half_window)
    taken = points - smoothed
    kept_shares = _measure_kept_shares(_measure_across(points, taken), measure_errors(points), half_window)
    return _draw_curves(smoothed + kept_shares[:, None] * taken, corners)


def _measure_edge_spread(mean: np.ndarray, mean_square: np.ndarray, print_count: int) -> np.ndarray:
    """How far, in pixels, one print's edge usually lies from the average's: how much the darkness differs from print to
    print, over its slope."""
    variance = np.maximum(mean_square - mean.astype(np.float64) ** 2, 0) * print_count / max(print_count - 1, 1)
    slope_y, slope_x = np.gradient(cv2.GaussianBlur(mean, (0, 0), 1.0))
    return (np.sqrt(variance) / np.maximum(np.hypot(slope_x, slope_y), 1e-3)).astype(np.float32)


def _spread_points(contour: Contour) -> np.ndarray:
    """Points at even distances along the closed contour."""
    drawn = [np.array([contour[0][1]], float)]
    t = np.linspace(0, 1, POINTS_PER_CURVE + 1)[1:, None]
    for command, *command_points in contour[1:]:
        start, ends = drawn[-1][-1], [np.array(p, float) for p in command_points]
        drawn.append((1 - t) * start + t * ends[0] if command == "L" else
                     (1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * ends[0] + 3 * (1 - t) * t ** 2 * ends[1]
                     + t ** 3 * ends[2])
    closed = np.vstack([*drawn, drawn[0]])
    lengths = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))))
    point_count = max(int(lengths[-1] / POINT_STEP_UPM), 2 * CORNER_ARM_POINTS + 1)
    places = np.arange(point_count) * lengths[-1] / point_count
    return np.stack([np.interp(places, lengths, closed[:, axis]) for axis in (0, 1)], axis=1)


def _find_corners(points: np.ndarray) -> np.ndarray:
    """The points where the contour turns sharply, one for each turn."""
    before = points - np.roll(points, CORNER_ARM_POINTS, 0)
    after = np.roll(points, -CORNER_ARM_POINTS, 0) - points
    turns = np.degrees(np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
                                         (before * after).sum(axis=1))))
    sharpest_nearby = np.max([np.roll(turns, i) for i in range(-CORNER_ARM_POINTS, CORNER_ARM_POINTS + 1)], axis=0)
    return np.flatnonzero((turns > MIN_CORNER_TURN_DEG) & (turns >= sharpest_nearby))


def _split_at_corners(corners: np.ndarray, point_count: int) -> list[tuple[int, int]]:
    """The first and last point of each stretch between two corners; the last may lie past the contour's start."""
    return [(int(first), int(last) if last > first else int(last) + point_count)
            for first, last in zip(corners, np.roll(corners, -1))]


def _fit_points(points: np.ndarray, corners: np.ndarray, half_window: int) -> np.ndarray:
    """Each point where a cubic puts it that is fitted to the contour around it, as far as the next corner."""
    point_count = len(points)
    if not len(corners):
        weights = _compute_fit_weights(half_window, half_window, half_window)
        nearby = np.stack([np.roll(points, -i, 0) for i in range(-half_window, half_window + 1)])
        return np.tensordot(weights, nearby, axes=1)
    fitted = points.copy()
    for first, last in _split_at_corners(corners, point_count):
        stretch = points[np.arange(first, last + 1) % point_count]
        for i in range(1, last - first):
            before, after = min(i, half_window), min(last - first - i, half_window)
            if before + after + 1 >= MIN_POINTS_FOR_FIT:
                fitted[(first + i) % point_count] = (_compute_fit_weights(before, after, half_window)
                                                     @ stretch[i - before:i + after + 1])
    return fitted


@functools.lru_cache(maxsize=4096)
def _compute_fit_weights(before: int, after: int, half_window: int) -> np.ndarray:
    """What each point from so many before to so many after counts for where the fitted cubic puts the point itself:
    the nearer ones count more in the fit."""
    offsets = np.arange(-before, after + 1) / max(half_window, 1)
    nearness = np.maximum(1 - np.abs(offsets) ** 3, 0.02) ** 1.5
    powers = np.stack([offsets ** n for n in range(4)], axis=1)
    return np.linalg.pinv(powers * nearness[:, None])[0] * nearness


def _measure_across(points: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """How far each move goes across the contour."""
    along = np.roll(points, -2, 0) - np.roll(points, 2, 0)
    along /= np.maximum(np.hypot(*along.T), 1e-6)[:, None]
    return moves[:, 0] * along[:, 1] - moves[:, 1] * along[:, 0]


def _measure_kept_shares(unevenness: np.ndarray, errors: np.ndarray, half_window: int) -> np.ndarray:
    """What share of the unevenness at each point is the typeface's own: 0 where the edge's error explains it."""
    reach = max(half_window // 2, 2)
    edge_variances = _average_nearby(np.minimum(errors, MAX_EDGE_ERROR_UPM) ** 2, ERROR_REACH_POINTS)
    explained = KEPT_UNEVENNESS_TO_ERROR ** 2 * _average_nearby(edge_variances, reach)
    shares = 1 - explained / np.maximum(_average_nearby(unevenness ** 2, reach), 1e-6)
    return _average_nearby(np.clip(shares, 0, 1), 2)


def _average_nearby(values: np.ndarray, reach: int) -> np.ndarray:
    """Means over the points up to reach away along the closed contour, the nearer ones counting more."""
    weights = np.hanning(2 * reach + 3)[1:-1]
    padded = np.take(values, np.arange(-reach, len(values) + reach), mode="wrap")
    return np.convolve(padded, weights / weights.sum(), "valid")


def _draw_curves(points: np.ndarray, corners: np.ndarray) -> Contour:
    """The closed contour through the points as cubic curves, as few as stay close to them."""
    point_count = len(points)
    if len(corners):
        stretches = _split_at_corners(corners, point_count)
    else:  # any two points opposite each other will do
        stretches = [(0, point_count // 2), (point_count // 2, point_count)]
    contour: Contour = [("M", tuple(points[stretches[0][0]].tolist()))]
    for first, last in stretches:
        stretch = points[np.arange(first, last + 1) % point_count]
        directions = np.gradient(stretch, axis=0)
        if not len(corners):  # the contour runs on smoothly past both ends
            around = points[np.arange(first - 1, last + 2) % point_count]
            directions = (around[2:] - around[:-2]) / 2
        directions /= np.maximum(np.hypot(*directions.T), 1e-6)[:, None]
        contour += _fit_curves(stretch, directions)
    return contour


def _fit_curves(points: np.ndarray, directions: np.ndarray) -> list[tuple]:
    """Cubic curves through the first and last point, in the directions the points run there; halved where one curve
    would stand too far off them."""
    lengths = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))))
    t = lengths / max(lengths[-1], 1e-6)
    start_part, end_part = 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2
    ends_only = (((1 - t) ** 3 + start_part)[:, None] * points[0] + (end_part + t ** 3)[:, None] * points[-1])
    arms = np.stack([start_part[:, None] * directions[0], -end_part[:, None] * directions[-1]], axis=-1)
    arm_lengths = np.linalg.lstsq(arms.reshape(-1, 2), (points - ends_only).reshape(-1), rcond=None)[0]
    arm_lengths = np.clip(arm_lengths, 0.05 * lengths[-1], 0.7 * lengths[-1])
    if len(points) > 3 and np.hypot(*(ends_only + arms @ arm_lengths - points).T).max() > MAX_CURVE_DEVIATION_UPM:
        middle = len(points) // 2
        return (_fit_curves(points[:middle + 1], directions[:middle + 1])
                + _fit_curves(points[middle:], directions[middle:]))
    return [("C", tuple((points[0] + arm_lengths[0] * directions[0]).tolist()),
             tuple((points[-1] - arm_lengths[1] * directions[-1]).tolist()), tuple(points[-1].tolist()))]
