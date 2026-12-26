"""Straight strokes drawn straight.

A letter averaged from few or worn prints has wavy stems, though the type founder cut them with straight edges. In the
letters made of straight strokes alone, every long run of the outline that stays close to one line becomes that line,
and two lines that meet become a sharp corner. In an upright font a run that is nearly upright or level is made exactly
so, and the flat ends of strokes with it. The rest of the outline, its curves and serifs, stays as it was traced. The
rules are in docs/fonts.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from fontTools.misc.bezierTools import splitCubicAtT

from .letter_evening import Contours, _mark_body_contours, _strip_accents

STRAIGHT_LETTERS = frozenset("AEFHIKLMNTVWXYZilkvwxyz1")  # made of straight strokes alone, but for their serifs
SAMPLE_STEP_UPM = 3.0  # distance between the points an outline is measured at
SAMPLES_PER_CURVE = 16  # points a curve is measured at before they are spaced evenly
MIN_STROKE_LENGTH_UPM = 110.0  # length from which a straight run is a stroke's edge...
MAX_STROKE_DEVIATION_UPM = 4.5  # ...and how far from its line it may stray
MAX_JOINED_DEVIATION_UPM = 7.0  # the same for two runs with a small step between them, which are one edge...
MAX_JOINED_GAP_UPM = 45.0  # ...where they are this close to each other...
MAX_JOINED_TURN_DEG = 1.5  # ...and go the same way but for this many degrees: an edge that turns farther is bent
MAX_END_DEVIATION_UPM = 0.7  # how far from its line a run may end: beyond, the outline goes on as it was traced...
MAX_TRIMMED_SHARE = 0.2  # ...though a line keeps all but this share of its run at each end
MAX_BOW_UPM = 2.2  # how far a run may bend to one side in its middle: more is a curve
MIN_FLAT_END_LENGTH_UPM = 48.0  # length from which a level run is the flat end of a stroke
MAX_UPRIGHT_DEVIATION_DEG = 3.2  # degrees off upright that a run of an upright font is set upright from
MAX_LEVEL_DEVIATION_DEG = 4.0  # degrees off level that it is set level from
CORNER_REACH_UPM = 15.0  # distance along the outline over which its direction is taken before and after a corner
MIN_CORNER_TURN_DEG = 42.0  # degrees an outline turns by at a corner
MAX_CORNER_GAP_UPM = 15.0  # outline between two lines, at most, that is left out where they meet in a corner...
MAX_CORNER_MOVE_UPM = 14.0  # ...and how far from the traced one that corner may lie
MIN_CORNER_SINE = 0.25  # sine of the angle between two lines, at least, for them to meet in a corner


def straighten_strokes(letters: dict[str, Contours], is_upright: bool) -> dict[str, Contours]:
    """The outlines of one font's letters, in font units, with straight strokes made straight. Accents and dots, and
    letters with curved strokes, are left as they are."""
    straightened = dict(letters)
    for key, contours in letters.items():
        if _strip_accents(key) not in STRAIGHT_LETTERS or any(len(c) < 2 for c in contours):
            continue
        outlines = [_Outline(contour) for contour in contours]
        body_flags = _mark_body_contours([outline.points for outline in outlines])
        straightened[key] = [outline.draw_with_lines(_find_lines(outline, is_upright)) if is_body else contour
                             for contour, outline, is_body in zip(contours, outlines, body_flags)]
    return straightened


@dataclass
class _Line:
    """A straight run of an outline."""

    first: int  # its first and last point: the last may count on past the outline's end
    last: int
    middle: np.ndarray  # a point of the line...
    direction: np.ndarray  # ...and where it goes, of length 1

    def project(self, point: np.ndarray) -> np.ndarray:
        return self.middle + ((point - self.middle) @ self.direction) * self.direction


class _Outline:
    """A closed contour with evenly spaced points, each of which knows its place on the contour's segments."""

    def __init__(self, contour: list[tuple]):
        self.start = contour[0]
        self.segments = _split_into_segments(contour)
        samples = np.vstack([_sample_segment(segment) for segment in self.segments] + [self.segments[0][:1]])
        places = np.arange(len(samples)) / SAMPLES_PER_CURVE
        lengths = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(samples, axis=0).T))])
        self.point_count = max(int(lengths[-1] / SAMPLE_STEP_UPM), 12)
        wanted = np.arange(self.point_count) * lengths[-1] / self.point_count
        self.points = np.stack([np.interp(wanted, lengths, samples[:, axis]) for axis in (0, 1)], axis=1)
        self.places = np.interp(wanted, lengths, places)  # segment index, and how far along that segment
        for segment_idx, segment in enumerate(self.segments):  # the point nearest to where segments meet is moved there
            nearest = round(lengths[segment_idx * SAMPLES_PER_CURVE] / lengths[-1] * self.point_count)
            if nearest < self.point_count:
                self.points[nearest], self.places[nearest] = segment[0], segment_idx

    def draw_with_lines(self, lines: list[_Line]) -> list[tuple]:
        """The contour with these runs of it, in order, replaced by lines."""
        if not lines:
            return [self.start, *(_to_command(segment) for segment in self.segments)]
        ends = [[line.project(self.points[i % self.point_count]) for i in (line.first, line.last)] for line in lines]
        is_corner = []
        for i, line in enumerate(lines):
            following = (i + 1) % len(lines)
            corner = self._find_corner(line, lines[following]) if len(lines) > 1 else None
            is_corner.append(corner is not None)
            if corner is not None:
                ends[i][1] = ends[following][0] = corner
        contour = [("M", _to_point(ends[0][0]))]
        for i, line in enumerate(lines):
            contour.append(("L", _to_point(ends[i][1])))
            following = (i + 1) % len(lines)
            if is_corner[i]:
                continue
            if (lines[following].first - line.last) % self.point_count == 0:
                contour.append(("L", _to_point(ends[following][0])))
            else:
                between = self._cut_out(line.last, lines[following].first)
                between[0][:2] += ends[i][1] - between[0][0]
                between[-1][-2:] += ends[following][0] - between[-1][-1]
                contour += [_to_command(segment) for segment in between]
        return contour

    def _find_corner(self, line: _Line, following: _Line) -> np.ndarray | None:
        """Where two lines meet, if they do so close to where the outline goes from one to the other."""
        gap = (following.first - line.last) % self.point_count
        sine = line.direction[0] * following.direction[1] - line.direction[1] * following.direction[0]
        if gap * SAMPLE_STEP_UPM > MAX_CORNER_GAP_UPM or abs(sine) < MIN_CORNER_SINE:
            return None
        between = following.middle - line.middle
        distance = (between[0] * following.direction[1] - between[1] * following.direction[0]) / sine
        corner = line.middle + distance * line.direction
        traced_ends = self.points[[line.last % self.point_count, following.first % self.point_count]]
        return corner if np.hypot(*(traced_ends - corner).T).min() <= MAX_CORNER_MOVE_UPM else None

    def _cut_out(self, first: int, last: int) -> list[np.ndarray]:
        """The segments between two points, the first and last cut there."""
        start, end = self.places[first % self.point_count], self.places[last % self.point_count]
        segment_count = len(self.segments)
        if end <= start:
            end += segment_count
        pieces = []
        for segment_idx in range(int(start), int(np.ceil(end))):
            low, high = max(start - segment_idx, 0.0), min(end - segment_idx, 1.0)
            if high > low:
                pieces.append(_cut_segment(self.segments[segment_idx % segment_count], low, high))
        return pieces


def _find_lines(outline: _Outline, is_upright: bool) -> list[_Line]:
    """The outline's straight runs, in order: strokes' edges and, in an upright font, their flat ends."""
    corners = _find_corners(outline.points)
    is_taken = np.zeros(outline.point_count, bool)
    lines = _join_broken_lines(outline, _find_runs(outline, corners, is_taken, MIN_STROKE_LENGTH_UPM))
    if is_upright:
        for line in lines:
            line.direction = _set_upright_or_level(line.direction)
            is_taken[np.arange(line.first, line.last + 1) % outline.point_count] = True
        flat_ends = _find_runs(outline, corners, is_taken, MIN_FLAT_END_LENGTH_UPM)
        for line in flat_ends:
            line.direction = _set_upright_or_level(line.direction)
        lines += [line for line in flat_ends if line.direction[1] == 0]
    for line in lines:
        _place_ends(outline, corners, line)
    return sorted(lines, key=lambda line: line.first)


def _find_runs(outline: _Outline, corners: np.ndarray, is_taken: np.ndarray, min_length: float) -> list[_Line]:
    """The longest straight runs of at least this length, none across a corner or over points already taken, which
    theirs then are."""
    count, min_steps = outline.point_count, int(min_length / SAMPLE_STEP_UPM)
    points = np.vstack([outline.points, outline.points])
    is_barrier = np.zeros(count, bool)
    is_barrier[corners] = True
    is_barrier = np.tile(is_barrier | is_taken, 2)
    runs = []
    for first in range(0, count, 3):
        barriers = np.flatnonzero(is_barrier[first + 1:first + count])
        furthest = first + 1 + int(barriers[0]) if len(barriers) else first + count - 1
        last = first + min_steps
        if last > furthest or is_taken[first]:
            continue
        if _fit_line(points[first:furthest + 1]) is not None:  # one wave alone may bend, where many are straight
            last = furthest
        elif _fit_line(points[first:last + 1]) is None:
            continue
        while last < furthest:  # halve the way to the furthest point for as long as the run stays straight
            tried = (last + furthest + 1) // 2
            if _fit_line(points[first:tried + 1]) is None:
                furthest = tried - 1
            else:
                last = tried
        runs.append((first, last))
    lines = []
    for first, last in sorted(runs, key=lambda run: run[0] - run[1]):
        is_free = ~is_taken[np.arange(first, last + 1) % count]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], is_free.astype(int), [0]])))
        if not len(edges):
            continue
        longest = 2 * int(np.argmax(edges[1::2] - edges[::2]))
        first, last = first + int(edges[longest]), first + int(edges[longest + 1]) - 1
        fitted = _fit_line(points[first:last + 1]) if last - first >= min_steps else None
        if fitted is not None:
            is_taken[np.arange(first, last + 1) % count] = True
            lines.append(_Line(first % count, first % count + last - first, *fitted))
    return sorted(lines, key=lambda line: line.first)


def _join_broken_lines(outline: _Outline, lines: list[_Line]) -> list[_Line]:
    """The lines with those that are one edge with a small step in it made one."""
    points, count = np.vstack([outline.points] * 3), outline.point_count
    line_idx = 0
    while len(lines) > 1 and line_idx < len(lines):
        line, following = lines[line_idx], lines[(line_idx + 1) % len(lines)]
        gap = (following.first - line.last) % count
        last = line.last + gap + following.last - following.first
        joined = None
        if (gap * SAMPLE_STEP_UPM <= MAX_JOINED_GAP_UPM and last - line.first < count
                and line.direction @ following.direction > np.cos(np.radians(MAX_JOINED_TURN_DEG))):
            joined = _fit_line(points[line.first:last + 1], MAX_JOINED_DEVIATION_UPM, max_bow=np.inf)
        if joined is None:
            line_idx += 1
        else:
            lines[line_idx] = _Line(line.first, last, *joined)
            lines.remove(following)
    return lines


def _place_ends(outline: _Outline, corners: np.ndarray, line: _Line) -> None:
    """Have the line begin and end in the corner beside its run, or else where the traced outline meets it, so that
    there is no step between the two."""
    count, reach = outline.point_count, int(MAX_CORNER_GAP_UPM / SAMPLE_STEP_UPM)
    points = outline.points[np.arange(line.first, line.last + 1) % count]
    offsets = np.abs((points - line.middle) @ np.array([-line.direction[1], line.direction[0]]))
    on_line = np.flatnonzero(offsets <= MAX_END_DEVIATION_UPM)
    max_trimmed = int(MAX_TRIMMED_SHARE * len(points))
    steps_before = [step for step in (line.first - corners) % count if step <= reach]
    steps_after = [step for step in (corners - line.last) % count if step <= reach]
    first, last = line.first, line.last
    if steps_before:
        line.first -= int(min(steps_before))
    elif len(on_line):
        line.first += min(int(on_line[0]), max_trimmed)
    if steps_after:
        line.last += int(min(steps_after))
    elif len(on_line):
        line.last = max(first + int(on_line[-1]), last - max_trimmed)


def _fit_line(points: np.ndarray, max_deviation: float = MAX_STROKE_DEVIATION_UPM, max_bow: float = MAX_BOW_UPM
              ) -> tuple[np.ndarray, np.ndarray] | None:
    """The middle and direction of the line these points lie on; None where they stray from it or bend."""
    middle, chord = points.mean(axis=0), points[-1] - points[0]
    x, y = (points - middle).T
    angle = 0.5 * np.arctan2(2 * (x @ y), x @ x - y @ y)  # of the direction in which the points spread most
    direction = np.array([np.cos(angle), np.sin(angle)])
    direction = direction if direction @ chord > 0 else -direction
    along, aside = x * direction[0] + y * direction[1], y * direction[0] - x * direction[1]
    if np.abs(aside).max() > max_deviation:
        return None
    bend = (along / np.ptp(along)) ** 2
    bend -= bend.mean()
    bow = (bend @ aside) / (bend @ bend) / 4  # how far their middle lies off a line through their ends
    return (middle, direction) if abs(bow) <= max_bow else None


def _find_corners(points: np.ndarray) -> np.ndarray:
    """The points at which the outline turns sharply: of several next to each other, the sharpest."""
    reach = int(CORNER_REACH_UPM / SAMPLE_STEP_UPM)
    before, after = points - np.roll(points, reach, axis=0), np.roll(points, -reach, axis=0) - points
    turns = np.degrees(np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0],
                                         (before * after).sum(axis=1))))
    neighborhood = np.stack([np.roll(turns, shift) for shift in range(-reach, reach + 1)])
    return np.flatnonzero((turns >= MIN_CORNER_TURN_DEG) & (turns >= neighborhood.max(axis=0)))


def _set_upright_or_level(direction: np.ndarray) -> np.ndarray:
    """The direction, made exactly upright or level where it nearly is."""
    if abs(direction[0]) <= np.sin(np.radians(MAX_UPRIGHT_DEVIATION_DEG)):
        return np.array([0.0, np.sign(direction[1])])
    if abs(direction[1]) <= np.sin(np.radians(MAX_LEVEL_DEVIATION_DEG)):
        return np.array([np.sign(direction[0]), 0.0])
    return direction


def _split_into_segments(contour: list[tuple]) -> list[np.ndarray]:
    """A contour's lines and curves, each with the point it starts from; the last one ends where the first starts."""
    segments, point = [], contour[0][1]
    for _, *points in contour[1:]:
        segments.append(np.array([point, *points], float))
        point = points[-1]
    if np.hypot(*np.subtract(point, contour[0][1])) > 1e-6:
        segments.append(np.array([point, contour[0][1]], float))
    return segments


def _sample_segment(segment: np.ndarray) -> np.ndarray:
    """Points along a line or curve, without its last one."""
    t = np.arange(SAMPLES_PER_CURVE)[:, None] / SAMPLES_PER_CURVE
    if len(segment) == 2:
        return (1 - t) * segment[0] + t * segment[1]
    return ((1 - t) ** 3 * segment[0] + 3 * (1 - t) ** 2 * t * segment[1] + 3 * (1 - t) * t ** 2 * segment[2]
            + t ** 3 * segment[3])


def _cut_segment(segment: np.ndarray, low: float, high: float) -> np.ndarray:
    """The part of a line or curve between two shares of its way."""
    if len(segment) == 2:
        return np.array([segment[0] + share * (segment[1] - segment[0]) for share in (low, high)])
    shares = [share for share in (low, high) if 0 < share < 1]
    pieces = splitCubicAtT(*map(tuple, segment), *shares) if shares else [segment]
    return np.array(pieces[1 if low > 0 else 0], float)


def _to_command(segment: np.ndarray) -> tuple:
    return ("L" if len(segment) == 2 else "C", *(_to_point(point) for point in segment[1:]))


def _to_point(point: np.ndarray) -> tuple[float, float]:
    return float(point[0]), float(point[1])
