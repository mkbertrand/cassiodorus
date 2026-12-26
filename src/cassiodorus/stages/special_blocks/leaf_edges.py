"""Edges of leaves in the scan: no decoration, though they look like upright rules.

The scan shows the edge of the page or of the leaves below it, the fold in the gutter, or the scanner's bed. The black-
and-white page keeps narrow upright strips of them, whole or in pieces, beyond all text. On 243 of 2,000 pages of the
training books such a strip was kept as decoration. Printed there are only the sides of a frame around the page: lines
lead away from their ends, the other side has one too, or the rest of the frame stands right beside them. A stroke that
a reader drew beside a passage stays: it is short, and nearer to the text than to the scan's edge.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import Box
from .ornaments import Decoration

MAX_EDGE_BAND_SHARE = 0.08  # share of the page's width, at each side, that such a strip reaches into
MAX_EDGE_WIDTH_SHARE = 0.025  # share of the page's width that it is wide...
MIN_EDGE_HEIGHT_TO_WIDTH_RATIO = 5.0  # ...and times that it is as high as wide...
MIN_EDGE_HEIGHT_LINE_HEIGHTS = 3.0  # ...and at least this high: a letter or a sign in the margin is not
# ...and nearer to the scan's edge than to the text, or this near to it by the page's width, or as long as this share of
# the page's height: a stroke that a reader drew beside a passage is neither
MAX_DISTANCE_TO_SCAN_EDGE_SHARE, MIN_LONG_STRIP_HEIGHT_SHARE = 0.03, 0.5
MAX_OFFSET_FROM_EDGE_LINE_HEIGHTS = 1.0  # smaller pieces this near a strip from side to side are crumbs of it
MAX_FRAME_CORNER_GAP_LINE_HEIGHTS = 3.0  # a frame's level line begins this near its side: ornaments stand in corners
MIN_FRAME_SIDE_OVERLAP_SHARE = 0.7  # share of the longer one's height over which two sides of a frame stand level
# a line this near to the side of a piece that covers this share of the page's width and height broke off a frame
MAX_DISTANCE_TO_FRAME_LINE_HEIGHTS, MIN_FRAME_SIZE_SHARE = 1.0, 0.5
MIN_EDGE_INK_SHARE = 0.5  # a rule or an ornament with this share of its ink in such strips is one


def part_leaf_edges(decoration: Decoration, text_boxes: list[Box], line_height: float) -> tuple[Decoration, np.ndarray]:
    """The decoration without the edges of leaves, and where their ink is (bool, page-sized).

    text_boxes: the lines of text on the page."""
    edge_ink = find_leaf_edges(decoration.mask, [r for r in decoration.rules if r.w > r.h], text_boxes, line_height)
    if not edge_ink.any():
        return decoration, edge_ink

    def is_printed(box: Box) -> bool:
        area = slice(box.y, box.bottom), slice(box.x, box.right)
        return np.count_nonzero(edge_ink[area]) < MIN_EDGE_INK_SHARE * max(np.count_nonzero(decoration.mask[area]), 1)

    printed_rules = [idx for idx, rule in enumerate(decoration.rules) if is_printed(rule)]
    return replace(decoration, rules=[decoration.rules[idx] for idx in printed_rules],
                   strokes=[decoration.strokes[idx] for idx in printed_rules],
                   ornaments=[b for b in decoration.ornaments if is_printed(b)],
                   pictures=[b for b in decoration.pictures if is_printed(b)],
                   mask=np.where(edge_ink, 0, decoration.mask).astype(np.uint8)), edge_ink


def find_leaf_edges(decoration_mask: np.ndarray, level_lines: list[Box], text_boxes: list[Box],
                    line_height: float) -> np.ndarray:
    """Where the decoration's ink (page-sized, 0 for none) is the edge of a leaf (bool).

    level_lines: the level strokes on the page; text_boxes: the lines of text."""
    page_height, page_width = decoration_mask.shape
    is_edge_ink = np.zeros(decoration_mask.shape, bool)
    if not text_boxes:
        return is_edge_ink
    band_width = MAX_EDGE_BAND_SHARE * page_width
    text_left, text_right = min(b.x for b in text_boxes), max(b.right for b in text_boxes)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(decoration_mask, connectivity=8)
    x, y, w, h = stats[:, :4].T
    is_strip = ((w <= MAX_EDGE_WIDTH_SHARE * page_width) & (h >= MIN_EDGE_HEIGHT_TO_WIDTH_RATIO * w)
                & (h >= MIN_EDGE_HEIGHT_LINE_HEIGHTS * line_height))
    is_strip[0] = False
    is_long = h >= MIN_LONG_STRIP_HEIGHT_SHARE * page_height
    is_of_frame = _stand_at_frame(stats, line_height, decoration_mask.shape)
    is_outside = []
    for text_gap, edge_distance in ((text_left - (x + w), x), (x - text_right, page_width - (x + w))):
        is_at_edge = (edge_distance < text_gap) | (edge_distance <= MAX_DISTANCE_TO_SCAN_EDGE_SHARE * page_width)
        is_outside.append((text_gap >= 0) & (edge_distance < band_width) & (is_long | is_at_edge)
                          & ~is_of_frame)
    sides = [Box(int(x[on].min()), int(y[on].min()), int((x + w)[on].max() - x[on].min()),
                 int((y + h)[on].max() - y[on].min())) if on.any() else None
             for on in (is_strip & beyond_text for beyond_text in is_outside)]
    if all(sides) and _stand_level(*sides):
        return is_edge_ink
    is_edge = np.zeros(len(stats), bool)
    for side, beyond_text in zip(sides, is_outside):
        if side is None or any(_leads_away(line, side, line_height) for line in level_lines):
            continue
        max_offset = MAX_OFFSET_FROM_EDGE_LINE_HEIGHTS * line_height
        is_edge |= beyond_text & (x >= side.x - max_offset) & (x + w <= side.right + max_offset)
    is_edge[0] = False
    return is_edge[labels]


def _stand_at_frame(stats: np.ndarray, line_height: float, page_shape: tuple[int, int]) -> np.ndarray:
    """Which pieces stand right at the left or right side of one that goes around the page.

    stats: OpenCV's boxes of the pieces, the background first."""
    x, y, w, h = stats[:, :4].T
    is_frame = (h >= MIN_FRAME_SIZE_SHARE * page_shape[0]) & (w >= MIN_FRAME_SIZE_SHARE * page_shape[1])
    is_frame[0] = False
    is_near = np.zeros(len(stats), bool)
    for idx in np.flatnonzero(is_frame):
        for side_x in (x[idx], x[idx] + w[idx]):
            distance = np.minimum(abs(x - side_x), abs(x + w - side_x))
            is_near |= distance <= MAX_DISTANCE_TO_FRAME_LINE_HEIGHTS * line_height
    return is_near


def _stand_level(left: Box, right: Box) -> bool:
    """Whether both run along the same part of the page's height, as the sides of a frame do."""
    shared_height = min(left.bottom, right.bottom) - max(left.y, right.y)
    return shared_height >= MIN_FRAME_SIDE_OVERLAP_SHARE * max(left.h, right.h)


def _leads_away(level_line: Box, side: Box, line_height: float) -> bool:
    """Whether a level line begins at the strip, as at a frame's corner."""
    max_gap = MAX_FRAME_CORNER_GAP_LINE_HEIGHTS * line_height
    return (side.y - max_gap <= level_line.y + level_line.h / 2 <= side.bottom + max_gap
            and min(abs(level_line.x - side.right), abs(level_line.right - side.x),
                    abs(level_line.x - side.x), abs(level_line.right - side.right)) <= max_gap)
