"""Edges of leaves in the scan are no decoration (special_blocks/leaf_edges.py); a page's frame is."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Box, Line, Page, PageImages, Region, RegionType, Word
from cassiodorus.shared.model.ink_claims import find_page_pieces
from cassiodorus.stages.special_blocks.leaf_edges import find_leaf_edges, part_leaf_edges
from cassiodorus.stages.special_blocks.ornaments import Decoration
from cassiodorus.stages.special_blocks.page_decoration import decorate_page

WIDTH, HEIGHT, LINE_HEIGHT = 1000, 1400, 40
TEXT = [Box(150, 200 + 40 * row, 700, 30) for row in range(24)]


def _find(*boxes: Box, level_lines: tuple[Box, ...] = ()) -> list[Box]:
    """Which of these boxes of decoration are found to be edges."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for box in boxes + level_lines:
        mask[box.y:box.bottom, box.x:box.right] = 255
    edges = find_leaf_edges(mask, list(level_lines), TEXT, LINE_HEIGHT)
    return [b for b in boxes if edges[b.y:b.bottom, b.x:b.right].all()]


class LeafEdgeTest(unittest.TestCase):
    def test_a_strip_beyond_the_text_is_an_edge_with_its_crumbs(self):
        strip, crumb, ornament = Box(970, 100, 8, 700), Box(960, 900, 12, 14), Box(920, 1000, 30, 30)
        self.assertEqual(_find(strip, crumb, ornament), [strip, crumb])
        self.assertEqual(_find(crumb), [])  # nothing says what it is
        self.assertEqual(_find(Box(20, 100, 8, 700)), [Box(20, 100, 8, 700)])

    def test_other_print_in_the_margin_stays(self):
        self.assertEqual(_find(Box(960, 300, 30, 700)), [])  # a border of ornaments
        self.assertEqual(_find(Box(900, 100, 8, 700)), [])  # a rule far inside the page
        self.assertEqual(_find(Box(970, 300, 6, 60)), [])  # a letter
        self.assertEqual(_find(Box(840, 100, 8, 700)), [])  # at the text's side

    def test_the_sides_of_a_frame_stay(self):
        left, right = Box(30, 100, 6, 1200), Box(964, 110, 6, 1190)
        self.assertEqual(_find(left, right), [])
        self.assertEqual(_find(left), [left])
        self.assertEqual(_find(left, level_lines=(Box(80, 60, 800, 6),)), [])  # an ornament stands in the corner
        self.assertEqual(_find(left, level_lines=(Box(200, 60, 600, 6),)), [left])  # a rule over the text
        short = Box(964, 110, 6, 400)  # edges on both sides
        self.assertEqual(_find(left, short), [left, short])

    def test_a_line_that_broke_off_its_frame_stays(self):
        line = Box(970, 400, 4, 700)
        frame = [Box(60, 80, 900, 4), Box(60, 80, 4, 1240), Box(60, 1316, 900, 4), Box(956, 80, 4, 1240)]
        self.assertEqual(_find(line), [line])
        self.assertEqual(_find(line, *frame), [])
        far_frame = [Box(60, 80, 860, 4), Box(60, 80, 4, 1240), Box(60, 1316, 860, 4), Box(916, 80, 4, 1240)]
        self.assertEqual(_find(line, *far_frame), [line])  # the edge of the leaf beyond it
        broad_edge = Box(925, 80, 30, 1240)
        self.assertEqual(_find(line, broad_edge), [line])  # no frame, though as high as one

    def test_a_readers_stroke_beside_a_passage_stays(self):
        self.assertEqual(_find(Box(925, 400, 8, 300)), [Box(925, 400, 8, 300)])  # nearer to the scan's edge
        near_text = [Box(150, 200, 760, 30)]
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        mask[400:700, 925:933] = 255
        self.assertFalse(find_leaf_edges(mask, [], near_text, LINE_HEIGHT).any())
        mask[400:1200, 925:933] = 255  # as long as that it is the fold
        self.assertTrue(find_leaf_edges(mask, [], near_text, LINE_HEIGHT).any())
        mask[:] = 0
        mask[400:700, 975:983] = 255  # right at the scan's edge
        self.assertTrue(find_leaf_edges(mask, [], [Box(150, 200, 820, 30)], LINE_HEIGHT).any())

    def test_a_page_without_text_keeps_all(self):
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        mask[100:800, 970:978] = 255
        self.assertFalse(find_leaf_edges(mask, [], [], LINE_HEIGHT).any())

    def test_the_decoration_without_them(self):
        edge, rule, ornament = Box(970, 100, 8, 700), Box(300, 150, 400, 4), Box(400, 1250, 100, 60)
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        for box in (edge, rule, ornament):
            mask[box.y:box.bottom, box.x:box.right] = 255
        strokes = [np.ones((b.h, b.w), bool) for b in (edge, rule)]
        parted, edge_ink = part_leaf_edges(Decoration([edge, rule], strokes, [edge, ornament], [], [edge], mask), TEXT,
                                           LINE_HEIGHT)
        self.assertEqual((parted.rules, parted.ornaments, parted.pictures), ([rule], [ornament], []))
        self.assertIs(parted.strokes[0], strokes[1])
        self.assertEqual(np.count_nonzero(edge_ink), edge.w * edge.h)
        self.assertEqual(np.count_nonzero(parted.mask), rule.w * rule.h + ornament.w * ornament.h)


class PageTest(unittest.TestCase):
    def test_a_page_has_neither_a_picture_nor_a_rule_of_the_edge(self):
        image = np.full((HEIGHT, WIDTH), 255, np.uint8)
        lines = []
        for idx, box in enumerate(TEXT):
            words = [Word("verba", Box(x, box.y, 100, 30), 0.95) for x in range(150, 850, 140)]
            for word in words:
                for x in range(word.box.x, word.box.right, 20):
                    image[box.y:box.bottom, x:x + 12] = 0
            lines.append(Line(f"l{idx}", box, words))
        image[60:1300, 970:976] = 0
        misread = Line("edge", Box(965, 500, 16, 40), [Word("|", Box(965, 500, 16, 40), 0.5)])
        with tempfile.TemporaryDirectory() as folder:
            for name in ("gray.png", "bilevel.png"):
                cv2.imwrite(str(Path(folder) / name), image)
            page = Page(0, WIDTH, HEIGHT, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[Region("text", RegionType.TEXT, Box(150, 200, 700, 950), lines=lines),
                                 Region("margin", RegionType.TEXT, misread.box, lines=[misread])])
            got, _, _ = decorate_page(page, LINE_HEIGHT, SimpleNamespace(read=lambda *_: None, candidates=lambda _: []),
                                      Workspace(Path(folder)))
            pieces = find_page_pieces(got, Path(folder), LINE_HEIGHT)
        self.assertEqual(([r.id for r in got.regions], got.rules), (["text"], []))
        self.assertEqual((np.count_nonzero(pieces.dirt), np.count_nonzero(pieces.free(LINE_HEIGHT))), (1, 0))


if __name__ == "__main__":
    unittest.main()
