"""Printed decoration: rules and drop caps found in the ink, a cap's letter put back, the cropper."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import (Box, Line, Page, PageImages, Provenance, Region, RegionType, Word,
                                      find_enclosing_box, prepend_initial)
from cassiodorus.stages.assets.crop_assets import AssetCropper
from cassiodorus.stages.special_blocks.page_decoration import (_build_layer, _build_picture_regions,
                                                           _fill_broad_strokes, _find_broad_strokes, _find_first_row, _find_letter_areas, _find_line_above,
                                                           _find_shading, _is_misread_cap, _part_lines_across_pictures,
                                                           _part_numbers_before_caps,
                                                           _read_letters_beside, decorate_page)
from cassiodorus.stages.special_blocks.ornaments import (Decoration, _find_frame_corners, _find_low_caps,
                                                     _find_touching_letter, _has_rule_end, _is_read_out_of_corner,
                                                     _join_cap_parts, count_letters, find_decoration, find_strokes)

LH = 40  # line height of the synthetic page


def _page() -> tuple[np.ndarray, list[tuple[Box, str, float]]]:
    """A framed page: a drop cap two lines tall, three lines of "text" beside and under it."""
    img = np.full((1200, 900), 255, np.uint8)
    cv2.rectangle(img, (40, 40), (860, 1160), 0, 8)  # the frame
    words = []
    cv2.rectangle(img, (100, 200), (175, 290), 0, -1)  # the cap: a solid block 2.25 lines tall
    cv2.rectangle(img, (120, 220), (155, 270), 255, -1)
    for row, (x0, y0) in enumerate([(190, 205), (190, 250), (100, 300)]):
        for k in range(4):  # words: rows of small blobs, 0.7 line heights tall
            x = x0 + k * 140
            for c in range(5):
                cv2.rectangle(img, (x + c * 22, y0 + 4), (x + c * 22 + 14, y0 + 30), 0, -1)
            words.append((Box(x, y0, 110, 32), "verba", 0.95))
    return img, words


class DecorationTest(unittest.TestCase):
    def test_frame_and_cap(self):
        img, words = _page()
        deco = find_decoration(img, LH, words, [])
        self.assertGreaterEqual(len(deco.rules), 4)  # the frame's four sides
        self.assertEqual(len(deco.caps), 1)
        cap = deco.caps[0]
        self.assertTrue(abs(cap.x - 100) <= 2 and abs(cap.y - 200) <= 2)
        self.assertFalse(deco.ornaments)
        for box, _, _ in words:  # no text ink is taken for decoration
            self.assertEqual(int(np.count_nonzero(deco.mask[box.y:box.bottom, box.x:box.right])), 0)

    def test_text_is_not_decoration(self):
        img, words = _page()
        img[200:291, 100:176] = 255  # no cap: the first two rows simply start further right
        deco = find_decoration(img, LH, words, [])
        self.assertFalse(deco.caps)
        self.assertFalse(deco.ornaments)

    def test_a_cap_half_read_as_letters_of_its_word_is_a_cap(self):
        img, words = _page()
        words[0] = (Box(100, 200, 200, 48), "ÆMverba", 0.61)
        self.assertEqual(find_decoration(img, LH, words, []).caps, [Box(100, 200, 76, 91)])

    def test_letters_of_two_lines_that_touch_are_no_cap(self):
        img, words = _page()
        words[0], words[4] = (Box(100, 200, 200, 32), "verba", 0.95), (Box(100, 268, 200, 24), "verba", 0.95)
        self.assertEqual(find_decoration(img, LH, words, []).caps, [])

    def draw_vine(self, img: np.ndarray) -> None:
        """A thin branch down the margin and over the cap, that touches nothing."""
        places = np.array([(190, 165), (120, 180), (80, 160), (62, 300), (80, 450), (60, 600)])
        cv2.polylines(img, [places], False, 0, 4)

    def test_a_vine_around_a_cap_leaves_it_a_cap(self):
        img, words = _page()
        self.draw_vine(img)
        deco = find_decoration(img, LH, words, [])
        self.assertEqual(deco.caps, [Box(100, 200, 76, 91)])
        self.assertEqual(len(deco.ornaments), 1)
        self.assertGreater(np.count_nonzero(deco.mask[200:291, 100:176]), 3000)

    def test_a_loop_of_a_vine_is_no_cap(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        cv2.ellipse(img, (137, 245), (36, 44), 0, 0, 360, 0, 3)
        self.draw_vine(img)
        self.assertEqual(find_decoration(img, LH, words, []).caps, [])

    def test_the_corner_of_a_frame_with_no_words_beside_it_is_no_cap(self):
        img, words = _page()
        self.draw_vine(img)
        far_words = [(Box(b.x + 90, b.y, b.w, b.h), text, confidence) if b.y < 300 else (b, text, confidence)
                     for b, text, confidence in words]
        self.assertEqual(find_decoration(img, LH, far_words, []).caps, [])

    def test_a_cap_beside_a_close_column_without_a_rule(self):
        img, words = _page()
        rows_beside = [(Box(52, y, 40, 32), "verba", 0.95) for y in (110, 160, 205, 250, 300, 345)]
        rows_under = [(Box(100, y, 110, 32), "verba", 0.95) for y in (110, 160, 345)]
        words += [*rows_beside, *rows_under]
        self.assertEqual(find_decoration(img, LH, words, []).caps, [Box(100, 200, 76, 91)])
        words.append((Box(60, 390, 110, 32), "verba", 0.95))  # a word across: no space between columns
        self.assertEqual(find_decoration(img, LH, words, []).caps, [])

    def test_the_letter_over_a_caps_foot_begins_the_line_beside_it(self):
        cap = Box(100, 200, 150, 90)
        for x, found in ((205, (0, 0)), (180, None)):
            line = Line("l", Box(x, 205, 400, 32), [Word("Unera", Box(x, 205, 110, 32), 0.9)])
            region = Region("r", RegionType.TEXT, line.box, lines=[line])
            self.assertEqual(_find_first_row([region], cap, LH), found)

    def test_the_line_beside_a_cap_is_its_own_columns(self):
        """The next column's line may stand a little higher; the cap's second line is no line beside it."""
        def make_region(name: str, x: int, *tops: int) -> Region:
            boxes = [Box(x, top, 200, 40) for top in tops]
            return Region(name, RegionType.TEXT, Box(x, tops[0], 200, 200),
                          [Line(f"{name}{i}", box, [Word("nos", box)]) for i, box in enumerate(boxes)], 0)

        cap = Box(100, 300, 90, 90)
        for other_top in (290, 300, 315):
            regions = [make_region("b", 430, other_top, other_top + 50), make_region("a", 210, 304, 354)]
            self.assertEqual(_find_first_row(regions, cap, LH), (1, 0), other_top)
        tall_cap = Box(100, 300, 90, 200)
        self.assertEqual(_find_first_row([make_region("a", 230, 304), make_region("c", 210, 345)], tall_cap, LH), (0, 0))

    def test_a_short_word_of_a_title_is_text(self):
        img, words = _page()
        title = [(Box(300, 60, 80, 90), "IN", 0.92), (Box(420, 40, 300, 112), "EPIPHANIA", 0.91)]
        for x in (300, 345, *range(420, 700, 50)):
            cv2.rectangle(img, (x, 60), (x + 34, 149), 0, -1)

        def count_title_ink(read_words):
            mask = find_decoration(img, LH, [*words, *read_words]).mask
            return [int(np.count_nonzero(mask[60:150, x0:x1])) for x0, x1 in ((300, 380), (420, 720))]

        self.assertEqual(count_title_ink(title), [0, 0])
        self.assertGreater(count_title_ink(title[:1])[0], 0)  # alone it may be a drop cap, misread
        for box in (Box(420, 80, 90, 50), Box(420, 125, 300, 112)):  # a word of the text beside it; a title a row lower
            self.assertGreater(count_title_ink([title[0], (box, "Epiphania", 0.95)])[0], 0, box)

    def test_a_sign_before_a_word_is_text_and_not_the_vine_around_it(self):
        def measure_sign_ink(sign: tuple[str, float], word_x: int) -> int:
            img, words = _page()
            cv2.ellipse(img, (210, 714), (110, 110), 0, 50, 310, 0, 8)  # a vine around it, open to the right
            cv2.rectangle(img, (180, 700), (205, 728), 0, -1)
            words += [(Box(180, 698, 34, 32), *sign), (Box(word_x, 698, 110, 32), "Gloria", 0.95)]
            return int(np.count_nonzero(find_decoration(img, LH, words).mask[700:729, 180:206]))

        self.assertEqual(measure_sign_ink(("V.", 0.8), 240), 0)
        for sign, word_x in ((("V.", 0.8), 400), (("v", 0.8), 240), (("V.", 0.4), 240)):
            self.assertGreater(measure_sign_ink(sign, word_x), 0, (sign, word_x))

    def test_a_word_between_two_words_of_its_row_is_text_and_not_the_vine_around_it(self):
        psalm, deus = (Box(130, 698, 40, 32), "Psal.", 0.95), (Box(262, 698, 40, 32), "Deus", 0.95)

        def measure_middle_ink(text="66.", confidence=0.95, height=32, before=psalm, after=deus) -> int:
            img, words = _page()
            cv2.ellipse(img, (260, 714), (160, 110), 0, 30, 330, 0, 8)  # a vine around the row, open to the right
            for x in (190, 212):
                cv2.rectangle(img, (x, 702), (x + 14, 728), 0, -1)
            words += [(Box(200, y, 60, 32), "verba", 0.95) for y in (640, 760)]  # two words in it: no picture
            words += [before, (Box(188, 698, 40, height), text, confidence), after]
            return int(np.count_nonzero(find_decoration(img, LH, words).mask[702:729, 190:227]))

        for text, confidence in (("66.", 0.95), ("à", 0.95), ("Fílium", 0.03)):
            self.assertEqual(measure_middle_ink(text, confidence), 0, text)
        self.assertGreater(measure_middle_ink("|"), 0)  # no word
        self.assertGreater(measure_middle_ink(height=62), 0)  # taller than text
        for case, before, after in (("too far away", Box(80, 698, 40, 32), Box(295, 698, 40, 32)),
                                    ("in another row", Box(130, 718, 40, 32), Box(262, 718, 40, 32)),
                                    ("taller than text", Box(130, 680, 40, 62), Box(262, 680, 40, 62))):
            self.assertGreater(measure_middle_ink(before=(before, "Psal.", 0.95)), 0, case)
            self.assertGreater(measure_middle_ink(after=(after, "Deus", 0.95)), 0, case)
        for text, confidence in (("5.", 0.95), ("Psal.", 0.4)):  # no word, and one read badly
            self.assertGreater(measure_middle_ink(before=(psalm[0], text, confidence)), 0, text)
            self.assertGreater(measure_middle_ink(after=(deus[0], text, confidence)), 0, text)

    def test_the_line_a_little_above_a_cap(self):
        cap = Box(100, 200, 80, 90)
        lines = [Line(name, Box(190, y, 400, 32), [Word("Edérunt", Box(190, y, 110, 32), 0.9)])
                 for name, y in (("heading", 145), ("first", 172), ("second", 217))]
        region = Region("r", RegionType.TEXT, Box(100, 145, 500, 104), lines=lines)
        self.assertEqual(_find_line_above([region], cap, LH), "first")
        region.lines = [lines[0], lines[2]]
        self.assertNotEqual(_find_line_above([region], cap, LH), "heading")
        region.lines = [lines[0]]
        self.assertIsNone(_find_line_above([region], cap, LH))

    def test_an_ornament_read_as_a_word_is_still_shown_with_its_ends(self):
        img, words = _page()
        cv2.ellipse(img, (450, 500), (150, 32), 0, 0, 360, 0, 6)  # an ornament between paragraphs...
        cv2.ellipse(img, (640, 500), (32, 16), 0, 0, 360, 0, 5)  # ...and its end, broken off
        strip = Box(296, 464, 384, 72)
        deco = find_decoration(img, LH, [*words, (strip, "SAEIA", 0.33)], [(strip, 1)])
        self.assertEqual(len(deco.ornaments), 1)
        self.assertGreaterEqual(deco.ornaments[0].right, 672)
        ink = img[464:536, 290:680] < 128
        self.assertTrue((deco.mask[464:536, 290:680][ink] > 0).all())

    def test_a_low_divider_read_as_a_word_is_an_ornament(self):
        """It is lower than a line of text, so its size does not tell."""
        img, words = _page()
        cv2.line(img, (330, 500), (570, 500), 0, 3)
        cv2.ellipse(img, (450, 500), (24, 9), 0, 0, 360, 0, -1)
        strip = Box(325, 480, 250, 40)
        for confidence, is_ornament in ((0.7, True), (0.97, False)):
            deco = find_decoration(img, LH, [*words, (strip, "3Eo", confidence)], [(strip, 1)])
            self.assertEqual(len(deco.ornaments), is_ornament)
            self.assertEqual((deco.mask[480:520, 325:575][img[480:520, 325:575] < 128] > 0).all(), is_ornament)

    def test_an_ornament_read_into_the_line_beside_it_is_no_letter_of_it(self):
        for tall, letter in ((140, False),
                             (100, True)):  # the frame's corner beside the page's title; a primer's capital
            with self.subTest(tall=tall):
                img, words = _page()
                cv2.ellipse(img, (150, 120), (45, tall // 2), 0, 0, 360, 0, 6)
                blob = Box(105, 120 - tall // 2, 90, tall)
                title = [(Box(x, 104, 110, 32), "Festa", 0.95) for x in (300, 440, 580)]
                line = Box(105, blob.y, 585, tall)
                deco = find_decoration(img, LH, [*words, (blob, "C", 0.3), *title], [(line, 4)])
                self.assertEqual(any(b.x < 200 and b.y < 180 for b in deco.ornaments), not letter)

    def test_an_ornament_that_a_rule_ends_in_is_no_letter_of_the_line(self):
        """The flower in a frame's corner, at the end of the rule under the page's title."""
        for name, rule, is_ornament in (("ends in it", (150, 150, 840, 154), True),
                                        ("begins beside it", (215, 150, 840, 154), False),
                                        ("runs through it", (60, 150, 840, 154), False),
                                        ("ends at its foot", (150, 166, 840, 170), False),
                                        ("comes down into it", (148, 120, 152, 600), True)):
            with self.subTest(name):
                img, words = _page()
                img[195:1100, 95:180] = 255  # no cap
                words = [word for word in words if word[0].x > 180]
                cv2.ellipse(img, (150, 120), (45, 50), 0, 0, 360, 0, 6)
                cv2.rectangle(img, rule[:2], rule[2:], 0, -1)
                title = [(Box(x, 104, 110, 32), "Festa", 0.95) for x in (300, 440, 580)]
                deco = find_decoration(img, LH, [*words, *title], [(Box(105, 70, 585, 100), 4)])
                self.assertEqual(any(b.x < 200 and b.y < 180 for b in deco.ornaments), is_ornament)
        self.assertFalse(_has_rule_end(Box(100, 100, 400, 120), [Box(120, 150, 360, 4)]))  # a stroke of the letter

    def test_a_rubric_beside_an_ornament_stays_text(self):
        img, words = _page()
        cv2.ellipse(img, (450, 500), (150, 32), 0, 0, 360, 0, 6)
        rubric = Box(610, 480, 110, 32)
        for c in range(5):
            cv2.rectangle(img, (610 + c * 22, 484), (624 + c * 22, 510), 0, -1)
        deco = find_decoration(img, LH, [*words, (rubric, "verba", 0.35)], [])
        self.assertFalse(deco.mask[rubric.y:rubric.bottom, rubric.x:rubric.right].any())

    def test_the_dark_around_a_photographed_page_is_not_decoration(self):
        img, words = _page()
        img[:, :30] = img[1170:, :] = img[:, 870:] = 0  # the table under the book, on three sides
        words[5] = (words[5][0], "v3rb4", 0.1)  # a word hardly read
        deco = find_decoration(img, LH, words, [])
        self.assertFalse(deco.ornaments)
        self.assertEqual(int(deco.mask[1180:, 100:800].max()), 0)
        b = words[5][0]
        self.assertEqual(int(deco.mask[b.y:b.bottom, b.x:b.right].max()), 0)

    def test_a_picture_is_shown_whole(self):
        img, words = _page()
        cv2.ellipse(img, (500, 700), (200, 160), 0, 0, 360, 0, 5)  # a dark body: only its outline is ink
        rng = np.random.default_rng(1)
        for x, y in rng.integers((285, 525), (330, 875), (400, 2)):
            img[y:y + 2, x:x + 2] = 0  # dots beside it, too small to count
        shading = (Box(420, 650, 90, 32), "wii", 0.4)
        img[655:675, 425:500] = 0
        deco = find_decoration(img, LH, [*words, shading], [])
        (picture,) = deco.pictures
        self.assertTrue(picture.x <= 290 and picture.right >= 700, picture)
        self.assertTrue(picture.y <= 540 and picture.bottom >= 860, picture)
        self.assertTrue((deco.mask[655:675, 425:500] > 0).all())  # so the misread word goes
        self.assertTrue(all(not deco.mask[b.y:b.bottom, b.x:b.right].any() for b, _, _ in words))

    def test_a_picture_ends_where_the_text_around_it_begins(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        cv2.ellipse(img, (500, 600), (200, 160), 0, 0, 360, 0, 5)
        for x in range(120, 860, 12):  # dots up to the caption and between its words
            img[765:830, x:x + 2] = 0
        caption = [(Box(280 + 140 * k, 800, 110, 32), "verba", 0.9) for k in range(4)]
        deco = find_decoration(img, LH, [*words, *caption], [(Box(280, 800, 530, 32), 4)])
        (picture,) = deco.pictures
        self.assertTrue(765 < picture.bottom <= 800 and picture.x < 200, picture)
        caption = [(Box(280, 800, 110, 32), "Fig.", 0.9), (Box(420, 800, 390, 32), "1A.", 0.2)]  # one word is enough
        (picture,) = find_decoration(img, LH, [*words, *caption], [(Box(280, 800, 530, 32), 2)]).pictures
        self.assertTrue(765 < picture.bottom <= 800, picture)

    def test_shading_is_no_word_but_a_label_is(self):
        gray = np.full((400, 400), 220, np.uint8)
        gray[50:200, 50:350] = 80
        gray[305:325, 155:205] = 40
        shading, label = Box(150, 100, 60, 30), Box(150, 300, 60, 30)
        words = [(shading, "wii", 0.7), (label, "Fig.", 0.7), (shading, "WEIN", 0.95)]
        self.assertEqual(_find_shading(words, gray, LH), [True, False, False])
        shadowed = np.rint(gray * np.linspace(1, 0.6, 400)).astype(np.uint8)
        self.assertEqual(_find_shading([(Box(330, 300, 60, 30), "Ende", 0.7)], shadowed, LH), [False])

    def test_dark_parts_of_a_picture_beside_text_are_no_caps(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        cv2.ellipse(img, (240, 520), (120, 90), 0, 0, 360, 0, 5)  # a picture, its lower part like a cap...
        cv2.rectangle(img, (100, 612), (330, 780), 0, 5)
        cv2.line(img, (240, 605), (240, 615), 0, 5)
        for n in range(4):  # ...with the caption's lines beside it, and text of its column under it
            words += [(Box(400 + 140 * k, 615 + 45 * n, 110, 32), "verba", 0.95) for k in range(3)]
            words.append((Box(100, 820 + 45 * n, 110, 32), "verba", 0.95))
        for b, _, _ in words[12:]:
            for c in range(5):
                cv2.rectangle(img, (b.x + c * 22, b.y + 4), (b.x + c * 22 + 14, b.y + 30), 0, -1)
        deco = find_decoration(img, LH, words, [])
        self.assertEqual((deco.caps, len(deco.pictures)), ([], 1))
        self.assertTrue(deco.pictures[0].y <= 432 and deco.pictures[0].bottom >= 778, deco.pictures)

    def test_a_corner_of_the_page_frame_is_no_picture_but_one_beside_a_column_rule_is(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        h, w = img.shape
        cv2.line(img, (60, 240), (60, h - 60), 0, 5)  # the frame's lines, up to its corner
        cv2.line(img, (255, 60), (w - 60, 60), 0, 5)
        cv2.ellipse(img, (150, 140), (100, 90), 0, 0, 360, 0, 5)
        cv2.line(img, (w // 2, 100), (w // 2, h - 60), 0, 5)  # the rule between the columns
        cv2.ellipse(img, (w // 2 + 160, 600), (120, 100), 0, 0, 360, 0, 5)
        deco = find_decoration(img, LH, [], [])
        self.assertEqual(len(deco.pictures), 1, deco.pictures)
        self.assertGreater(deco.pictures[0].x, w // 2)
        # without level lines (this one and the page's own) the upright one is the edge of the scan, beside a picture
        img[55:66, 255:] = 255
        img[30:46] = 255
        self.assertEqual(len(find_decoration(img, LH, [], []).pictures), 2)

    def test_a_framed_notice_and_a_shadow_at_the_edge_are_no_pictures(self):
        img, words = _page()
        cv2.ellipse(img, (450, 700), (300, 200), 0, 0, 360, 0, 6)
        notice = [(Box(300 + 130 * k, 640 + 50 * n, 110, 32), "verba", 0.9) for k in range(3) for n in range(3)]
        for b, _, _ in notice:
            for c in range(5):
                cv2.rectangle(img, (b.x + c * 22, b.y + 4), (b.x + c * 22 + 14, b.y + 30), 0, -1)
        self.assertEqual(find_decoration(img, LH, [*words, *notice], []).pictures, [])
        img, words = _page()
        img[:, :60] = 255
        cv2.ellipse(img, (105, 700), (100, 150), 0, 0, 360, 0, 6)  # 5 pixels from the edge of the scan
        self.assertEqual(find_decoration(img, LH, words, []).pictures, [])

    def test_broad_strokes_are_filled_but_not_counters_or_words(self):
        gray = np.full((400, 400), 235, np.uint8)
        gray[100:200, 100:140] = 110  # a broad stem, its inside white in the black-and-white image
        cv2.circle(gray, (220, 150), 40, 110, 8)  # a bowl with paper inside
        gray[150:170, 146:156] = 90  # a word's letter close by
        mask = np.where(gray == 110, 255, 0).astype(np.uint8)
        mask[110:190, 108:132] = 0
        filled = _fill_broad_strokes(mask, gray, [Box(144, 145, 20, 30)], LH)
        self.assertTrue((filled[100:200, 100:140] > 0).all())
        self.assertEqual(int(filled[140:160, 210:230].max()), 0)
        self.assertEqual(int(filled[150:170, 146:156].max()), 0)


class PictureTest(unittest.TestCase):
    def test_a_picture_is_a_region_of_its_own_without_the_words_in_it(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Workspace(Path(folder))
            gray = np.full((1200, 900), 200, np.uint8)
            gray[300:700, 200:700] = 90
            cv2.imwrite(str(workspace.make_page_folder(0) / "gray.png"), gray)
            word = Word("Fig.", Box(220, 640, 60, 40), 0.9)
            page = Page(0, 900, 1200, 300.0,
                        PageImages("m", gray=workspace.to_relative(workspace.make_page_folder(0) / "gray.png")),
                        regions=[Region("r", RegionType.TEXT, word.box, [Line("l", word.box, [word])])])
            mask = np.zeros((1200, 900), np.uint8)
            mask[300:304, 200:700] = mask[40:44, 100:800] = 255  # the picture's outline, and a rule
            deco = Decoration(rules=[Box(100, 40, 700, 4)], pictures=[Box(180, 280, 540, 440)], mask=mask)
            (region,) = _build_picture_regions(page, deco, workspace)
            self.assertEqual((region.type, region.box), (RegionType.FIGURE, deco.pictures[0]))
            image = cv2.imread(str(workspace.to_absolute(region.fallback_image)), cv2.IMREAD_UNCHANGED)
            self.assertEqual((int(image[5, 5, 0]), int(image[5, 5, 3])), (255, 255))  # white paper
            self.assertTrue(100 < image[200, 200, 0] < 130)  # the dark inside, though it is no ink
            self.assertEqual(int(image[365:395, 45:95, 3].max()), 0)  # the word stays text
            layer, shown = _build_layer(page, deco.mask, deco, workspace, LH)
            self.assertTrue(layer.box.bottom < 60 and not shown[280:720].any())  # and nothing is shown twice


class BesideTest(unittest.TestCase):
    """A running title in one region with a head band, which the layer shows without the title."""

    def setUp(self):
        self.free = np.zeros((400, 900), bool)
        for c in range(11):
            self.free[104:130, 300 + 22 * c:314 + 22 * c] = True
        self.region = Region("r1", RegionType.TEXT, Box(40, 20, 820, 160), fallback_image="", fallback_reason="unsure")
        self.page = Page(0, 900, 400, 300.0, PageImages("x"))

    def _regions(self, confidence: float) -> list[Region]:
        def read(page, region, workspace, at_least):
            line = Line("l", region.box, [Word("Dominica", region.box, confidence)])
            return SimpleNamespace(read=SimpleNamespace(lines=[line], confidence=confidence,
                                                        provenance=Provenance("first_read", "fake")))

        return _read_letters_beside(SimpleNamespace(read=read), self.page, self.region, self.free, LH, None)

    def test_a_title_beside_a_head_band_is_text(self):
        (title,) = self._regions(0.9)
        self.assertEqual([ln.text for ln in title.lines], ["Dominica"])
        self.assertIsNone(title.fallback_image)
        self.assertTrue(title.box.x <= 300 and title.box.right >= 534 and title.box.h < 60, title.box)

    def test_one_that_cannot_be_read_stays_an_image(self):
        (title,) = self._regions(0.2)
        self.assertEqual((title.lines, title.fallback_image), ([], ""))
        self.assertTrue(title.box.h < 60)

    def test_letters_the_layer_shows_are_none(self):
        self.assertEqual(len(_find_letter_areas(self.free, self.region.box, LH)), 1)
        self.assertEqual(_find_letter_areas(self.free & ~self.free, self.region.box, LH), [])

    def test_a_title_under_a_band_is_not_lost_with_its_region(self):
        img, words = _page()
        cv2.rectangle(img, (100, 80), (800, 130), 0, -1)  # a head band, and under it a title
        for c in range(9):
            cv2.rectangle(img, (350 + 22 * c, 150), (364 + 22 * c, 176), 0, -1)
        lines = [Line(f"l{y}", Box(100, y, 700, 32), [Word(t, b, c) for b, t, c in words if b.y == y])
                 for y in sorted({b.y for b, _, _ in words})]
        lines += [Line(f"k{k}", Box(100, 700 + 40 * k, 110, 32), [Word("verba", Box(100, 700 + 40 * k, 110, 32), 0.9)])
                  for k in range(3)]
        head = Region("head", RegionType.TEXT, Box(90, 70, 720, 115), fallback_image="", fallback_reason="unsure")
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gray.png", "bilevel.png"):
                cv2.imwrite(str(Path(tmp) / name), img)
            page = Page(0, 900, 1200, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[head, Region("text", RegionType.TEXT, Box(100, 200, 700, 620), lines=lines)])
            router = SimpleNamespace(read=lambda *_: None, candidates=lambda _: [])
            got, _, _ = decorate_page(page, LH, router, Workspace(Path(tmp)))
        (title,) = [r for r in got.regions if r.id.startswith("head")]
        self.assertTrue(140 <= title.box.y <= 150 and 176 <= title.box.bottom <= 185, title.box)
        self.assertEqual(title.fallback_image, "")

    def test_specks_are_nothing(self):
        self.free[:] = False
        self.free[100:104, 300:304] = True
        self.assertEqual(self._regions(0.9), [])


class FrameCornerTest(unittest.TestCase):
    """Words read out of the ornament at a frame's corner: here two lines a side and an arc around their ends."""

    def is_read_out_of_corner(self, word: Box, letter: Box | None = None, line_gap: int = 20) -> bool:
        """Whether a word is, with a whole `letter` drawn in it, on a page with the frame's lines `line_gap` apart."""
        image = np.full((1200, 900), 255, np.uint8)
        for inset in (100, 100 + line_gap):
            cv2.rectangle(image, (inset, inset), (900 - inset, 1200 - inset), 0, 3)
        cv2.ellipse(image, (800, 1100), (45, 45), 0, -80, 170, 0, 3)
        if letter is not None:
            cv2.rectangle(image, (letter.x, letter.y), (letter.right, letter.bottom), 0, -1)
        ink = np.where(image < 128, 255, 0).astype(np.uint8)
        rule_mask, rules, _ = find_strokes(ink, LH)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_and(ink, cv2.bitwise_not(rule_mask)))
        corners = _find_frame_corners(rules, ink.shape, LH)
        return _is_read_out_of_corner(word, corners, LH, ink, labels, stats)

    def test_strokes_that_run_on_are_no_word(self):
        self.assertTrue(self.is_read_out_of_corner(Box(815, 1050, 35, 40)))

    def test_whole_letters_outside_the_frame_are_a_word(self):
        self.assertFalse(self.is_read_out_of_corner(Box(815, 90, 30, 34), Box(818, 92, 22, 28)))

    def test_a_dot_between_the_lines_of_a_frame_is_no_word(self):
        self.assertTrue(self.is_read_out_of_corner(Box(785, 1085, 10, 10), Box(787, 1087, 5, 5)))
        self.assertFalse(self.is_read_out_of_corner(Box(745, 115, 40, 34), Box(750, 118, 22, 28), 70))  # a line of text

    def test_a_word_inside_the_frame_is_text(self):
        self.assertFalse(self.is_read_out_of_corner(Box(735, 1035, 40, 34)))

    def test_its_ink_is_decoration(self):
        image, words = _page()
        cv2.rectangle(image, (62, 62), (838, 1138), 0, 3)
        cv2.ellipse(image, (850, 1160), (36, 36), 0, -65, 0, 0, 3)  # it is smaller than an ornament
        cv2.circle(image, (849, 1148), 3, 0, -1)
        for corner_word, text in ((Box(866, 1124, 22, 24), "IN"), (Box(844, 1143, 11, 11), "oo")):
            mask = find_decoration(image, LH, [*words, (corner_word, text, 0.96)], []).mask
            area = slice(corner_word.y, corner_word.bottom), slice(corner_word.x, corner_word.right)
            self.assertFalse(np.any((image[area] < 128) & (mask[area] == 0)), text)


class FiguresTest(unittest.TestCase):
    def test_figures_count_in_a_well_read_number(self):
        for text, confidence, count in (("1596.", 0.93, 4), ("Ps.118.", 0.89, 5), ("1596.", 0.7, 0), ("11", 0.95, 0),
                                        ("verba", 0.5, 5), ("i1l", 0.95, 2)):
            self.assertEqual(count_letters(text, confidence), count, text)

    def test_a_number_within_an_ornaments_box_is_text(self):
        """A frame's corner, and a line's first word above its foot."""
        img = np.full((1200, 900), 255, np.uint8)
        cv2.rectangle(img, (100, 900), (128, 1105), 0, -1)
        cv2.rectangle(img, (100, 1080), (330, 1105), 0, -1)
        for x in range(150, 230, 22):
            cv2.rectangle(img, (x, 1004), (x + 14, 1027), 0, -1)
        for text, confidence, is_text in (("1596.", 0.93, True), ("1596.", 0.7, False), ("11", 0.93, False)):
            mask = find_decoration(img, LH, [(Box(150, 1000, 80, 32), text, confidence)], []).mask
            self.assertTrue(mask[900:1106, 100:129].all())
            self.assertEqual(not mask[1000:1032, 150:230].any(), is_text, (text, confidence))


class CapPartsTest(unittest.TestCase):
    def test_an_initial_has_one_box(self):
        stem, bowl, letter_far_off = Box(100, 100, 30, 90), Box(139, 98, 40, 92), Box(192, 100, 40, 90)
        frame, letter_in_frame = Box(100, 300, 200, 200), Box(120, 320, 150, 150)
        letter_over_its_edge = Box(250, 300, 90, 90)
        for name, caps, joined in (("two halves", [stem, bowl], [Box(100, 98, 79, 92)]),
                                   ("two letters", [letter_far_off, bowl], [letter_far_off, bowl]),
                                   ("a year in tall figures", [stem, replace(stem, x=135), replace(stem, x=170)],
                                    [stem, replace(stem, x=135), replace(stem, x=170)]),
                                   ("lines one below the other", [stem, replace(bowl, y=120)],
                                    [stem, replace(bowl, y=120)]),
                                   ("a letter in its frame", [letter_in_frame, stem, frame], [stem, frame]),
                                   ("a letter over a frame's edge", [letter_over_its_edge, frame],
                                    [letter_over_its_edge, frame])):
            self.assertEqual(_join_cap_parts(caps, LH), joined, name)


    def test_text_that_an_initials_box_reaches_over_is_not_in_its_picture(self):
        """An L with the line's first word above its foot."""
        img, words = np.full((1200, 900), 255, np.uint8), []
        cv2.rectangle(img, (100, 205), (128, 310), 0, -1)
        cv2.rectangle(img, (100, 285), (230, 310), 0, -1)
        for x0, y in ((150, 205), (250, 245), (250, 285), (100, 330), (100, 370)):
            for x in range(x0, 760, 100):
                for letter_x in range(x, x + 70, 22):
                    cv2.rectangle(img, (letter_x, y + 4), (letter_x + 14, y + 27), 0, -1)
                words.append((Box(x, y, 80, 32), "verba", 0.95))
        decoration = find_decoration(img, LH, words, [])
        self.assertEqual(decoration.caps, [Box(100, 205, 131, 106)])
        self.assertTrue(decoration.mask[205:311, 100:129].all())
        self.assertFalse(decoration.mask[205:240, 150:240].any())


class LineAcrossPictureTest(unittest.TestCase):
    def _part(self, picture: Box, last_word_x: int = 500) -> list[Region]:
        def make_line(name: str, y: int, *words: tuple[str, int]) -> Line:
            words = [Word(text, Box(x, y, 80, 32)) for text, x in words]
            return Line(name, find_enclosing_box([w.box for w in words]), words)

        ink = np.zeros((600, 800), bool)
        ink[picture.y:picture.bottom, picture.x:picture.right] = True
        block = Region("t", RegionType.TEXT, Box(100, 100, 600, 200), reading_order=1, lines=[
            make_line("a", 100, ("Introitus.", 100), ("tecum", last_word_x), ("sum", last_word_x + 90)),
            make_line("b", 150, ("Psal.", 100), ("alleluja", last_word_x)), make_line("c", 200, ("posuisti", 500))])
        others = [Region("figure", RegionType.FIGURE, picture),
                  Region("x", RegionType.TEXT, Box(0, 0, 9, 9), reading_order=0),
                  Region("z", RegionType.TEXT, Box(0, 500, 9, 9), reading_order=2)]
        return _part_lines_across_pictures([block, *others], ink, LH)

    def test_what_stands_before_the_picture_is_a_block_of_its_own(self):
        regions = self._part(Box(220, 80, 250, 300))
        self.assertEqual([(r.id, r.reading_order) for r in regions],
                         [("x", 0), ("t-before", 1), ("t", 2), ("z", 3), ("figure", None)])
        self.assertEqual([ln.text for ln in regions[1].lines], ["Introitus.", "Psal."])
        self.assertEqual(regions[1].box, Box(100, 100, 80, 82))
        self.assertEqual([ln.text for ln in regions[2].lines], ["tecum sum", "alleluja", "posuisti"])
        self.assertEqual([ln.box.x for ln in regions[2].lines], [500, 500, 500])
        ids = [ln.id for r in regions for ln in r.lines]
        self.assertEqual(len(ids), len(set(ids)))

    def test_rules_edges_and_small_ornaments_part_nothing(self):
        for name, picture, last_word_x in (("a rule", Box(180, 110, 320, 4), 500),
                                           ("a frame", Box(300, 0, 6, 600), 500),
                                           ("a small ornament", Box(185, 100, 60, 82), 250)):
            self.assertEqual(len(self._part(picture, last_word_x)), 4, name)


class NumberBeforeCapTest(unittest.TestCase):
    """A paragraph's number, its drop cap, and the lines beside and under it: "1. SAcerdos"."""
    CAP = Box(140, 100, 40, 70)

    def _part(self, *words_before: tuple[str, Box], cap: Box = CAP, ink_boxes: tuple[Box, ...] | None = None,
              first_word_x: int = 190) -> list[Region]:
        def make_line(name: str, *words: Word) -> Line:
            return Line(name, find_enclosing_box([w.box for w in words]), list(words))

        before = [Word(text, box) for text, box in words_before]
        lines = [make_line("a", Word("altare.", Box(100, 50, 120, 32))),
                 make_line("b", *before, Word("Acerdos", Box(first_word_x, 100, 120, 32)),
                           Word("omnibus", Box(first_word_x + 130, 100, 120, 32))),
                 make_line("c", Word("calicem", Box(190, 150, 120, 32)))]
        ink = np.zeros((400, 800), bool)
        for box in [w.box for w in before] if ink_boxes is None else ink_boxes:
            ink[box.y:box.bottom, box.x:box.right] = True
        block = Region("t", RegionType.TEXT, find_enclosing_box([ln.box for ln in lines]), reading_order=1, lines=lines)
        others = [Region("figure", RegionType.FIGURE, cap),
                  Region("z", RegionType.TEXT, Box(0, 300, 9, 9), reading_order=2)]
        return _part_numbers_before_caps([block, *others], [cap], ink, LH)

    def test_the_number_is_a_block_of_its_own_between_what_stands_around_it(self):
        regions = self._part(("1.", Box(100, 100, 20, 32)))
        self.assertEqual([(r.id, r.reading_order, [ln.text for ln in r.lines]) for r in regions],
                         [("t", 0, ["altare."]), ("t-number1", 1, ["1."]),
                          ("t-numbered1", 2, ["Acerdos omnibus", "calicem"]), ("z", 3, []), ("figure", None, [])])
        self.assertEqual(regions[1].box, Box(100, 100, 20, 32))
        self.assertEqual(regions[2].lines[0].box.x, 190)
        ids = [ln.id for r in regions for ln in r.lines]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[2], "b")  # the line the cap belongs to keeps its id

    def test_the_first_words_may_be_lost_between_the_cap_and_the_rest_of_its_line(self):
        self.assertEqual(len(self._part(("1.", Box(100, 100, 20, 32)), first_word_x=260)), 5)

    def test_edges_of_caps_and_frames_are_left_out(self):
        for name, sign, ink_boxes in (("a cap's edge", ("£", Box(134, 105, 8, 20)), (Box(140, 110, 2, 5),)),
                                      ("a frame's line", ("|", Box(110, 95, 4, 36)), None)):
            regions = self._part(sign, ink_boxes=ink_boxes)
            self.assertEqual([[ln.text for ln in r.lines] for r in regions[:1]],
                             [["altare.", "Acerdos omnibus", "calicem"]], name)
            self.assertEqual(regions[0].lines[1].box.x, 190, name)

    def test_printed_signs_words_and_what_stands_elsewhere_stay_in_the_line(self):
        cap_below = Box(140, 150, 40, 70)
        for name, words, cap in (("a paragraph sign", ("¶", Box(105, 100, 20, 32)), self.CAP),
                                 ("a quotation mark", ("‘", Box(125, 100, 5, 12)), self.CAP),
                                 ("a word", ("et", Box(100, 100, 25, 32)), self.CAP),
                                 ("a number far off", ("1.", Box(40, 100, 20, 32)), self.CAP),
                                 ("a cap in the next line", ("1.", Box(100, 100, 20, 32)), cap_below)):
            regions = self._part(words, cap=cap)
            self.assertEqual([r.id for r in regions], ["t", "figure", "z"], name)
            self.assertEqual(regions[0].lines[1].text, f"{words[0]} Acerdos omnibus", name)


class PaleCapTest(unittest.TestCase):
    """An initial in pale red, of which the black-and-white page has only parts of the outline."""

    def _find_caps(self, cap_tone: int, has_broad_strokes: bool = True) -> list[Box]:
        bilevel, words = _page()
        gray = np.where(bilevel == 0, 40, 235).astype(np.uint8)
        bilevel[195:295, 95:180] = 255
        gray[195:295, 95:180] = 235
        width = 24 if has_broad_strokes else 6
        gray[200:291, 100:100 + width] = gray[200:200 + width, 100:176] = gray[291 - width:291, 100:176] = cap_tone
        is_cap = gray == cap_tone
        bilevel[is_cap] = 0
        bilevel[cv2.erode(is_cap.view(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
        bilevel[235:250, 95:180] = 255  # the outline is in two pieces
        lines = [Line(f"l{y}", Box(100, y, 700, 32), [Word(t, b, c) for b, t, c in words if b.y == y])
                 for y in (205, 250, 300)]
        lines += [Line(f"k{k}", Box(100, 700 + 40 * k, 110, 32), [Word("verba", Box(100, 700 + 40 * k, 110, 32), 0.9)])
                  for k in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            cv2.imwrite(str(Path(tmp) / "gray.png"), gray)
            cv2.imwrite(str(Path(tmp) / "bilevel.png"), bilevel)
            page = Page(0, 900, 1200, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[Region("text", RegionType.TEXT, Box(100, 200, 700, 620), lines=lines)])
            _, caps, _ = decorate_page(page, LH, SimpleNamespace(read=lambda *_: None, candidates=lambda _: []),
                                       Workspace(Path(tmp)))
        return [cap.box for cap in caps]

    def test_its_pieces_are_one_cap(self):
        self.assertEqual(self._find_caps(110), [Box(100, 200, 76, 91)])

    def test_the_inside_of_a_broad_stroke_is_found_where_it_stands(self):
        gray = np.full((400, 900), 235, np.uint8)
        gray[200:240, 50:90] = 110
        gray[300:306, 50:850] = 110  # a thin rule
        bilevel = np.where(gray == 110, 0, 255).astype(np.uint8)
        bilevel[210:230, 60:80] = 255
        rows, columns = np.nonzero(_find_broad_strokes(bilevel, gray, LH))
        self.assertEqual((rows.min(), rows.max(), columns.min(), columns.max()), (200, 239, 50, 89))

    def test_what_was_found_without_them_stays_as_it_was(self):
        """A flower that a filled rule would join to the frame, and the drop cap beside it."""
        img, words = _page()
        cv2.circle(img, (700, 700), 45, 0, 5)
        broad_strokes = np.zeros(img.shape, bool)
        broad_strokes[36:1164, 36:60] = broad_strokes[690:710, 40:900] = broad_strokes[195:296, 90:180] = True
        plain, filled = find_decoration(img, LH, words, []), find_decoration(img, LH, words, [], broad_strokes)
        self.assertEqual((len(plain.ornaments), len(plain.caps)), (1, 1))
        self.assertEqual((filled.ornaments, filled.caps), (plain.ornaments, plain.caps))
        self.assertTrue((filled.mask == plain.mask).all())

    def test_broad_strokes_that_are_no_initial_add_nothing(self):
        img, words = _page()
        img[200:291, 100:176] = 255
        for rows, columns in ((slice(200, 600), slice(100, 176)),  # taller than an initial
                              (slice(200, 220), slice(100, 176)),  # lower
                              (slice(205, 290), slice(190, 260)),  # the ink of two words
                              (slice(800, 891), slice(500, 576))):  # with no lines beside it
            broad_strokes = np.zeros(img.shape, bool)
            broad_strokes[rows, columns] = True
            self.assertEqual(find_decoration(img, LH, words, [], broad_strokes).caps, [], (rows, columns))
        broad_strokes = np.zeros(img.shape, bool)
        broad_strokes[200:291, 100:176] = True
        self.assertEqual(find_decoration(img, LH, words, [], broad_strokes).caps, [Box(100, 200, 76, 91)])

    def test_a_faint_stain_and_thin_strokes_are_left(self):
        self.assertEqual(self._find_caps(190), [])  # nearer to the paper than to the ink
        self.assertEqual(self._find_caps(110, has_broad_strokes=False), [])


class MissedTitleLetterTest(unittest.TestCase):
    def test_the_last_letter_of_a_title_is_no_ornament(self):
        """The Missale's "PIUS EPISCOPUS" had its last S twice: as text, and as a picture beside it."""
        img, words = _page()
        for n in range(6):
            cv2.rectangle(img, (200 + 60 * n, 600), (249 + 60 * n, 679), 0, -1)
        lines = [Line(f"l{y}", Box(100, y, 700, 32), [Word(t, b, c) for b, t, c in words if b.y == y])
                 for y in sorted({b.y for b, _, _ in words})]
        lines += [Line(f"k{k}", Box(100, 700 + 40 * k, 110, 32), [Word("verba", Box(100, 700 + 40 * k, 110, 32), 0.9)])
                  for k in range(3)]
        title_box = Box(200, 600, 290, 80)  # of five of its letters
        lines.append(Line("title", title_box, [Word("SCOPU", title_box, 0.9)]))
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gray.png", "bilevel.png"):
                cv2.imwrite(str(Path(tmp) / name), img)
            page = Page(0, 900, 1200, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[Region("text", RegionType.TEXT, Box(100, 200, 700, 620), lines=lines)])
            got, _, _ = decorate_page(page, LH, SimpleNamespace(read=lambda *_: None, candidates=lambda _: []),
                                      Workspace(Path(tmp)))
        title = next(line for r in got.regions for line in r.lines if line.id == "title")
        self.assertEqual(title.box, Box(200, 600, 350, 80))
        layer = next(r for r in got.regions if r.id.endswith("-decoration"))
        self.assertLess(layer.box.bottom, 600)  # it holds the drop cap alone


class LowCapTest(unittest.TestCase):
    """Two lines of small type, 34 pixels apart: an initial beside them is 1.5 line heights tall."""

    def draw_text(self, cap_x: int = 100, second_row_y: int = 239) -> tuple[np.ndarray, list[tuple[Box, str, float]]]:
        img = np.full((1200, 900), 255, np.uint8)
        words = []
        for x0, y0 in ((cap_x + 60, 205), (cap_x + 60, second_row_y - 4), (100, 273), (100, 307)):
            for x in range(x0, x0 + 560, 140):
                for letter_x in range(x, x + 110, 22):
                    cv2.rectangle(img, (letter_x, y0 + 8), (letter_x + 14, y0 + 26), 0, -1)
                words.append((Box(x, y0, 110, 32), "verba", 0.95))
        return img, words

    def find_caps(self, img: np.ndarray, words: list[tuple[Box, str, float]]) -> list[Box]:
        return find_decoration(img, LH, words, []).caps

    def add_number(self, img: np.ndarray, words: list[tuple[Box, str, float]], text: str = "1.") -> None:
        cv2.rectangle(img, (100, 213), (116, 231), 0, -1)
        words.append((Box(100, 207, 17, 30), text, 0.95))

    def test_a_cap_at_the_columns_edge(self):
        img, words = self.draw_text()
        cv2.rectangle(img, (100, 207), (144, 266), 0, -1)
        self.assertEqual(self.find_caps(img, words), [Box(100, 207, 45, 60)])

    def test_it_reaches_into_the_second_line(self):
        img, words = self.draw_text(second_row_y=255)
        cv2.rectangle(img, (100, 207), (144, 262), 0, -1)
        self.assertEqual(self.find_caps(img, words), [])

    def test_a_cap_after_its_paragraphs_number(self):
        img, words = self.draw_text(cap_x=135)
        cv2.rectangle(img, (135, 207), (179, 266), 0, -1)
        self.assertEqual(self.find_caps(img, words), [])  # nothing starts where it does
        for text, count in (("1.", 1), ("I.", 1), ("in", 0)):
            numbered_img, numbered_words = img.copy(), words.copy()
            self.add_number(numbered_img, numbered_words, text)
            self.assertEqual(len(self.find_caps(numbered_img, numbered_words)), count, text)

    def test_the_number_starts_where_lines_do(self):
        img, words = self.draw_text(cap_x=235)
        cv2.rectangle(img, (235, 207), (279, 266), 0, -1)
        cv2.rectangle(img, (200, 213), (216, 231), 0, -1)
        words.append((Box(200, 207, 17, 30), "1.", 0.95))
        words = [(box, text, confidence) for box, text, confidence in words if box.y < 260 or box.x > 300]
        self.assertEqual(self.find_caps(img, words), [])

    def test_letters_of_two_lines_that_touch_in_a_thin_place(self):
        img, words = self.draw_text()
        cv2.rectangle(img, (100, 207), (144, 230), 0, -1)
        cv2.rectangle(img, (120, 230), (126, 244), 0, -1)
        cv2.rectangle(img, (100, 244), (144, 266), 0, -1)
        self.assertEqual(self.find_caps(img, words), [])

    def test_a_blot_in_a_word_is_no_cap(self):
        img, words = self.draw_text()
        cv2.rectangle(img, (100, 207), (144, 266), 0, -1)
        touched_word = Box(40, 238, 65, 32)
        self.assertEqual(self.find_caps(img, [*words, (touched_word, "verba", 0.3)]), [])
        self.assertEqual(len(self.find_caps(img, [*words, (touched_word, "1D", 0.3)])), 1)  # a number and the cap

    def test_words_stand_beside_a_cap(self):
        img, words = self.draw_text()
        cv2.rectangle(img, (100, 207), (144, 266), 0, -1)
        self.assertEqual(self.find_caps(img, [w for w in words if w[0].y > 260 or w[0].x > 400]), [])

    def test_two_halves_of_a_letter_are_one_cap(self):
        img, words = self.draw_text()
        cv2.rectangle(img, (95, 207), (118, 266), 0, -1)
        cv2.rectangle(img, (123, 207), (146, 266), 0, -1)
        self.assertEqual(self.find_caps(img, words), [Box(95, 207, 52, 60)])

    def test_the_half_with_a_tail_is_no_cap_by_itself(self):
        """A Q in two halves, one of them as tall as taller initials."""
        img, words = self.draw_text()
        cv2.rectangle(img, (95, 207), (118, 266), 0, -1)
        cv2.rectangle(img, (123, 207), (146, 275), 0, -1)
        self.assertEqual(self.find_caps(img, words), [Box(95, 207, 52, 69)])

    def test_two_halves_as_tall_as_taller_initials_are_one_cap(self):
        img, words = self.draw_text()
        cv2.rectangle(img, (90, 203), (112, 275), 0, -1)
        cv2.rectangle(img, (120, 203), (146, 275), 0, -1)
        self.assertEqual(self.find_caps(img, words), [Box(90, 203, 57, 73)])

    def test_a_letter_among_an_ornaments_leaves_is_part_of_it(self):
        img, words = self.draw_text()
        cv2.rectangle(img, (100, 207), (144, 266), 0, -1)
        ink = np.where(img < 128, 255, 0).astype(np.uint8)
        for ornaments, count in (([], 1), ([Box(60, 150, 120, 200)], 0)):
            self.assertEqual(len(_find_low_caps(ink, np.zeros_like(ink), [], ornaments, LH, words, np.zeros_like(ink))),
                             count)

    def test_a_cap_after_a_number_under_an_ornaments_box_is_text(self):
        """The box of a vine in a frame's corner reaches over the number and the initial beside it."""
        img, words = self.draw_text(cap_x=135)
        cv2.rectangle(img, (135, 207), (179, 266), 0, -1)
        self.add_number(img, words)
        ink = np.where(img < 128, 255, 0).astype(np.uint8)
        vine, cap = Box(20, 40, 200, 220), Box(135, 207, 45, 60)
        for caps, ornaments, found in (([], [vine], [cap]), ([cap], [], []), ([cap], [vine], []), ([vine], [], []),
                                       ([], [cap], [])):
            self.assertEqual(_find_low_caps(ink, np.zeros_like(ink), caps, ornaments, LH, words, np.zeros_like(ink)),
                             found)

    def test_the_number_under_an_ornaments_box_is_no_part_of_it(self):
        img, words = self.draw_text(cap_x=135)
        cv2.rectangle(img, (135, 207), (179, 266), 0, -1)
        self.add_number(img, words)
        vine = np.array([(30, 420), (60, 300), (30, 200), (70, 120), (160, 70), (240, 100), (300, 60), (340, 90)])
        cv2.polylines(img, [vine.astype(np.int32)], False, 0, 14)
        decoration = find_decoration(img, LH, words, [])
        self.assertEqual(decoration.caps, [Box(135, 207, 45, 60)])
        self.assertTrue(decoration.ornaments[0].x < 100 and decoration.ornaments[0].bottom > 266)
        self.assertFalse(decoration.mask[213:232, 100:117].any())

    def test_a_cap_after_a_number_need_not_reach_the_second_row(self):
        for foot, is_found in ((250, True), (244, False)):
            for is_numbered in (True, False):
                img, words = self.draw_text(cap_x=135, second_row_y=262)
                cv2.rectangle(img, (135, foot - 56), (179, foot - 1), 0, -1)
                if is_numbered:
                    self.add_number(img, words)
                self.assertEqual(len(self.find_caps(img, words)), is_found and is_numbered, (foot, is_numbered))

    def test_a_bowl_that_broke_off_the_stem_belongs_to_the_cap(self):
        # 4 pixels away is the next letter
        for bowl_x, cap in ((158, Box(135, 207, 53, 60)), (161, Box(135, 207, 22, 60))):
            img, words = self.draw_text(cap_x=135)
            cv2.rectangle(img, (135, 207), (156, 266), 0, -1)
            cv2.rectangle(img, (bowl_x, 207), (bowl_x + 29, 236), 0, -1)
            cv2.rectangle(img, (bowl_x, 215), (bowl_x + 15, 228), 255, -1)
            self.add_number(img, words)
            self.assertEqual(self.find_caps(img, words), [cap])
        img, words = self.draw_text(cap_x=135)
        cv2.rectangle(img, (135, 207), (179, 266), 0, -1)
        cv2.rectangle(img, (181, 207), (200, 236), 0, -1)  # the letter right after a whole cap
        self.add_number(img, words)
        self.assertEqual(self.find_caps(img, words), [Box(135, 207, 45, 60)])

    def test_a_word_after_the_number_that_took_the_cap_in(self):
        img, words = self.draw_text(cap_x=135)
        cv2.rectangle(img, (135, 207), (179, 266), 0, -1)
        self.add_number(img, words)
        first_box = Box(135, 205, 170, 62)
        words = [(first_box, "Qverba", 0.95) if b == Box(195, 205, 110, 32) else (b, t, c) for b, t, c in words]
        lines = [Line(f"l{y}", Box(100, y, 660, 32), sorted((Word(t, b, c) for b, t, c in words
                                                              if abs(b.y - y) < 4), key=lambda w: w.box.x))
                 for y in (205, 235, 273, 307)]
        lines += [Line(f"k{k}", Box(100, 700 + 40 * k, 110, 40), [Word("verba", Box(100, 700 + 40 * k, 110, 32), 0.9)])
                  for k in range(9)]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gray.png", "bilevel.png"):
                cv2.imwrite(str(Path(tmp) / name), img)
            page = Page(0, 900, 1200, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[Region("text", RegionType.TEXT, Box(100, 200, 700, 860), lines=lines)])
            got, caps, _ = decorate_page(page, LH, SimpleNamespace(read=lambda *_: None, candidates=lambda _: []),
                                         Workspace(Path(tmp)))
        self.assertEqual([cap.box for cap in caps], [Box(135, 207, 45, 60)])
        self.assertEqual([r.lines[0].text for r in got.regions[:2]], ["1.", "Qverba verba verba verba"])
        self.assertEqual(got.regions[1].lines[0].words[0].box, Box(195, 213, 103, 19))


class TouchingLetterTest(unittest.TestCase):
    """A letter N right of the cap on the made page, on the first line's baseline, that a hairline joins to the cap."""

    def find(self, **shape: int) -> Decoration:
        img, words = self.draw_page(**shape)
        return find_decoration(img, LH, words, [])

    def draw_page(self, letter_bottom: int = 235, neck_thickness: int = 4, cap_bottom: int = 290, foot_width: int = 8,
                  letter_x: int = 184) -> tuple[np.ndarray, list[tuple[Box, str, float]]]:
        img, words = _page()
        img[200:240, 180:232] = 255  # in the place of the first word's first two letters
        img[295:340, 90:700] = 255
        words[0] = (Box(234, 205, 66, 32), "rba", 0.95)
        cv2.rectangle(img, (100, 200), (175, cap_bottom), 0, -1)
        cv2.rectangle(img, (176, 209), (letter_x - 1, 208 + neck_thickness), 0, -1)
        cv2.rectangle(img, (letter_x, 209), (letter_x + 27, 220), 0, -1)
        cv2.rectangle(img, (letter_x, 209), (letter_x + foot_width - 1, letter_bottom), 0, -1)
        cv2.rectangle(img, (letter_x + 20, 209), (letter_x + 27, 225), 0, -1)
        # the third line stands under the cap, and one like it above the first
        words = [word for word in words if word[0].y != 300]
        for left, top in ((190, 166), (100, cap_bottom + 10)):
            for x in range(left, 700, 22):
                cv2.rectangle(img, (x, top + 4), (x + 14, top + 30), 0, -1)
            words.append((Box(left, top, 600, 32), "verba", 0.95))
        return img, words

    def test_it_is_parted_from_the_cap(self):
        decoration = self.find()
        self.assertEqual(len(decoration.caps), 1)
        self.assertEqual((decoration.caps[0].x, decoration.caps[0].y, decoration.caps[0].h), (100, 200, 91))
        self.assertTrue(176 <= decoration.caps[0].right <= 184, decoration.caps[0])
        self.assertFalse(decoration.mask[205:240, 184:215].any())
        self.assertTrue(decoration.mask[200:291, 100:176].all())

    def test_a_long_arm_of_the_cap_stays_its_own(self):
        cap = self.find(letter_x=204).caps[0]
        self.assertTrue(204 - 0.35 * LH <= cap.right <= 204, cap)

    def test_a_part_of_the_cap_stays(self):
        whole_box = Box(100, 200, 112, 91)
        for name, shape in (("the arm of a T, below the baseline", {"letter_bottom": 241}),
                            ("one that ends above it", {"letter_bottom": 229}),
                            ("a broad stroke of the cap", {"neck_thickness": 12}),
                            ("one that stands on a point", {"foot_width": 5})):
            with self.subTest(name):
                self.assertEqual(self.find(**shape).caps, [whole_box])

    def test_the_bowl_of_a_low_initial_stays(self):
        for cap_height, is_parted in ((66, False), (70, True)):
            img, _ = self.draw_page(cap_bottom=199 + cap_height)
            letter = _find_touching_letter(Box(100, 200, 112, cap_height), 255 - img, LH)
            self.assertEqual(letter is not None, is_parted, cap_height)

    def test_a_tall_initial_is_a_picture_with_all_its_parts(self):
        self.assertEqual(self.find(cap_bottom=349).caps, [Box(100, 200, 112, 150)])


class SwallowedCapTest(unittest.TestCase):
    """A word beside a drop cap whose box, as it was read, reaches over the cap."""

    def _decorated(self, text: str, box: Box) -> tuple[list[Word], int]:
        img, words = _page()
        words = [(box, text, 0.95) if b == Box(190, 250, 110, 32) else (b, t, c) for b, t, c in words]
        lines = [Line(f"l{y}", Box(100, y, 700, 32), [Word(t, b, c) for b, t, c in words if abs(b.bottom - y - 32) < 9])
                 for y in (205, 250, 300)]
        lines += [Line(f"k{k}", Box(100, 700 + 40 * k, 110, 32), [Word("verba", Box(100, 700 + 40 * k, 110, 32), 0.9)])
                  for k in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("gray.png", "bilevel.png"):
                cv2.imwrite(str(Path(tmp) / name), img)
            page = Page(0, 900, 1200, 300.0, PageImages("gray.png", "gray.png", "bilevel.png"),
                        regions=[Region("text", RegionType.TEXT, Box(100, 200, 700, 620), lines=lines)])
            got, caps, _ = decorate_page(page, LH, SimpleNamespace(read=lambda *_: None, candidates=lambda _: []),
                                         Workspace(Path(tmp)))
        return got.regions[0].lines[1].words, len(caps)

    def test_the_word_ends_where_the_cap_does(self):
        words, caps = self._decorated("verba", Box(98, 198, 202, 92))
        self.assertEqual(caps, 1)
        self.assertEqual((words[0].text, words[0].box), ("verba", Box(190, 254, 103, 27)))
        self.assertEqual(words[1].box, Box(330, 250, 110, 32))

    def test_a_large_letter_that_the_word_needs_is_its_own(self):
        box = Box(98, 198, 202, 92)
        words, caps = self._decorated("Deverbales", box)
        self.assertEqual((words[0].box, caps), (box, 0))


class MisreadCapTest(unittest.TestCase):
    def test_only_words_at_the_cap_are_misreads_of_it(self):
        cap = Box(100, 200, 80, 90)
        self.assertTrue(_is_misread_cap(Word("Rl", Box(105, 205, 60, 80), 0.4), cap))
        self.assertTrue(_is_misread_cap(Word("REpleti", Box(102, 240, 200, 32), 0.3), cap))  # with the word beside it
        self.assertFalse(_is_misread_cap(Word("Quæsumus", Box(110, 700, 200, 40), 0.07),
                                         cap))  # far below, in its column
        self.assertFalse(_is_misread_cap(Word("Jerosólymis", Box(155, 260, 300, 40), 0.03), cap))  # beside it, touching

    def test_a_well_read_word_stays(self):
        for text in ("Oratio", "Ps.118."):
            self.assertFalse(_is_misread_cap(Word(text, Box(100, 190, 70, 40), 0.89), Box(100, 180, 80, 90)), text)


class InitialTest(unittest.TestCase):
    def test_with_initial(self):
        self.assertEqual(prepend_initial("Q", "Uos"), "Quos")
        self.assertEqual(prepend_initial("I", "N"), "In")
        self.assertEqual(prepend_initial("F", "RATRES"), "FRATRES")
        self.assertEqual(prepend_initial("A", "Doráte:"), "Adoráte:")

    def test_line_text_reads_whole(self):
        line = Line("l", Box(0, 0, 10, 10), [Word("Uos", Box(0, 0, 5, 5)), Word("tantis,", Box(6, 0, 4, 5))],
                    initial="Q")
        self.assertEqual(line.text, "Quos tantis,")


class CropperTest(unittest.TestCase):
    def test_a_picture_of_a_toned_gray_scan_stands_on_white(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            page = np.full((1600, 1200), 175, np.uint8)
            cv2.circle(page, (600, 800), 200, 40, 12)
            cv2.imwrite(str(root / "g.png"), page)
            scan = Page(0, 1200, 1600, 300.0, PageImages("g.png", gray="g.png"))
            out = AssetCropper().crop(scan, (300, 500, 600, 600), root / "r.png", Workspace(root))
            crop = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
            self.assertGreaterEqual(int(crop[0].min()), 250)
            self.assertLess(int(crop.min()), 80)

    def test_a_gray_page_that_is_white_already_is_cut_as_it_is(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            page = np.full((1600, 1200), 254, np.uint8)
            page[500:1100, 300:900] = np.random.default_rng(2).integers(60, 235, (600, 600), np.uint8)
            cv2.imwrite(str(root / "g.png"), page)
            scan = Page(0, 1200, 1600, 300.0, PageImages("g.png", gray="g.png"))
            out = AssetCropper().crop(scan, (250, 450, 700, 700), root / "r.png", Workspace(root))
            self.assertTrue(np.array_equal(cv2.imread(str(out), cv2.IMREAD_GRAYSCALE), page[450:1150, 250:950]))

    def test_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.full((100, 80), 200, np.uint8)
            img[10:30, 20:50] = 0
            cv2.imwrite(str(root / "gray.png"), img)
            page = Page(0, 80, 100, 300.0, PageImages(master="gray.png", gray="gray.png"))
            out = AssetCropper().crop(page, (20, 10, 30, 20), root / "out" / "r.png", Workspace(root))
            crop = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(crop.shape, (20, 30))
            self.assertEqual(int(crop.max()), 0)


if __name__ == "__main__":
    unittest.main()
