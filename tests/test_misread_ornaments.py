"""Ornaments read as a letter or two leave the text (stages/complete_read/misread_ornaments.py)."""

import unittest

from cassiodorus.shared.model import (Book, Box, Cell, Line, Page, PageImages, Region, RegionType, Table, Word,
                                      find_enclosing_box)
from cassiodorus.stages.complete_read.misread_ornaments import drop_misread_ornaments


def _drop(*lines: list[tuple[str, float, int, int]], **region_fields) -> list[str]:
    """What is left of lines whose words are given as (text, confidence, width, height)."""
    built = []
    for line_idx, words in enumerate(lines):
        placed = [Word(text, Box(700 * n, 100 * line_idx, w, h), confidence)
                  for n, (text, confidence, w, h) in enumerate(words)]
        built.append(Line(f"l{line_idx}", find_enclosing_box([w.box for w in placed]), placed))
    regions = [Region(f"r{n}", RegionType.TEXT, line.box, [line], **region_fields) for n, line in enumerate(built)]
    page = Page(0, 2000, 2000, 300, PageImages(""), regions=regions)
    left = drop_misread_ornaments(Book("b", "b", "b", pages=[page])).pages[0].regions
    assert all(region.lines for region in left)
    return [line.text for region in left for line in region.lines]


class MisreadOrnamentsTest(unittest.TestCase):
    def test_a_letter_over_a_wide_ornament_goes(self):
        self.assertEqual(_drop([("OE", 0.31, 580, 85)], [("Psal.", 0.9, 90, 40), ("a", 0.4, 460, 23)]), ["Psal."])

    def test_print_stays(self):
        for word in (("213", 0.97, 327, 31), ("OE", 0.31, 90, 45), ("peccátis", 0.2, 180, 40), ("—", 0.3, 200, 6)):
            self.assertEqual(_drop([word]), [word[0]])

    def test_a_line_that_goes_leaves_its_tables_entry(self):
        lines = [Line(name, box, [Word(text, box, 0.4)]) for name, text, box in (
            ("wide", "a", Box(0, 0, 460, 23)), ("kept", "Psal.", Box(0, 100, 90, 40)), ("last", "a", Box(0, 160, 460, 23)))]
        table = Table([0.0, 500.0], [0.0, 150.0, 190.0], cells=[Cell(0, 0, ["wide", "kept"]), Cell(1, 0, ["last"])])
        page = Page(0, 2000, 2000, 300, PageImages(""),
                    regions=[Region("t", RegionType.TEXT, Box(0, 0, 500, 150), lines, table=table)])
        region = drop_misread_ornaments(Book("b", "b", "b", pages=[page])).pages[0].regions[0]
        self.assertEqual((region.table.cells, [line.id for line in region.lines]), ([Cell(0, 0, ["kept"])], ["kept"]))

    def test_a_block_kept_as_an_image_is_left_alone(self):
        self.assertEqual(_drop([("OE", 0.31, 580, 85)], fallback_image=""), ["OE"])


if __name__ == "__main__":
    unittest.main()
