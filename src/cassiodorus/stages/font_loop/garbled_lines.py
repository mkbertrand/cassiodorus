"""Lines whose text is not what is printed there: they become pictures of the print.

A reader makes letters of whatever stands in a line's place: of a small ornament under a heading ("os GERN" in the 1852
Missale), of handwriting, of a formula, of a figure that hardly took the ink. It is hardly ever sure of such a line, but
neither is it of a rare name in small type. The book's own fonts tell the two apart: the letters of a right reading,
drawn, cover the print. So a line of which no word was read well, and most of whose words look nothing like the print,
loses its text here, and its ink goes into a layer of the page, as other print that nobody could read does.

On 64 training books no word was read well in 57 lines whose words can be drawn. 22 are garbled by this, and all of them
are: formulas, shelf marks written by hand, Chinese characters, stains, half-printed page numbers. The words of the
others miss the scan by less than half of its ink, and most are right or nearly so.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Font, Line, Page, Region
from cassiodorus.shared.model.ink_claims import find_page_pieces
from cassiodorus.shared.model.line_measures import measure_book_line_height, measure_page_line_height
from cassiodorus.stages.complete_read.unclaimed_print import find_dark_pieces
from cassiodorus.stages.special_blocks.page_decoration import build_ink_region
from .word_check import measure_word_distances

log = logging.getLogger(__name__)
MAX_GARBLED_WORD_CONFIDENCE = 0.5  # the readers' confidence below which a word was not read well
# a word looks nothing like the print from this distance on, as a share of the scan's ink; and the share of the width of
# a line's words that such words have in a garbled line
MIN_GARBLED_WORD_DISTANCE_SHARE, MIN_GARBLED_WIDTH_SHARE = 0.5, 0.5
LAYER_NAME, LAYER_REASON = "garbled", "print whose reading does not look like it"


def replace_garbled_lines(book: Book, fonts: list[Font], workspace: Workspace, workers: int = 1) -> int:
    """Takes the garbled lines out of the text and puts their ink into a layer of their page; returns how many."""
    doubtful_lines = [(page, line) for page in book.pages for region in page.regions if _is_set_as_text(region)
                      for line in region.lines if _has_no_well_read_word(line)]
    placed_words = [(page, line, word_idx) for page, line in doubtful_lines for word_idx in range(len(line.words))]
    distances = iter(measure_word_distances(book, fonts, placed_words, workspace, workers))
    lines_by_page: dict[int, tuple[Page, list[Line]]] = {}
    for page, line in doubtful_lines:
        if _is_garbled(line, list(itertools.islice(distances, len(line.words)))):
            lines_by_page.setdefault(page.index, (page, []))[1].append(line)
            log.debug("garbled: p%d %s %r", page.index, line.id, " ".join(w.text for w in line.words))
    line_height = measure_book_line_height(book) if lines_by_page else 0
    for page, lines in lines_by_page.values():
        _move_into_layer(page, lines, measure_page_line_height(page, line_height), workspace)
    garbled_count = sum(len(lines) for _, lines in lines_by_page.values())
    log.info("garbled lines: %d of %d without a well-read word", garbled_count, len(doubtful_lines))
    return garbled_count


def _move_into_layer(page: Page, garbled_lines: list[Line], line_height: float, workspace: Workspace) -> None:
    """The page without the lines, in place, and with their print as a layer: what no other word and no image holds, and
    is as dark as letters are, not a stain."""
    garbled_ids = {id(line) for line in garbled_lines}
    regions = []
    for region in page.regions:
        kept_lines = [line for line in region.lines if id(line) not in garbled_ids]
        if len(kept_lines) == len(region.lines):
            regions.append(region)
        elif kept_lines:
            regions.append(replace(region, lines=kept_lines))
    page.regions = regions
    pieces = find_page_pieces(page, workspace.root, line_height)
    gray = cv2.imread(str(workspace.to_absolute(page.images.gray)), cv2.IMREAD_GRAYSCALE) if page.images.gray else None
    if pieces is None or gray is None or gray.shape != pieces.labels.shape:
        return
    is_loose = ~(pieces.text | pieces.image | pieces.dirt) & find_dark_pieces(pieces, gray)
    is_loose[0] = False  # the paper
    x, y = pieces.centers.T
    is_speck, is_shown = pieces.specks(line_height), np.zeros(len(is_loose), bool)
    for box in (line.box for line in garbled_lines):
        is_of_line = is_loose & (x >= box.x) & (x < box.right) & (y >= box.y) & (y < box.bottom)
        if (is_of_line & ~is_speck).any():  # else dust, or scraps of the letters beside it
            is_shown |= is_of_line
    layer = build_ink_region(page, np.where(is_shown[pieces.labels], 255, 0).astype(np.uint8), workspace, LAYER_NAME,
                             LAYER_REASON, stage_name="font_loop")
    if layer is not None:
        page.regions.append(layer[0])


def _is_set_as_text(region: Region) -> bool:
    return region.type in TEXT_REGIONS and region.fallback_image is None and region.table is None


def _has_no_well_read_word(line: Line) -> bool:
    return (bool(line.words) and not line.initial
            and all(word.confidence < MAX_GARBLED_WORD_CONFIDENCE for word in line.words))


def _is_garbled(line: Line, distances: list[float | None]) -> bool:
    """Whether most of what the line's words cover is unlike them. distances: of the words; None where not known."""
    widths = [(word.box.w, distance) for word, distance in zip(line.words, distances) if distance is not None]
    garbled_width = sum(width for width, distance in widths if distance >= MIN_GARBLED_WORD_DISTANCE_SHARE)
    return garbled_width > 0 and garbled_width >= MIN_GARBLED_WIDTH_SHARE * sum(width for width, _ in widths)
