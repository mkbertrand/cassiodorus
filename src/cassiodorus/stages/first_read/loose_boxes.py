"""Words whose boxes hold more than the word: the ink of an ornament or of the rows above and below.

Tesseract sometimes gives a word a box that reaches over the vine below a heading, or into the next row. All ink in a
word's box counts as read, so the vine was neither text nor an image: it was gone. Such a box is cut to the word: ink
that empty rows part from the letters, by more than an accent or a cedilla stands off, is not the word's.

What a word gives up is free ink again: stage 4 finds the ornaments in it, and stage 5 reads the rest.
Sizes are in units of the page's text line height or of the word's own letters.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Line, Page, Region, Word, find_enclosing_box
from cassiodorus.shared.model.line_measures import measure_book_line_height, measure_page_line_height

MIN_LOOSE_BOX_LINE_HEIGHTS = 1.25  # height of a word's box from which it is looked at
# height of the empty rows, in heights of the word's letters, that part other ink from it (the accent of a capital
# stands 0.1 to 0.2 above it)
MIN_EMPTY_ROWS_LETTER_HEIGHTS = 0.3
MIN_LETTER_HEIGHT_LINE_HEIGHTS = 0.3  # lower ink is a rule, however long, or a strip of a word (read_dirt.py)


def fit_word_boxes(book: Book, workspace: Workspace, workers: int) -> Book:
    """The book with every word's box around that word alone."""
    book_line_height = measure_book_line_height(book)
    return replace(book, pages=map_pages(
        workers, "word boxes", book.pages,
        lambda page: _fit_page(page, measure_page_line_height(page, book_line_height), workspace)))


def _fit_page(page: Page, line_height: float, workspace: Workspace) -> Page:
    if line_height <= 0:
        return page
    is_ink: np.ndarray | None = None
    regions: list[Region] = []
    for region in page.regions:
        if region.type not in TEXT_REGIONS or region.fallback_image is not None or not region.lines:
            regions.append(region)
            continue
        lines = []
        for line in region.lines:
            if page.images.bilevel and any(_is_loose(word, line_height) for word in line.words):
                if is_ink is None:
                    is_ink = _load_ink(page, workspace)
                line = _replace_words(line, [cut_to_letters(word, is_ink, line_height) if _is_loose(word, line_height)
                                             else word for word in line.words])
            lines.append(line)
        regions.append(replace(region, lines=lines))
    return replace(page, regions=regions)


def cut_to_letters(word: Word, is_ink: np.ndarray, line_height: float) -> Word:
    """The word without the rows of its box that empty rows part from its letters. Its letters are where most ink is,
    but for rules."""
    box = word.box
    inks = is_ink[max(box.y, 0):box.bottom, max(box.x, 0):box.right].sum(axis=1)
    inked_rows = np.flatnonzero(inks)
    if len(inked_rows) < 2:
        return word
    # stretches of rows without an empty one among them
    starts = np.flatnonzero(np.diff(inked_rows, prepend=-2) > 1)
    bands = [(int(rows[0]), int(rows[-1]) + 1) for rows in np.split(inked_rows, starts[1:])]
    letter_bands = [i for i, (y, bottom) in enumerate(bands)
                    if bottom - y >= MIN_LETTER_HEIGHT_LINE_HEIGHTS * line_height]
    if not letter_bands:
        return word
    first = last = max(letter_bands, key=lambda i: inks[bands[i][0]:bands[i][1]].sum())
    min_gap = MIN_EMPTY_ROWS_LETTER_HEIGHTS * (bands[first][1] - bands[first][0])
    while first > 0 and bands[first][0] - bands[first - 1][1] < min_gap:
        first -= 1
    while last < len(bands) - 1 and bands[last + 1][0] - bands[last][1] < min_gap:
        last += 1
    if first == 0 and last == len(bands) - 1:
        return word
    top = max(box.y, 0)
    y, bottom = top + bands[first][0] if first else box.y, top + bands[last][1] if last < len(bands) - 1 else box.bottom
    return replace(word, box=Box(box.x, y, box.w, bottom - y),
                   glyphs=[replace(g, box=_clip_rows(g.box, y, bottom)) for g in word.glyphs])


def _replace_words(line: Line, words: list[Word]) -> Line:
    """The line with these words, in a box that fits them if the old one fitted the old words."""
    old_box = find_enclosing_box([word.box for word in line.words])
    new_box = find_enclosing_box([word.box for word in words])
    y = new_box.y if line.box.y >= old_box.y else line.box.y
    bottom = new_box.bottom if line.box.bottom <= old_box.bottom else line.box.bottom
    x = new_box.x if line.box.x >= old_box.x else line.box.x
    right = new_box.right if line.box.right <= old_box.right else line.box.right
    return replace(line, words=words, box=Box(x, y, right - x, bottom - y))


def _load_ink(page: Page, workspace: Workspace) -> np.ndarray:
    bilevel = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
    if bilevel is None:
        raise RuntimeError(f"page {page.index}: no black-and-white image")
    return bilevel < 128


def _is_loose(word: Word, line_height: float) -> bool:
    return word.box.h > MIN_LOOSE_BOX_LINE_HEIGHTS * line_height and any(c.isalnum() for c in word.text)


def _clip_rows(box: Box, top: int, bottom: int) -> Box:
    """The box without what lies above and below; one that lies wholly there gets all of the rows between."""
    y, box_bottom = max(box.y, top), min(box.bottom, bottom)
    return Box(box.x, y, box.w, box_bottom - y) if box_bottom > y else Box(box.x, top, box.w, bottom - top)
