"""Ornaments that were read as a letter or two and that neither reader corrected.

A cross between scrolls, 580 pixels by 85, stood as "OE" at the head of a page of a missal of 1852: made of many small
pieces, it is no ornament to stage 4, and its ink counted as read. No letter is three times as wide as it is high.
Figures of a table may seem so where the first reader lost all but one of them ("0" for "15.0"), so this waits until the
second reader has read the line too, and it was not sure of what it saw either. The ink is kept as an image after that
(unclaimed_print.py).
"""

from __future__ import annotations

from dataclasses import replace

from cassiodorus.shared.model import TEXT_REGIONS, Book, Page, Region, Word

MIN_ORNAMENT_CHARACTER_WIDTH_HEIGHTS = 3.0  # width of a character, in heights of its box, that no letter has...
MAX_ORNAMENT_CONFIDENCE = 0.65  # ...unless it was read with more confidence than this: widely spaced figures


def drop_misread_ornaments(book: Book) -> Book:
    """The book without the words that are ornaments."""
    return replace(book, pages=[_drop_from_page(page) for page in book.pages])


def is_misread_ornament(word: Word) -> bool:
    return (word.confidence < MAX_ORNAMENT_CONFIDENCE and any(c.isalnum() for c in word.text)
            and word.box.w >= MIN_ORNAMENT_CHARACTER_WIDTH_HEIGHTS * word.box.h * len(word.text))


def _drop_from_page(page: Page) -> Page:
    if not any(is_misread_ornament(word) for region in page.regions for line in region.lines for word in line.words):
        return page
    regions: list[Region] = []
    for region in page.regions:
        if region.type in TEXT_REGIONS and region.fallback_image is None and region.lines:
            lines = [replace(line, words=[w for w in line.words if not is_misread_ornament(w)]) for line in region.lines]
            lines = [line for line in lines if line.words]
            if not lines:
                continue
            region = replace(region, lines=lines)
        regions.append(region)
    return replace(page, regions=regions)
