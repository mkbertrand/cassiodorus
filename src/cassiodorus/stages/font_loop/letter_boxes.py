"""The boxes of a short line's letters, measured on their own ink.

A line's size of type is told by the height of its small letters (type_sizes.py). In a long line it does not matter that
some boxes are wrong. In a short one of large or red type the reader's boxes are often shifted along the word: in the
Missale's "Introitus. Isaiæ 9." the I has a box 9 pixels high and a u one of 33. Such a line told nothing, and got the
size of the small line above it.

Where a word has as many pieces of ink standing on its line as it has letters, each piece is a letter, and its box is
that of the piece with the dot or accent above it. Where letters touch or are broken the numbers differ, and the word
keeps the reader's boxes. So it does where two such faults make up for each other, as in faint red print: then the
small letters are not all of one height, or the tall ones no higher than they are."""

from __future__ import annotations

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Glyph, Line, Word
from .type_sizes import MIN_TALL_TO_SMALL_RATIO, SMALL_LETTERS, TALL_LETTERS, measure_small_height

MIN_PIECE_HEIGHT_SHARE = 0.4  # height of a letter's piece of ink, as a share of the word's highest
MIN_PIECE_PIXELS = 4  # of ink: less is noise
MAX_SMALL_HEIGHT_RATIO = 1.25  # highest over lowest of a word's small letters: round ones stand out a little
MAX_FIGURE_BOX_RATIO = 1.4  # height of a figure's box over that of its ink: a higher one took in ink of another line


def fit_letter_boxes(book: Book, workspace: Workspace) -> int:
    """Give the letters of every line whose small letters are too few or uneven to be measured, and the figures of page
    numbers where a box is much too high, the boxes of their own ink, in place. Returns the number of words that got
    them. (Other figures keep the reader's boxes, which are 1 or 2 pixels higher than the ink, as are those that they
    are compared with: seven of the Missale's page numbers came out smaller than the others.)"""
    fitted_count = 0
    for page in book.pages:
        words = [word for region in page.regions if region.type in TEXT_REGIONS and region.fallback_image is None
                 for line in region.lines if _is_unmeasured(line) for word in line.words]
        if not words or not page.images.bilevel:
            continue
        image = cv2.imread(str(workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        for word in words:
            letters, boxes = _select_letters(word), find_letter_boxes(image < 128, word)
            if boxes is None or word.text.isdecimal() and all(
                    glyph.box.h <= MAX_FIGURE_BOX_RATIO * box.h for glyph, box in zip(letters, boxes)):
                continue
            for glyph, box in zip(letters, boxes):
                glyph.box = box
            fitted_count += 1
    return fitted_count


def find_letter_boxes(ink: np.ndarray, word: Word,
                      min_height_share: float = MIN_PIECE_HEIGHT_SHARE) -> list[Box] | None:
    """The box of each letter and figure of a word on a page's ink, or None where its pieces do not tell.
    min_height_share: height of a letter's piece, as a share of the word's highest."""
    letters, left, top = _select_letters(word), max(word.box.x, 0), max(word.box.y, 0)
    crop = ink[top:word.box.bottom, left:word.box.right]
    if len(letters) < 2 or not crop.size:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    pieces = [Box(*(int(v) for v in row[:4])) for row in stats[1:] if row[cv2.CC_STAT_AREA] >= MIN_PIECE_PIXELS]
    highest = max((piece.h for piece in pieces), default=0)
    standing = [piece for piece in pieces if piece.h >= min_height_share * highest]
    if len(standing) != len(letters):
        return None
    middle_row = float(np.median([piece.y + piece.h / 2 for piece in standing]))
    if not all(piece.y <= middle_row < piece.bottom for piece in standing):
        return None
    boxes = []
    for piece in sorted(standing, key=lambda piece: piece.x):
        marks = [mark for mark in pieces if mark.h < min_height_share * highest and mark.bottom <= piece.y
                 and piece.x <= mark.x + mark.w / 2 <= piece.right]
        y = min([piece.y, *(mark.y for mark in marks)])
        boxes.append(Box(left + piece.x, top + y, piece.w, piece.bottom - y))
    return boxes if _have_letter_heights(letters, [box.h for box in boxes]) else None


def _is_unmeasured(line: Line) -> bool:
    has_small_letters = any(glyph.text in SMALL_LETTERS for word in line.words for glyph in word.glyphs)
    return has_small_letters and not measure_small_height(line)[1] or line.text.strip().isdecimal()


def _have_letter_heights(letters: list[Glyph], heights: list[int]) -> bool:
    """Whether a word's small letters are about as high as each other, and its tall ones higher."""
    small_heights = [height for glyph, height in zip(letters, heights) if glyph.text in SMALL_LETTERS]
    tall_heights = [height for glyph, height in zip(letters, heights) if glyph.text in TALL_LETTERS]
    return (not small_heights or max(small_heights) <= MAX_SMALL_HEIGHT_RATIO * min(small_heights)
            and min(tall_heights, default=np.inf) >= MIN_TALL_TO_SMALL_RATIO * float(np.median(small_heights)))


def _select_letters(word: Word) -> list[Glyph]:
    return [glyph for glyph in word.glyphs if glyph.text.isalnum()]
