"""Letters at the ends of a title's words that the reader left out.

Tesseract read "EPISCOPU" for a missal's "EPISCOPUS", in a box that ends before the "S". So large a letter that is in
no word passes for an ornament: it was shown as a picture beside the word, which the second reader had completed by
then. A piece of ink as high as the word's capitals, level with them and a letter's gap away, is one of its letters. The
word's box takes it in; what it reads is left to the second reader, which sees the whole line.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.model import TEXT_REGIONS, Box, Line, Page, Word, find_enclosing_box

MIN_TITLE_HEIGHT_LINE_HEIGHTS = 1.5  # a lower letter is not taken for an ornament
MIN_LETTERS_OF_TITLE_WORD = 3
MAX_HEIGHT_DIFFERENCE_SHARE = 0.12  # share of the word's height by which the letter is higher or lower, or stands so
MIN_MAX_WIDTH_SHARE = 0.1, 1.5  # share of that height that the letter is wide
MAX_LETTER_GAP_SHARE = 0.3  # share of that height between the word and the letter; words stand farther apart


def take_in_missed_letters(page: Page, ink: np.ndarray, line_height: float) -> Page:
    """The page with the words of its titles in boxes that hold the letter beside them that is in no word."""
    words = [word for region in page.regions if region.type in TEXT_REGIONS for line in region.lines
             for word in line.words]
    title_words = [word for word in words if _is_title_word(word, line_height)]
    if not title_words:
        return page
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    min_height = (1 - MAX_HEIGHT_DIFFERENCE_SHARE) * MIN_TITLE_HEIGHT_LINE_HEIGHTS * line_height
    pieces = [box for x, y, w, h, _ in stats[1:][stats[1:, cv2.CC_STAT_HEIGHT] >= min_height].tolist()
              if not any(_is_in_word(box := Box(x, y, w, h), word.box) for word in words)]
    new_words = {}
    for word in title_words:
        missed_letters = [piece for piece in pieces if _is_letter_beside(piece, word.box)]
        if missed_letters:
            new_words[id(word)] = _widen_word(word, find_enclosing_box([word.box, *missed_letters]))
    if not new_words:
        return page
    return replace(page, regions=[replace(region, lines=[_replace_words(line, new_words) for line in region.lines])
                                  for region in page.regions])


def _is_title_word(word: Word, line_height: float) -> bool:
    """Whether it is in capitals larger than the text; the box of one in small letters is often wrong, not large."""
    return (word.text.isupper() and sum(map(str.isalpha, word.text)) >= MIN_LETTERS_OF_TITLE_WORD
            and word.box.h > MIN_TITLE_HEIGHT_LINE_HEIGHTS * line_height)


def _is_in_word(piece: Box, word_box: Box) -> bool:
    """Whether most of a piece of ink is in a word's box."""
    shared_width = min(piece.right, word_box.right) - max(piece.x, word_box.x)
    shared_height = min(piece.bottom, word_box.bottom) - max(piece.y, word_box.y)
    return 2 * shared_width > piece.w and 2 * shared_height > piece.h


def _is_letter_beside(piece: Box, word_box: Box) -> bool:
    max_difference = MAX_HEIGHT_DIFFERENCE_SHARE * word_box.h
    min_width, max_width = (share * word_box.h for share in MIN_MAX_WIDTH_SHARE)
    return (abs(piece.h - word_box.h) <= max_difference and abs(piece.y - word_box.y) <= max_difference
            and min_width <= piece.w <= max_width
            and max(piece.x - word_box.right, word_box.x - piece.right) <= MAX_LETTER_GAP_SHARE * word_box.h)


def _widen_word(word: Word, box: Box) -> Word:
    """The word in a wider box, which its first and last letters fill."""
    glyphs = list(word.glyphs)
    if glyphs:
        first, last = glyphs[0].box, glyphs[-1].box
        glyphs[0] = replace(glyphs[0], box=Box(box.x, first.y, first.right - box.x, first.h))
        last_left = glyphs[-1].box.x
        glyphs[-1] = replace(glyphs[-1], box=Box(last_left, last.y, box.right - last_left, last.h))
    return replace(word, box=box, glyphs=glyphs)


def _replace_words(line: Line, new_words: dict[int, Word]) -> Line:
    if not any(id(word) in new_words for word in line.words):
        return line
    words = [new_words.get(id(word), word) for word in line.words]
    return replace(line, words=words, box=find_enclosing_box([word.box for word in words]))
