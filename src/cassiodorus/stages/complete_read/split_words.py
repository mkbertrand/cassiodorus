"""Words whose box holds only the start of their print, beside the rest of it as a word of its own.

A reader knows the whole word though its box ends early. The rest of the print then belongs to no word, is read again,
and the book has "deleátur. eátur." or a running head "Festa Festa". Such a pair is known by its widths: the
first word is far too narrow for its letters, and both together are as wide as those letters should be. Words that are
printed twice ("etc. etc.") are each as wide as they should be."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from cassiodorus.shared.model import Box, Line, Word, find_enclosing_box

MIN_LETTERS = 3  # of a word whose width is judged: of fewer, one letter's shape decides
MAX_HEAD_WIDTH_SHARE = 0.7  # share of the width its letters should take that the box of a word's start has, at most...
JOINED_WIDTH_SHARES = (0.8, 1.3)  # ...and that both boxes together have
MAX_ROW_OFFSET_SHARE = 0.35  # share of a usual line's height between the middles of words of two lines, at most
THIN_LETTERS = frozenset("iíìïjltfrI1.,:;'’!|()[]-")
THIN_LETTER_WIDTH = 0.5  # of a usual letter's
MIN_WORDS_FOR_LINE_WIDTH = 3  # other words of a line that tell how wide its letters are; with fewer, the page's do
MIN_WORDS_FOR_PAGE_WIDTH = 20


@dataclass(frozen=True)
class SplitWord:
    head: Word  # with the whole word's text, and a box that ends too early
    head_line: Line
    tail: Word  # the rest of the print, with its last letters as text, or all of them
    box: Box  # of both


def find_split_words(lines: list[Line], usual_height: float) -> list[SplitWord]:
    """The words of a page's upright lines that are split so. usual_height: of the lines."""
    placed_words = [(word, line) for line in lines for word in line.words if to_letters(word)]
    letter_widths = {id(word): word.box.w / _count_letter_widths(word) for word, _ in placed_words
                     if len(to_letters(word)) >= MIN_LETTERS}
    if len(letter_widths) < MIN_WORDS_FOR_PAGE_WIDTH:
        return []
    page_letter_width = median(letter_widths.values())
    split_words: list[SplitWord] = []
    joined_ids: set[int] = set()
    for word, line in placed_words:
        if id(word) not in letter_widths or id(word) in joined_ids:
            continue
        neighbour_widths = [letter_widths[id(other)] for other in line.words
                            if other is not word and id(other) in letter_widths]
        letter_width = (median(neighbour_widths) if len(neighbour_widths) >= MIN_WORDS_FOR_LINE_WIDTH
                        else page_letter_width)
        due_width = letter_width * _count_letter_widths(word)
        if word.box.w > MAX_HEAD_WIDTH_SHARE * due_width:
            continue
        for other_word, other_line in placed_words:
            if (id(other_word) not in joined_ids and _is_rest_of(other_word, word)
                    and (other_line is line or _are_in_one_row(word, other_word, usual_height))):
                box = find_enclosing_box([word.box, other_word.box])
                if JOINED_WIDTH_SHARES[0] <= box.w / due_width <= JOINED_WIDTH_SHARES[1]:
                    split_words.append(SplitWord(word, line, other_word, box))
                    joined_ids |= {id(word), id(other_word)}
                    break
    return split_words


def to_letters(word: Word) -> str:
    """A word's letters and figures, whatever their case."""
    return "".join(c for c in word.text.casefold() if c.isalnum())


def _is_rest_of(tail: Word, head: Word) -> bool:
    """Whether a word stands to the right of another's start and has its last letters, or all."""
    return tail is not head and tail.box.x > head.box.x and to_letters(head).endswith(to_letters(tail))


def _are_in_one_row(word: Word, other_word: Word, usual_height: float) -> bool:
    box, other_box = word.box, other_word.box
    row_offset = abs(box.y + box.h / 2 - other_box.y - other_box.h / 2)
    return row_offset <= MAX_ROW_OFFSET_SHARE * max(min(box.h, other_box.h), usual_height)


def _count_letter_widths(word: Word) -> float:
    """How many usual letters a word is as wide as."""
    return sum(THIN_LETTER_WIDTH if c in THIN_LETTERS else 1 for c in word.text)
