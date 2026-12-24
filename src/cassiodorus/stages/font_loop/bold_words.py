"""Which words of a book are printed in bold.

A word's weight is the width of its strokes against its x-height (text_styles.py measures it). Against the usual weight of
its size of type and of its page, the words of one face spread by 4 to 6%. How heavy bold is differs: 1.7 times the text's
weight in one book, 1.24 times in a breviary of 1888, whose headings a fixed limit of 1.4 missed. So the limit follows
the book's own spread, and since single words of plain text are that heavy by chance, bold is a stretch of words with
some letters in it. Where a book has enough of them, their weight is known, and whole lines nearer to it than to the
text's are bold too.

Enough is a share of the book's words, for chance and blots make some in many books, and more in a longer one. But those
stand singly in lines of the text's weight, where headings and other bold type mostly fill a line. So a hundred words in
lines that are bold from end to end are enough in a book of any length. (The 1852 Missale prints its station lines in
bold: 565 words, 511 of them in such lines, among 286,227.)
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterator
from itertools import groupby

import numpy as np

from cassiodorus.shared.model import Line, Word

MIN_BOLD_SPREADS = 4.5  # times the spread of the book's words that a bold word is heavier than usual...
MIN_MAX_BOLD_WEIGHT_RATIO = 1.17, 1.4  # ...within these bounds, times the usual weight
MIN_BOLD_LINE_SPREADS = 2.5  # the same for a whole line, once the weight of the book's bold is known
MIN_BOLD_WORDS_SHARE = 0.002  # share of a book's words that bold needs to be a face of its own: fewer may be blots...
MIN_WORDS_OF_BOLD_LINES = 100  # ...unless so many words stand in lines that are bold from end to end
MIN_BOLD_LETTERS = 6  # letters and figures that a stretch of bold words has together
MIN_WORDS_FOR_PAGE_WEIGHT = 20  # words that tell how heavily a page is inked...
# ...and how light or heavy, against the book, it can be: beyond that its type is bold
MIN_MAX_PAGE_WEIGHT_RATIO = 0.7, 1.3
MIN_WORDS_FOR_USUAL_WEIGHT = 30  # words in capitals and figures alone that tell their own usual weight in a size
QUARTILES_TO_SPREAD_RATIO = 1.35  # between the quartiles of a normal distribution lie so many of its spreads


def find_bold_words(lines_by_page: list[list[Line]], weights: dict[int, float], size_by_word: dict[int, int],
                    min_support: int) -> set[int]:
    """The bold words of a book, by id(). weights: of the words long enough to be measured; size_by_word: each one's
    size of type; min_support: words that any style needs."""
    relative_weights = _compare_with_usual(lines_by_page, weights, size_by_word)
    if not relative_weights:
        return set()
    low, high = np.percentile(list(relative_weights.values()), (25, 75))
    spread = (high - low) / QUARTILES_TO_SPREAD_RATIO
    min_weight = min(max(1 + MIN_BOLD_SPREADS * spread, MIN_MAX_BOLD_WEIGHT_RATIO[0]), MIN_MAX_BOLD_WEIGHT_RATIO[1])
    lines = [line for lines in lines_by_page for line in lines]
    bold_words = {id(word) for line in lines for stretch in _find_heavy_stretches(line, relative_weights, min_weight)
                  for word in stretch}
    if not has_bold_face(lines, bold_words, len(weights), min_support):
        return bold_words
    usual_bold_weight = statistics.median(relative_weights[i] for i in bold_words if i in relative_weights)
    min_line_weight = max(1 + MIN_BOLD_LINE_SPREADS * spread, (1 + usual_bold_weight) / 2)
    for line in lines:
        if not any(id(word) in bold_words for word in line.words) and _is_heavy(line.words, relative_weights,
                                                                                min_line_weight):
            bold_words.update(id(word) for word in line.words)
    return bold_words


def has_bold_face(lines: list[Line], bold_words: set[int], measured_word_count: int, min_support: int) -> bool:
    """Whether the words found bold are enough to show that the book has a bold face, and are not blots."""
    if len(bold_words) < min_support:
        return False
    if len(bold_words) >= MIN_BOLD_WORDS_SHARE * measured_word_count:
        return True
    bold_line_words = sum(len(line.words) for line in lines if all(id(word) in bold_words for word in line.words))
    return bold_line_words >= MIN_WORDS_OF_BOLD_LINES


def _compare_with_usual(lines_by_page: list[list[Line]], weights: dict[int, float],
                        size_by_word: dict[int, int]) -> dict[int, float]:
    """Each word's weight against what is usual for its size and kind and for its page. Capitals and figures have
    thicker strokes than small letters."""
    pages = [[word for line in lines for word in line.words if id(word) in weights] for lines in lines_by_page]
    weights_by_kind: dict[tuple[int, bool], list[float]] = defaultdict(list)
    weights_by_size: dict[int, list[float]] = defaultdict(list)
    for word in (word for words in pages for word in words):
        size = size_by_word.get(id(word), 0)
        weights_by_kind[size, _has_small_letters(word)].append(weights[id(word)])
        weights_by_size[size].append(weights[id(word)])
    usual_weights = {(size, is_small): max(statistics.median(found if len(found) >= MIN_WORDS_FOR_USUAL_WEIGHT
                                                             else weights_by_size[size]), 1e-6)
                     for (size, is_small), found in weights_by_kind.items()}
    relative_weights = {}
    for words in pages:
        on_page = {id(word): weights[id(word)] / usual_weights[size_by_word.get(id(word), 0), _has_small_letters(word)]
                   for word in words}
        page_weight = statistics.median(on_page.values()) if len(on_page) >= MIN_WORDS_FOR_PAGE_WEIGHT else 1.0
        page_weight = min(max(page_weight, MIN_MAX_PAGE_WEIGHT_RATIO[0]), MIN_MAX_PAGE_WEIGHT_RATIO[1])
        relative_weights.update((word_id, weight / page_weight) for word_id, weight in on_page.items())
    return relative_weights


def _find_heavy_stretches(line: Line, relative_weights: dict[int, float], min_weight: float) -> Iterator[list[Word]]:
    """The stretches of heavy words in a line. A word too short to be measured is as those beside it."""
    is_heavy = [relative_weights[id(word)] >= min_weight if id(word) in relative_weights else None
                for word in line.words]
    for idx, own in enumerate(is_heavy):
        if own is None:
            before = next((h for h in reversed(is_heavy[:idx]) if h is not None), None)
            after = next((h for h in is_heavy[idx + 1:] if h is not None), None)
            is_heavy[idx] = False not in (before, after) and (before is not None or after is not None)
    for heavy, stretch in groupby(zip(is_heavy, line.words), key=lambda pair: pair[0]):
        words = [word for _, word in stretch]
        if heavy and _is_heavy(words, relative_weights, min_weight):
            yield words


def _is_heavy(words: list[Word], relative_weights: dict[int, float], min_weight: float) -> bool:
    """Whether words have enough letters and, by the mean over their letters, that weight."""
    letter_counts = {id(word): sum(c.isalnum() for c in word.text) for word in words}
    measured = [word_id for word_id in letter_counts if word_id in relative_weights and letter_counts[word_id]]
    if sum(letter_counts.values()) < MIN_BOLD_LETTERS or not measured:
        return False
    return (sum(relative_weights[i] * letter_counts[i] for i in measured)
            >= min_weight * sum(letter_counts[i] for i in measured))


def _has_small_letters(word: Word) -> bool:
    return any(c.islower() for c in word.text)
