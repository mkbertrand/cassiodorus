"""Which words of a book are printed in bold.

A word's weight is the width of its strokes against its x-height (text_styles.py measures it). Against the usual weight of
its size of type and of its page, the words of one face spread by 4 to 7%. About half of that has causes that can be
taken out: some letters have thicker strokes than others, and the ink is heavier in some parts of a page. So a word is
compared with what its letters usually weigh and with the words around it, and 3 to 5% are left.

Small type has thick strokes for its height without being bold: running heads, captions, verses in a smaller type that
is too rare to be a size of its own. Large type has thick strokes without being heavy for its height. So a word weighs
the less of the two: its strokes against its x-height, and its strokes in themselves.

How heavy bold is differs: 1.7 times the text's weight in one book, 1.24 times in a breviary of 1888, whose headings a
fixed limit of 1.4 missed. So the limit follows the book's own spread, and since single words of plain text are that
heavy by chance, bold is a stretch of words with some letters in it. Pages differ too: the Missale's rubrics are in a
small type printed so unevenly that single words stick out of many pages. There a word has to stand out from its page.
Notes in the margin are in a smaller type too, but have few words on a page, and those around them are the text's. So
they are judged by themselves, over the whole book.
Where a book has enough bold words, their weight is known. Then words beside a bold stretch and whole lines are bold too
when they are nearer to it than to the text's.

Enough is a share of the book's words, for chance and blots make some in many books, and more in a longer one. But those
stand singly in lines of the text's weight, where headings and other bold type mostly fill a line. So a hundred words in
lines that are bold from end to end are enough in a book of any length. (The 1852 Missale prints its station lines in
bold: 565 words, 511 of them in such lines, among 286,227.)
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import groupby

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from cassiodorus.shared.model import Line, Word

MIN_BOLD_SPREADS = 5  # times the spread of the book's words that a bold word is heavier than usual...
MIN_BOLD_PAGE_SPREADS = 4  # ...and times the spread of its page's words, where they are more uneven...
MIN_MAX_BOLD_WEIGHT_RATIO = 1.17, 1.4  # ...within these bounds, times the usual weight
MIN_BOLD_LINE_SPREADS = 2.5  # the same for a whole line, once the weight of the book's bold is known...
MIN_BOLD_NEIGHBOR_SPREADS = 2  # ...and for the words beside a bold stretch
MIN_BOLD_WORDS_SHARE = 0.002  # share of a book's words that bold needs to be a face of its own: fewer may be blots...
MIN_WORDS_OF_BOLD_LINES = 100  # ...unless so many words stand in lines that are bold from end to end
MIN_BOLD_LETTERS = 6  # letters and figures that a stretch of bold words has together
MIN_WORDS_FOR_PAGE_WEIGHT = 20  # words that tell how heavily a page is inked...
MAX_PLAIN_WEIGHT_RATIO = 1.15  # times the weight of a page's plain type that a word of it has at most...
# ...and how light or heavy that can be, against the book: beyond that the page's type is bold
MIN_MAX_PAGE_WEIGHT_RATIO = 0.7, 1.3
MIN_WORDS_FOR_USUAL_WEIGHT = 30  # words in capitals and figures alone that tell their own usual weight in a size
MIN_WORDS_FOR_LETTER_WEIGHT = 20  # words with a letter that tell how heavy it usually is
LETTER_WEIGHT_DAMPING_WORDS = 3  # words of usual weight that each letter is given besides its own, against chance
MAX_PLAIN_SPREADS = 3  # words farther than this from the usual weight tell nothing about the letters of plain text
MIN_USUAL_LETTERS_WEIGHT = 0.3  # least weight that a word's letters are taken to have, against the usual one
WORDS_BATCH = 20_000  # words whose letters are counted at once
NEIGHBOR_WORDS = 40  # plain words around a word, in reading order, that tell how heavy the ink is there...
MIN_NEIGHBOR_WORDS = 10  # ...where the page has so many
MIN_LIGHT_WORDS = 10  # words lighter than usual that tell how uneven a page is
MEDIAN_TO_SPREAD_RATIO = 0.6745  # half of a normal distribution lies within so many of its spreads
QUARTILES_TO_SPREAD_RATIO = 1.35  # between the quartiles of a normal distribution lie so many of its spreads


def find_bold_words(lines_by_page: list[list[Line]], weights: dict[int, float], strokes: dict[int, float],
                    size_by_word: dict[int, int], min_support: int, margin_notes: Iterable[Line] = ()) -> set[int]:
    """The bold words of a book, by id(). weights: stroke width over x-height, of the words long enough to be measured;
    strokes: their stroke width in pixels; size_by_word: each word's size of type; min_support: words that any style
    needs; margin_notes: the lines that are notes in the margin."""
    if not weights:
        return set()
    relative_strokes = _compare_with_usual(lines_by_page, strokes, size_by_word)
    relative_weights = {word_id: min(weight, relative_strokes[word_id]) for word_id, weight
                        in _compare_with_usual(lines_by_page, weights, size_by_word).items()}
    relative_weights = _compare_with_neighbors(lines_by_page, _compare_with_letters(lines_by_page, relative_weights))
    spread = _measure_spread(np.array(list(relative_weights.values())))
    relative_weights = _even_notes(margin_notes, _even_pages(lines_by_page, relative_weights, spread), spread)
    min_weight = min(max(1 + MIN_BOLD_SPREADS * spread, MIN_MAX_BOLD_WEIGHT_RATIO[0]), MIN_MAX_BOLD_WEIGHT_RATIO[1])
    lines = [line for lines in lines_by_page for line in lines]
    bold_words = {id(word) for line in lines for stretch in _find_heavy_stretches(line, relative_weights, min_weight)
                  for word in stretch}
    if not has_bold_face(lines, bold_words, len(weights), min_support):
        return bold_words
    usual_bold_weight = statistics.median(relative_weights[i] for i in bold_words if i in relative_weights)
    nearer_to_bold = (1 + usual_bold_weight) / 2
    min_neighbor_weight = max(1 + MIN_BOLD_NEIGHBOR_SPREADS * spread, nearer_to_bold)
    min_line_weight = max(1 + MIN_BOLD_LINE_SPREADS * spread, nearer_to_bold)
    first_found = set(bold_words)
    for line in lines:
        if any(id(word) in first_found for word in line.words):
            for stretch in _find_heavy_stretches(line, relative_weights, min_neighbor_weight):
                if any(id(word) in first_found for word in stretch) and _is_heavy(
                        stretch, relative_weights, (min_neighbor_weight + min_weight) / 2):
                    bold_words.update(id(word) for word in stretch)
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
        page_weight = _measure_page_weight(list(on_page.values())) if len(on_page) >= MIN_WORDS_FOR_PAGE_WEIGHT else 1.0
        page_weight = min(max(page_weight, MIN_MAX_PAGE_WEIGHT_RATIO[0]), MIN_MAX_PAGE_WEIGHT_RATIO[1])
        relative_weights.update((word_id, weight / page_weight) for word_id, weight in on_page.items())
    return relative_weights


def _measure_page_weight(weights: list[float]) -> float:
    """The median weight of a page's plain type: words much heavier than that are left out until none is."""
    page_weight = statistics.median(weights)
    while True:
        lower = statistics.median(weight for weight in weights if weight <= MAX_PLAIN_WEIGHT_RATIO * page_weight)
        if lower >= page_weight:
            return page_weight
        page_weight = lower


def _compare_with_letters(lines_by_page: list[list[Line]], relative_weights: dict[int, float]) -> dict[int, float]:
    """Each word's weight against that of its letters: every letter's own is what fits the book's words best, when a
    word weighs what its letters do on average."""
    words = [word for lines in lines_by_page for line in lines for word in line.words if id(word) in relative_weights]
    weights = np.array([relative_weights[id(word)] for word in words])
    word_counts = Counter(letter for word in words for letter in set(word.text))
    columns = {letter: idx for idx, letter in enumerate(sorted(
        letter for letter, count in word_counts.items() if count >= MIN_WORDS_FOR_LETTER_WEIGHT))}
    batches = [slice(start, start + WORDS_BATCH) for start in range(0, len(words), WORDS_BATCH)]
    is_plain = np.abs(weights - np.median(weights)) <= MAX_PLAIN_SPREADS * _measure_spread(weights)
    damping = np.full(len(columns) + 1, float(LETTER_WEIGHT_DAMPING_WORDS))
    damping[-1] = 1e-6  # the weight that all letters share is free
    products, sums = np.diag(damping), np.zeros(len(damping))
    for batch in batches:
        shares = _count_letter_shares(words[batch], columns)[is_plain[batch]]
        products += shares.T @ shares
        sums += shares.T @ weights[batch][is_plain[batch]]
    letter_weights = np.linalg.solve(products, sums)
    usual = np.concatenate([_count_letter_shares(words[batch], columns) @ letter_weights for batch in batches])
    compared = weights / np.maximum(usual, MIN_USUAL_LETTERS_WEIGHT)
    return {id(word): float(weight) for word, weight in zip(words, compared)}


def _count_letter_shares(words: list[Word], columns: dict[str, int]) -> np.ndarray:
    """One row a word: the share of each letter in it, and a 1 for what all letters have in common."""
    shares = np.zeros((len(words), len(columns) + 1))
    shares[:, -1] = 1
    for row, word in zip(shares, words):
        for letter in word.text:
            if letter in columns:
                row[columns[letter]] += 1 / len(word.text)
    return shares


def _compare_with_neighbors(lines_by_page: list[list[Line]], relative_weights: dict[int, float]) -> dict[int, float]:
    """Each word's weight against the median of the plain words around it on its page."""
    max_deviation = MAX_PLAIN_SPREADS * _measure_spread(np.array(list(relative_weights.values())))
    compared: dict[int, float] = {}
    for lines in lines_by_page:
        word_ids = [id(word) for line in lines for word in line.words if id(word) in relative_weights]
        weights = np.array([relative_weights[word_id] for word_id in word_ids])
        plain_positions = np.nonzero(np.abs(weights - 1) <= max_deviation)[0]
        usual = np.ones(len(weights))
        if len(plain_positions) >= MIN_NEIGHBOR_WORDS:
            window = min(NEIGHBOR_WORDS, len(plain_positions))
            medians = np.median(sliding_window_view(weights[plain_positions], window), axis=1)
            starts = np.searchsorted(plain_positions, np.arange(len(weights))) - window // 2
            usual = medians[np.clip(starts, 0, len(medians) - 1)]
        compared.update(zip(word_ids, (weights / usual).tolist()))
    return compared


def _even_pages(lines_by_page: list[list[Line]], relative_weights: dict[int, float],
                spread: float) -> dict[int, float]:
    """The weights, with what is above the usual one made less on pages more uneven than the book, so that one limit
    serves them all. How uneven a page is, its lighter words tell, since none of them is bold."""
    evened = dict(relative_weights)
    for lines in lines_by_page:
        word_ids = [id(word) for line in lines for word in line.words if id(word) in relative_weights]
        lack = [1 - relative_weights[word_id] for word_id in word_ids if relative_weights[word_id] < 1]
        if len(lack) < MIN_LIGHT_WORDS:
            continue
        page_spread = statistics.median(lack) / MEDIAN_TO_SPREAD_RATIO
        share = min(MIN_BOLD_SPREADS * spread / (MIN_BOLD_PAGE_SPREADS * page_spread), 1.0) if page_spread > 0 else 1.0
        evened.update((word_id, 1 + share * (relative_weights[word_id] - 1)) for word_id in word_ids
                      if relative_weights[word_id] > 1)
    return evened


def _even_notes(margin_notes: Iterable[Line], relative_weights: dict[int, float], spread: float) -> dict[int, float]:
    """The weights, with those of the notes in the margin against their own usual one, and nearer to it when they are
    more uneven than the book, so that one limit serves both."""
    word_ids = [id(word) for line in margin_notes for word in line.words if id(word) in relative_weights]
    if len(word_ids) < MIN_WORDS_FOR_USUAL_WEIGHT:
        return relative_weights
    note_weights = np.array([relative_weights[word_id] for word_id in word_ids])
    note_weights /= np.median(note_weights)
    share = min(spread / max(_measure_spread(note_weights), 1e-6), 1.0)
    return relative_weights | dict(zip(word_ids, (1 + share * (note_weights - 1)).tolist()))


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


def _measure_spread(weights: np.ndarray) -> float:
    low, high = np.percentile(weights, (25, 75))
    return float(high - low) / QUARTILES_TO_SPREAD_RATIO
