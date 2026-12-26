"""Pages printed sideways: a wide table or a family tree that stands turned by a quarter on its page.

In a line of print a letter's nearest neighbor stands beside it, not above or below. On a page printed sideways it is
the other way round for most letters. Of 2,886 pages of 72 books none printed upright had more than 0.65 of its letters
like that, engravings and tables among them; a family tree printed sideways had 0.9.

Which way such a page is turned, its letters' feet and tops tell. In Latin type neighbors often share their feet but not
their tops ("ab", "Th") and seldom the reverse ("ap"); in Cyrillic and some Greek type it is the reverse that is more
frequent. So the book's upright pages tell which it is in its type, and the page is turned to agree with them. The side
alone does not tell: printers set the head of such a page to the left or to the right."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

MIN_SIDEWAYS_SHARE = 0.75  # share of a page's letters whose nearest neighbor is above or below, if it is printed sideways
MIN_LETTERS_TO_TELL = 60  # letters with a neighbor that a page needs, to be told from a picture
MAX_MEASURED_LETTERS = 1500  # letters of a page, evenly picked, whose neighbors are looked for, at most
LETTERS_PER_BATCH = 100  # so that a newspaper's page with all pairs of its letters does not fill the memory
# height or width of a letter, and its ink, in shares of the page's longer side (and its square)
LETTER_SIZE_SHARES, MIN_LETTER_INK_SHARE = (0.003, 0.046), 3e-6
LETTER_TO_USUAL_SIZES = 0.5, 2.5  # times the page's usual letter that others measure, to be letters
MAX_NEIGHBOR_GAP_SIZES = 4.0  # usual letters between two neighbors, at most
MIN_NEIGHBOR_STEP_SIZES = 0.3  # by which a neighbor begins after its letter, at least; and by which they may overlap
MIN_OVERLAP_SHARE = 0.3  # share of the smaller one's height by which two letters of a line overlap
MAX_WORD_GAP_SIZES = 1.0  # usual letters between two letters of a word
SAME_LEVEL_SIZES, OTHER_LEVEL_SIZES = 0.1, 0.2  # usual letters: feet or tops as near are level, as far are not
MIN_TELLING_PAIRS = 30  # pairs of letters with only their feet or only their tops level, that tell the way up...
MIN_FOOT_LEAD = 0.15  # ...and how much more often it is the one than the other, as a share of these pairs


def find_letters(ink: np.ndarray) -> np.ndarray:
    """The pieces of ink (a bool image) that are as large as letters: left, top, right and bottom of each."""
    longer_side = max(ink.shape)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    x, y, w, h, area = stats[1:].T
    sizes = np.maximum(w, h)
    is_letter = ((sizes >= LETTER_SIZE_SHARES[0] * longer_side) & (sizes <= LETTER_SIZE_SHARES[1] * longer_side)
                 & (area >= MIN_LETTER_INK_SHARE * longer_side ** 2))
    if is_letter.any():
        usual_size = np.median(sizes[is_letter])
        is_letter &= (sizes >= LETTER_TO_USUAL_SIZES[0] * usual_size) & (sizes <= LETTER_TO_USUAL_SIZES[1] * usual_size)
    return np.stack([x, y, x + w, y + h], axis=1)[is_letter].astype(np.float32)


def is_sideways(letters: np.ndarray) -> bool:
    """Whether most of the page's letters are printed sideways."""
    gaps_beside, _ = _find_next_letters(letters)
    gaps_below, _ = _find_next_letters(_turn_letters(letters, 1))
    has_neighbor = np.isfinite(gaps_beside) | np.isfinite(gaps_below)
    return (has_neighbor.sum() >= MIN_LETTERS_TO_TELL
            and float(np.mean(gaps_below[has_neighbor] < gaps_beside[has_neighbor])) >= MIN_SIDEWAYS_SHARE)


def measure_foot_lead(pages_letters: Iterable[np.ndarray]) -> float:
    """How much more often neighboring letters share their feet than their tops, from 1 (always the feet) to -1; 0 where
    too few letters tell."""
    foot_count = top_count = 0
    for letters in pages_letters:
        gaps, neighbors = _find_next_letters(letters)
        size = _measure_usual_size(letters)
        in_word = gaps <= MAX_WORD_GAP_SIZES * size
        own, others = letters[_pick_letters(letters)][in_word], letters[neighbors[in_word]]
        top_steps, foot_steps = (np.abs(own[:, side] - others[:, side]) for side in (1, 3))
        same, other = SAME_LEVEL_SIZES * size, OTHER_LEVEL_SIZES * size
        foot_count += int(((foot_steps <= same) & (top_steps >= other)).sum())
        top_count += int(((top_steps <= same) & (foot_steps >= other)).sum())
    pair_count = foot_count + top_count
    return (foot_count - top_count) / pair_count if pair_count >= MIN_TELLING_PAIRS else 0.0


def find_quarter_turns(letters: np.ndarray, usual_foot_lead: float) -> int:
    """How many quarter turns to the left set a page printed sideways upright: 1 or 3, or 0 where its letters do not
    tell. usual_foot_lead: that of the book's upright pages."""
    foot_lead = measure_foot_lead([_turn_letters(letters, 1)])
    if min(abs(foot_lead), abs(usual_foot_lead)) < MIN_FOOT_LEAD:
        return 0
    return 1 if foot_lead * usual_foot_lead > 0 else 3


def _turn_letters(letters: np.ndarray, quarter_turns: int) -> np.ndarray:
    """The letters' boxes after the page was turned to the left. They may lie beside the page: only their places
    against each other count."""
    for _ in range(quarter_turns % 4):
        left, top, right, bottom = letters.T
        letters = np.stack([top, -right, bottom, -left], axis=1)
    return letters


def _find_next_letters(letters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the letters picked by _pick_letters, the gap to the next letter to the right on its line, and which it is;
    an infinite gap where there is none near."""
    size = _measure_usual_size(letters)
    left, top, right, bottom = letters.T
    picked = _pick_letters(letters)
    gaps, neighbors = np.full(len(picked), np.inf, np.float32), np.zeros(len(picked), int)
    for start in range(0, len(picked), LETTERS_PER_BATCH):
        batch = picked[start:start + LETTERS_PER_BATCH, None]
        batch_gaps = left - right[batch]
        overlap = np.minimum(bottom, bottom[batch]) - np.maximum(top, top[batch])
        is_next = ((overlap >= MIN_OVERLAP_SHARE * np.minimum(bottom - top, bottom[batch] - top[batch]))
                   & (left >= left[batch] + MIN_NEIGHBOR_STEP_SIZES * size)
                   & (batch_gaps >= -MIN_NEIGHBOR_STEP_SIZES * size) & (batch_gaps <= MAX_NEIGHBOR_GAP_SIZES * size))
        batch_gaps = np.where(is_next, batch_gaps, np.inf)
        nearest = np.argmin(batch_gaps, axis=1)
        rows = slice(start, start + len(batch))
        gaps[rows], neighbors[rows] = batch_gaps[np.arange(len(batch)), nearest], nearest
    return gaps, neighbors


def _pick_letters(letters: np.ndarray) -> np.ndarray:
    return np.arange(0, len(letters), len(letters) // MAX_MEASURED_LETTERS + 1)


def _measure_usual_size(letters: np.ndarray) -> float:
    return float(np.median(np.maximum(letters[:, 2] - letters[:, 0], letters[:, 3] - letters[:, 1]))) if len(
        letters) else 0.0
