"""Headings of one height and width that are printed in different typefaces.

Headings in capitals are sorted into founts by the height and the width of their capitals (type_sizes.py). Two typefaces
may agree in both: the Missale of 1852 has a plain one ("PAPA", "CLEMENS"), an ornamented one ("PROPRIUM", "EPIPHANIA")
and a heavy one ("MISSARUM") of about 95 pixels. One font was made of all three: "MISSARUM" was set in the plain letters
with an ornamented I among them, and "PROPRIUM" with a plain U.

So the letters that two headings share are held against each other, each scaled to one height: whether their shapes agree,
and how long their outlines are, which tells ornament even in worn print. Among 20 words of that fount, two of one
typeface have a correlation of 0.95 or more nine times in ten, a plain and an ornamented one 0.85 at most; their outlines
differ by up to 24% and by 46% at least.

How alike two headings of one typeface are depends on the print: 0.98 in the Missale, 0.81 to 0.9 in worn or coarsely
scanned books. So each fount's own headings tell what is usual there, and only one that is far less like any other is of
another typeface."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Book, Line
from .letter_boxes import find_letter_boxes
from .type_sizes import (CAPITALS_WITHOUT_TAILS, MIN_DISPLAY_CAPITAL_HEIGHT_PX, MIN_DISPLAY_CAPITALS,
                         MIN_FOUNT_CAPITALS)

COMPARED_HEIGHT_PX = 48  # to which letters are scaled to be compared
COMPARED_WIDTH_PX = 80  # of the canvas they are compared on: a wide M, with room to be shifted
MAX_SHIFT_PX = 3  # by which one letter may be shifted against the other
MIN_SHARED_LETTERS = 2  # letters two headings must have in common to tell anything
MAX_DESIGN_CORRELATION_BAR = 0.9  # median correlation of the letters two headings share that always makes them one...
MAX_USUAL_LOSSES = 3.0  # ...or as far below 1 as this many times what is usual among the headings of their fount...
MIN_DESIGN_CORRELATION_BAR = 0.6  # ...but never less than this, where hardly any two headings are alike
MAX_LINES_FOR_USUAL_LIKENESS = 60  # headings of a fount that are held against each other to tell that
MAX_OUTLINE_DIFFERENCE_LOG = 0.35  # logarithm of the ratio of the lengths of their outlines, at most
MAX_PRINTS_PER_LETTER = 5  # of a design that a heading's letter is held against
# height of a capital's piece of ink as a share of its word's highest: the loose parts inside ornamented letters are lower
MIN_CAPITAL_HEIGHT_SHARE = 0.8
MIN_PAPER_TO_INK_LEVELS = 30  # gray levels between a word's paper and its ink: paler print is not compared


@dataclass(frozen=True)
class _LetterPrint:
    """A capital scaled to one height: its darkness (bytes) and the length of its outline, in heights."""

    darkness: np.ndarray
    outline: float


@dataclass(frozen=True)
class _Heading:
    """A line of capitals, and one print of each of its letters that stands by itself."""

    line: Line
    page_index: int
    letters: dict[str, _LetterPrint]


@dataclass
class _Design:
    """The headings of one typeface, and prints of its letters."""

    lines: list[Line] = field(default_factory=list)
    prints: dict[str, list[_LetterPrint]] = field(default_factory=lambda: defaultdict(list))

    def add(self, heading: _Heading) -> None:
        self.lines.append(heading.line)
        for letter, print_ in heading.letters.items():
            if len(self.prints[letter]) < MAX_PRINTS_PER_LETTER:
                self.prints[letter].append(print_)

    def count_capitals(self) -> int:
        return sum(_count_capitals(line) for line in self.lines)


def split_founts_by_design(book: Book, workspace: Workspace, fount_by_line: dict[int, int]) -> dict[int, int]:
    """Each heading's fount, by the line's id(), with the founts that hold several typefaces parted; numbered anew, in
    the old order. A typeface with too few capitals for a font of its own stays with the one most like it."""
    headings_by_fount: dict[int, list[_Heading]] = defaultdict(list)
    for page in book.pages:
        lines = [line for region in page.regions for line in region.lines if id(line) in fount_by_line]
        if not lines:
            continue
        ink = gray = None
        if page.images.bilevel and page.images.gray:
            ink, gray = (cv2.imread(str(workspace.to_absolute(path)), cv2.IMREAD_GRAYSCALE)
                         for path in (page.images.bilevel, page.images.gray))
        for line in lines:
            letters = _cut_letters(line, ink < 128, gray) if ink is not None and gray is not None else {}
            headings_by_fount[fount_by_line[id(line)]].append(_Heading(line, page.index, letters))
    parted: dict[int, int] = {}
    fount_count = 0
    for fount in sorted(headings_by_fount):
        for design in _find_designs(headings_by_fount[fount]):
            parted.update(dict.fromkeys(map(id, design.lines), fount_count))
            fount_count += 1
    return parted


def _find_designs(headings: list[_Heading]) -> list[_Design]:
    """The typefaces of a fount's headings, that of the most capitals first."""
    designs: list[_Design] = []
    untold = []
    correlation_bar = _find_correlation_bar(headings)
    # headings of many letters first: they share some with every other
    for heading in sorted(headings, key=lambda heading: -len(heading.letters)):
        likeness = [_compare(heading.letters, design.prints, correlation_bar) for design in designs]
        told = [i for i, correlation in enumerate(likeness) if correlation is not None]
        best = max(told, key=lambda i: likeness[i], default=None)
        if best is not None and likeness[best] > 0:
            designs[best].add(heading)
        elif len(heading.letters) >= MIN_SHARED_LETTERS and len(told) == len(designs):
            designs.append(_Design())
            designs[-1].add(heading)
        else:
            untold.append(heading)
    height = _measure_capital_height([heading.line for heading in headings])
    min_capitals = MIN_DISPLAY_CAPITALS if height >= MIN_DISPLAY_CAPITAL_HEIGHT_PX else MIN_FOUNT_CAPITALS
    designs.sort(key=lambda design: -design.count_capitals())
    kept = [design for design in designs if design.count_capitals() >= min_capitals] or designs[:1] or [_Design()]
    unsettled = [(design.lines, design.prints) for design in designs if not any(design is other for other in kept)]
    unsettled += [([heading.line], {letter: [p] for letter, p in heading.letters.items()}) for heading in untold]
    for lines, prints in unsettled:  # set in the font most like them, but no pattern for others
        max(kept, key=lambda design: _measure_likeness(prints, design.prints)).lines.extend(lines)
    return kept


def _find_correlation_bar(headings: list[_Heading]) -> float:
    """The correlation from which two headings of a fount are of one typeface, by how like the most similar one of
    another page its headings usually are. (On one page a compressed scan may have the same picture of a letter in
    all its places.) Those of the same page tell it only when there are no others."""
    step = max(len(headings) // MAX_LINES_FOR_USUAL_LIKENESS, 1)
    sample = [heading for heading in headings[::step] if len(heading.letters) >= MIN_SHARED_LETTERS]
    is_on_one_page = len({heading.page_index for heading in sample}) == 1
    best = [0.0] * len(sample)
    for i, heading in enumerate(sample):
        for k, other in enumerate(sample[:i]):
            shared = heading.letters.keys() & other.letters.keys()
            if len(shared) >= MIN_SHARED_LETTERS and (is_on_one_page or heading.page_index != other.page_index):
                correlation = float(np.median([_correlate_prints(heading.letters[c], other.letters[c])
                                               for c in shared]))
                best[i], best[k] = max(best[i], correlation), max(best[k], correlation)
    found = [correlation for correlation in best if correlation]
    if not found:
        return MAX_DESIGN_CORRELATION_BAR
    usual_bar = 1 - MAX_USUAL_LOSSES * (1 - float(np.median(found)))
    return min(max(usual_bar, MIN_DESIGN_CORRELATION_BAR), MAX_DESIGN_CORRELATION_BAR)


def _compare(letters: dict[str, _LetterPrint], prints: dict[str, list[_LetterPrint]], correlation_bar: float
             ) -> float | None:
    """How well a heading's letters agree with a design's prints: their median correlation, 0 when they are of another;
    None when the two share too few letters to tell."""
    facts = [_compare_letter(print_, prints[letter]) for letter, print_ in letters.items() if letter in prints]
    if len(facts) < MIN_SHARED_LETTERS:
        return None
    correlation, outline_difference = np.median(facts, axis=0)
    is_same = correlation >= correlation_bar and outline_difference <= MAX_OUTLINE_DIFFERENCE_LOG
    return float(correlation) if is_same else 0.0


def _compare_letter(print_: _LetterPrint, others: list[_LetterPrint]) -> tuple[float, float]:
    """Best correlation with prints of the same letter, and by how much its outline differs from theirs."""
    outline = float(np.mean([other.outline for other in others]))
    return max(_correlate_prints(print_, other) for other in others), abs(float(np.log(print_.outline / outline)))


def _measure_likeness(prints: dict[str, list[_LetterPrint]], others: dict[str, list[_LetterPrint]]) -> float:
    """How like each other the letters in common are, even a single one: the median of their correlations less the
    differences of their outlines. Without any, less than all that have some."""
    scores = [correlation - outline_difference for letter in prints.keys() & others.keys()
              for correlation, outline_difference in [_compare_letter(prints[letter][0], others[letter])]]
    return float(np.median(scores)) if scores else -np.inf


def _correlate_prints(a: _LetterPrint, b: _LetterPrint) -> float:
    inner = b.darkness[MAX_SHIFT_PX:-MAX_SHIFT_PX, MAX_SHIFT_PX:-MAX_SHIFT_PX]
    return float(cv2.matchTemplate(a.darkness, inner, cv2.TM_CCOEFF_NORMED).max())


def _cut_letters(line: Line, ink: np.ndarray, gray: np.ndarray) -> dict[str, _LetterPrint]:
    """One print of each capital of a heading, from the words whose letters stand by themselves."""
    letters: dict[str, _LetterPrint] = {}
    for word in line.words:
        glyphs = [glyph.text for glyph in word.glyphs if glyph.text.isalnum()]
        crop = gray[max(word.box.y, 0):word.box.bottom, max(word.box.x, 0):word.box.right]
        if not crop.size or not (boxes := find_letter_boxes(ink, word, MIN_CAPITAL_HEIGHT_SHARE)):
            continue
        paper, solid = np.percentile(crop, 95), np.percentile(crop, 3)
        if paper - solid < MIN_PAPER_TO_INK_LEVELS:
            continue
        for letter, box in zip(glyphs, boxes):
            if letter in CAPITALS_WITHOUT_TAILS and letter not in letters:
                darkness = (paper - gray[box.y:box.bottom, box.x:box.right].astype(np.float32)) / (paper - solid)
                if (print_ := _scale_letter(np.clip(darkness, 0, 1))) is not None:
                    letters[letter] = print_
    return letters


def _scale_letter(darkness: np.ndarray) -> _LetterPrint | None:
    """The letter scaled to the compared height, in the middle of its canvas; None when it is too wide for one."""
    height, width = darkness.shape
    scaled_width = max(round(width * COMPARED_HEIGHT_PX / height), 1)
    if scaled_width > COMPARED_WIDTH_PX:
        return None
    scaled = cv2.resize(darkness, (scaled_width, COMPARED_HEIGHT_PX), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((COMPARED_HEIGHT_PX + 2 * MAX_SHIFT_PX, COMPARED_WIDTH_PX + 2 * MAX_SHIFT_PX), np.float32)
    left = (canvas.shape[1] - scaled_width) // 2
    canvas[MAX_SHIFT_PX:-MAX_SHIFT_PX, left:left + scaled_width] = scaled
    is_ink = canvas > 0.5
    edges = np.count_nonzero(is_ink[:, 1:] != is_ink[:, :-1]) + np.count_nonzero(is_ink[1:] != is_ink[:-1])
    if not edges:
        return None
    return _LetterPrint(np.round(canvas * 255).astype(np.uint8), edges / COMPARED_HEIGHT_PX)


def _count_capitals(line: Line) -> int:
    return sum(glyph.text in CAPITALS_WITHOUT_TAILS for word in line.words for glyph in word.glyphs)


def _measure_capital_height(lines: list[Line]) -> float:
    heights = [glyph.box.h for line in lines for word in line.words for glyph in word.glyphs
               if glyph.text in CAPITALS_WITHOUT_TAILS and glyph.box.h > 0]
    return float(np.median(heights)) if heights else 0.0
