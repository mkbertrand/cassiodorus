"""The typefaces that headings in capitals are printed in.

A title page has nearly every line in a typeface of its own: that of the Missale of 1852 has fourteen in seventeen
lines. Each needs its own font, however few its letters are: put with the ones most like it, "NOVIS INTERIM ET AB
S. APOSTOLICA" was set in letters half thin, half heavy.

So headings are sorted by the look of their letters: the capitals that two headings share are held against each other,
each scaled to one height: whether their shapes agree, and how long their outlines are, which tells ornament even in
worn print. The letters are cut out by the pieces of ink, not at the reader's boxes: where letters touch, these are
often those of the wrong ones, and "DIE" was no more like "DIES" than like another typeface.

In the Missale two headings of one typeface have a correlation of 0.97 to 0.99, and of two that differ, 0.95 at
most, mostly below 0.9. The capitals of the text, in each of its sizes, are held against them in the same way: a heading
like them is set in the text's font.

How alike two headings of one typeface are depends on the print: 0.98 in the Missale, 0.81 to 0.9 in worn or coarsely
scanned books. So the book's own headings tell what is usual there, each against the one most like it on another page,
and only one that is far less like any other is of another typeface."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from cassiodorus.shared.core.worker_processes import run_in_order
from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import TEXT_REGIONS, Book, Box, Line, Page, Word
from .letter_boxes import find_letter_boxes
from .type_sizes import CAPITALS_WITHOUT_TAILS, Heading, TypeSize, is_heading, measure_capital_heights

COMPARED_HEIGHT_PX = 48  # to which letters are scaled to be compared
COMPARED_WIDTH_PX = 80  # of the canvas they are compared on: a wide M, with room to be shifted
MAX_SHIFT_PX = 3  # by which one letter may be shifted against the other
MIN_CAPITAL_HEIGHT_PX = 8  # of a heading: lower ones are dirt or a rule read as letters
MAX_HEIGHT_DIFFERENCE_LOG = 0.08  # logarithm of the ratio of the heights of two headings in one typeface, at most
MIN_TELLING_LETTERS = 2  # letters two headings share that tell more than a single one
MAX_DESIGN_CORRELATION_BAR = 0.93  # median correlation of the letters two headings share that always makes them one...
MAX_USUAL_LOSSES = 3.0  # ...or as far below 1 as this many times what is usual among the book's headings...
MIN_DESIGN_CORRELATION_BAR = 0.6  # ...but never less than this, where hardly any two headings are alike
MAX_HEADINGS_FOR_USUAL_LIKENESS = 200  # headings that are held against each other to tell that
MAX_OUTLINE_DIFFERENCE_LOG = 0.35  # logarithm of the ratio of the lengths of their outlines, at most
MAX_PRINTS_PER_LETTER = 5  # of a design that a heading's letter is held against
# a design of fewer capitals may be a worn or badly cut heading of another one: it joins the one most like it, though it
# is so much less like it than the bar asks for, and differs so much in height
MIN_SETTLED_CAPITALS = 12
MAX_WORN_CORRELATION_LOSS = 0.1
MAX_WORN_HEIGHT_DIFFERENCE_LOG = 0.15
MIN_FOUNT_CAPITALS = 5  # capitals that a design unlike any other needs for a font of its own
# height of a capital's piece of ink as a share of its word's usual one: the loose parts inside ornamented letters are
# lower. The usual one is that of the pieces so high as this share of the highest, which may be a Q with its tail
MIN_CAPITAL_HEIGHT_SHARE, MIN_TALL_HEIGHT_SHARE = 0.8, 0.6
USUAL_WIDTH_BY_CAPITAL = {"I": 0.55, "J": 0.8, "M": 1.3, "W": 1.4, "Æ": 1.4, "Œ": 1.4}  # to that of the others
MAX_LETTER_WIDTH_RATIO = 1.6  # width of a piece of ink over that of the letters in it, or the other way round
MAX_LETTER_PIECES = 3  # that a letter may be broken into
MAX_CUT_SHIFT_SHARE = 0.4  # share of a letter's width by which it may end elsewhere than usual, where letters touch
MIN_PAPER_TO_INK_LEVELS = 30  # gray levels between a word's paper and its ink: paler print is not compared
MAX_HEADING_DIFFERENCE_SHARE = 0.06  # share by which a heading may measure off its fount's height to be set at it
MIN_DISPLAY_CAPITAL_HEIGHT_PX = 60  # height from which capitals tell their line's to 2%, and it keeps its own
MAX_TEXT_LINES_PER_PAGE = 12  # lines of the text on a page with headings whose capitals are cut out


@dataclass(frozen=True)
class HeadingTypes:
    """What the headings in capitals are printed in, by the line's id(): a fount of capitals of their own, numbered from
    0, that of the most capitals first, or one of the text's sizes. Those too short to tell are in neither."""

    fount_by_line: dict[int, int]
    size_by_line: dict[int, int]


@dataclass(frozen=True)
class _LetterPrint:
    """A capital scaled to one height: its darkness (bytes) and the length of its outline, in heights."""

    darkness: np.ndarray
    outline: float


_Prints = dict[str, list[_LetterPrint]]  # prints of each letter


@dataclass(frozen=True)
class _CutHeading:
    """A heading with one print of each of its letters."""

    heading: Heading
    prints: _Prints


@dataclass
class _Design:
    """The headings of one typeface and size, and prints of its letters; or the capitals of one of the text's sizes."""

    height: float  # of its capitals, in page pixels
    prints: _Prints
    text_size: int | None = None
    headings: list[_CutHeading] = field(default_factory=list)

    def add(self, cut: _CutHeading) -> None:
        self.headings.append(cut)
        for letter, prints in cut.prints.items():
            known = self.prints.setdefault(letter, [])
            known.extend(prints[:MAX_PRINTS_PER_LETTER - len(known)])
        if self.text_size is None:
            self.height = float(np.median([cut.heading.height for cut in self.headings]))

    def count_capitals(self) -> int:
        return sum(cut.heading.capital_count for cut in self.headings)


@dataclass(frozen=True)
class _Likeness:
    """How like each other the letters are that two designs share: their number, the median of their correlations, and
    that of the logarithms of the ratios of their outlines."""

    letter_count: int
    correlation: float
    outline_difference: float

    def is_one_design(self, correlation_bar: float) -> bool:
        return (self.letter_count > 0 and self.correlation >= correlation_bar
                and self.outline_difference <= MAX_OUTLINE_DIFFERENCE_LOG)


def sort_headings(book: Book, workspace: Workspace, headings: list[Heading], sizes: list[TypeSize],
                  size_by_line: dict[int, int], workers: int = 1) -> HeadingTypes:
    """Which typeface each heading is printed in; headings of one get the same x-height (Line.x_height), in place, if
    they measure about the same. size_by_line: the number of the size of each line of the text, by its id(); workers:
    pages read at once."""
    cut_headings, designs = _cut_book(book, workspace, headings, size_by_line, workers)
    correlation_bar = _find_correlation_bar(cut_headings)
    # headings of many letters first: they share some with every other
    for cut in sorted(cut_headings, key=lambda cut: -len(cut.prints)):
        design = _find_design(cut, designs, correlation_bar)
        if design is None:
            design = _Design(cut.heading.height, {})
            designs.append(design)
        design.add(cut)
    _join_like_designs(designs, correlation_bar)
    _join_small_designs(designs, correlation_bar)
    for design in designs:
        _set_heights(design, sizes)
    founts = [design for design in designs if design.text_size is None
              and design.count_capitals() >= MIN_FOUNT_CAPITALS]
    founts.sort(key=lambda design: -design.count_capitals())
    return HeadingTypes(
        {id(cut.heading.line): number for number, design in enumerate(founts) for cut in design.headings},
        {id(cut.heading.line): design.text_size for design in designs if design.text_size is not None
         for cut in design.headings})


def _cut_book(book: Book, workspace: Workspace, headings: list[Heading], size_by_line: dict[int, int], workers: int
              ) -> tuple[list[_CutHeading], list[_Design]]:
    """The headings with their letters cut out, and the capitals of each of the text's sizes, from the same pages."""
    headings_by_page: dict[int, list[Heading]] = defaultdict(list)
    for heading in headings:
        if heading.height >= MIN_CAPITAL_HEIGHT_PX:
            headings_by_page[heading.page_index].append(heading)
    pages = [page for page in book.pages if page.index in headings_by_page and page.images.bilevel and page.images.gray]

    def cut_page(page: Page) -> tuple[list[_CutHeading], list[tuple[Line, _Prints]]]:
        ink, gray = (cv2.imread(str(workspace.to_absolute(path)), cv2.IMREAD_GRAYSCALE)
                     for path in (page.images.bilevel, page.images.gray))
        if ink is None or gray is None:
            return [], []
        cut_headings = [_CutHeading(heading, prints) for heading in headings_by_page[page.index]
                        if (prints := _cut_letters(heading.line, ink < 128, gray))]
        text_lines = [line for line in _iterate_text_lines(page) if id(line) in size_by_line and not is_heading(line)]
        return cut_headings, [(line, _cut_letters(line, ink < 128, gray, is_text=True))
                              for line in text_lines[::max(len(text_lines) // MAX_TEXT_LINES_PER_PAGE, 1)]]

    cut_headings: list[_CutHeading] = []
    text = _TextCapitals()
    with ThreadPoolExecutor(workers) as pool:  # reading and scaling images holds no lock of Python's
        for page_headings, text_lines in run_in_order(pool, cut_page, pages, 2 * workers):
            cut_headings += page_headings
            for line, prints in text_lines:
                text.add(size_by_line[id(line)], line, prints)
    return cut_headings, text.to_designs()


class _TextCapitals:
    """Prints of the capitals of each of the text's sizes, a few of each letter picked from all over the book."""

    def __init__(self) -> None:
        self.prints_by_size: dict[int, _Prints] = defaultdict(lambda: defaultdict(list))
        self.seen_counts: dict[tuple[int, str], int] = defaultdict(int)
        self.heights_by_size: dict[int, list[float]] = defaultdict(list)
        self.random = np.random.default_rng(0)

    def add(self, size: int, line: Line, prints: _Prints) -> None:
        self.heights_by_size[size].extend(measure_capital_heights(line))
        for letter, (print_, *_) in prints.items():
            self.seen_counts[size, letter] += 1
            known = self.prints_by_size[size][letter]
            if len(known) < MAX_PRINTS_PER_LETTER:
                known.append(print_)
            elif (place := int(self.random.integers(self.seen_counts[size, letter]))) < MAX_PRINTS_PER_LETTER:
                known[place] = print_  # so that each print seen has the same chance to stay

    def to_designs(self) -> list[_Design]:
        return [_Design(float(np.median(self.heights_by_size[size])), dict(prints), size)
                for size, prints in sorted(self.prints_by_size.items()) if self.heights_by_size[size]]


def _find_correlation_bar(cut_headings: list[_CutHeading]) -> float:
    """The correlation from which two headings are of one typeface, by how like the most similar one of another page the
    book's headings usually are. (On one page a compressed scan may have the same picture of a letter in all its
    places.) Those of the same page tell it only when there are no others."""
    step = max(len(cut_headings) // MAX_HEADINGS_FOR_USUAL_LIKENESS, 1)
    sample = [cut for cut in cut_headings[::step] if len(cut.prints) >= MIN_TELLING_LETTERS]
    is_on_one_page = len({cut.heading.page_index for cut in sample}) == 1
    best = [0.0] * len(sample)
    for i, cut in enumerate(sample):
        for k, other in enumerate(sample[:i]):
            if (is_on_one_page or cut.heading.page_index != other.heading.page_index) and _is_near_in_height(
                    cut.heading.height, other.heading.height, MAX_HEIGHT_DIFFERENCE_LOG):
                likeness = _compare(cut.prints, other.prints)
                if likeness.letter_count >= MIN_TELLING_LETTERS:
                    best[i], best[k] = max(best[i], likeness.correlation), max(best[k], likeness.correlation)
    found = [correlation for correlation in best if correlation]
    if not found:
        return MAX_DESIGN_CORRELATION_BAR
    usual_bar = 1 - MAX_USUAL_LOSSES * (1 - float(np.median(found)))
    return min(max(usual_bar, MIN_DESIGN_CORRELATION_BAR), MAX_DESIGN_CORRELATION_BAR)


def _find_design(cut: _CutHeading, designs: list[_Design], correlation_bar: float) -> _Design | None:
    """The design that a heading is of, by the letters it shares with it; by a single one only where no design shares
    more."""
    alike = [(likeness, design) for design in designs
             if _is_near_in_height(cut.heading.height, design.height, MAX_HEIGHT_DIFFERENCE_LOG)
             and (likeness := _compare(cut.prints, design.prints)).is_one_design(correlation_bar)]
    if not alike:
        return None
    return max(alike, key=lambda pair: (pair[0].letter_count >= MIN_TELLING_LETTERS, pair[0].correlation))[1]


def _join_like_designs(designs: list[_Design], correlation_bar: float) -> None:
    """Makes one of designs that agree now that more of their letters are known, the most alike first, in place."""
    while True:
        best_pair, best_correlation = None, 0.0
        for i, design in enumerate(designs):
            for other in designs[i + 1:]:
                if other.text_size is not None or not _is_near_in_height(design.height, other.height,
                                                                         MAX_HEIGHT_DIFFERENCE_LOG):
                    continue
                likeness = _compare(design.prints, other.prints)
                if (likeness.letter_count >= MIN_TELLING_LETTERS and likeness.is_one_design(correlation_bar)
                        and likeness.correlation > best_correlation):
                    best_pair, best_correlation = (design, other), likeness.correlation
        if best_pair is None:
            return
        design, joined = best_pair
        for cut in joined.headings:
            design.add(cut)
        _remove(designs, joined)


def _join_small_designs(designs: list[_Design], correlation_bar: float) -> None:
    """Puts the headings of designs with few capitals with those most like them, in place, unless they are like none."""
    small_designs = [design for design in designs
                     if design.text_size is None and design.count_capitals() < MIN_SETTLED_CAPITALS]
    settled_designs = [design for design in designs if not any(design is small for small in small_designs)]
    for small in small_designs:
        likenesses = [(_compare(small.prints, design.prints), design) for design in settled_designs
                      if _is_near_in_height(small.height, design.height, MAX_WORN_HEIGHT_DIFFERENCE_LOG)]
        alike = [(likeness.correlation - likeness.outline_difference, i)
                 for i, (likeness, _) in enumerate(likenesses)
                 if likeness.is_one_design(correlation_bar - MAX_WORN_CORRELATION_LOSS)]
        if alike:
            likenesses[max(alike)[1]][1].headings.extend(small.headings)  # but no pattern for others
            _remove(designs, small)


def _set_heights(design: _Design, sizes: list[TypeSize]) -> None:
    """Gives a design's headings the x-height that goes with its height, or that of the size of the text they are of."""
    if design.height >= MIN_DISPLAY_CAPITAL_HEIGHT_PX:
        return  # titles 5% apart are two sizes of type
    for heading in (cut.heading for cut in design.headings):
        if abs(heading.height / design.height - 1) <= MAX_HEADING_DIFFERENCE_SHARE and heading.line.x_height:
            heading.line.x_height = (sizes[design.text_size].height if design.text_size is not None
                                     else heading.line.x_height * design.height / heading.height)


def _remove(designs: list[_Design], design: _Design) -> None:
    del designs[next(i for i, other in enumerate(designs) if other is design)]


def _is_near_in_height(height: float, other: float, max_difference_log: float) -> bool:
    return abs(float(np.log(height / other))) <= max_difference_log


def _compare(prints: _Prints, others: _Prints) -> _Likeness:
    """How like each other the letters are that both have, each by the two prints that are most alike."""
    facts = []
    for letter in prints.keys() & others.keys():
        correlation = max(_correlate_prints(print_, other) for print_ in prints[letter] for other in others[letter])
        outline, other_outline = (np.median([print_.outline for print_ in of[letter]]) for of in (prints, others))
        facts.append((correlation, abs(float(np.log(outline / other_outline)))))
    if not facts:
        return _Likeness(0, 0.0, 0.0)
    correlation, outline_difference = np.median(facts, axis=0)
    return _Likeness(len(facts), float(correlation), float(outline_difference))


def _correlate_prints(a: _LetterPrint, b: _LetterPrint) -> float:
    inner = b.darkness[MAX_SHIFT_PX:-MAX_SHIFT_PX, MAX_SHIFT_PX:-MAX_SHIFT_PX]
    return float(cv2.matchTemplate(a.darkness, inner, cv2.TM_CCOEFF_NORMED).max())


def _cut_letters(line: Line, ink: np.ndarray, gray: np.ndarray, is_text: bool = False) -> _Prints:
    """One print of each capital of a line: one that stands by itself, where there is any, else one cut from those that
    it touches. In the text, which has enough, only words count whose letters all stand by themselves."""
    alone: _Prints = {}
    touching: _Prints = {}
    for word in line.words:
        crop = _crop(gray, word.box)
        if not crop.size:
            continue
        paper, solid = np.percentile(crop, 95), np.percentile(crop, 3)
        if paper - solid < MIN_PAPER_TO_INK_LEVELS:
            continue
        for letter, box, is_alone in _find_text_letters(word, ink) if is_text else _find_letters(word, ink):
            prints = alone if is_alone else touching
            if letter not in CAPITALS_WITHOUT_TAILS or letter in prints:
                continue
            darkness = (paper - _crop(gray, box).astype(np.float32)) / (paper - solid)
            if (print_ := _scale_letter(np.clip(darkness, 0, 1))) is not None:
                prints[letter] = [print_]
    return touching | alone


def _find_letters(word: Word, ink: np.ndarray) -> list[tuple[str, Box, bool]]:
    """The letters of a word in capitals, each with its box and whether it stands by itself, told by the pieces of ink
    alone: where letters touch, the reader's boxes are often those of the wrong ones ("IE" for the "E" of "DIE").
    Without those that are much too wide or narrow for their letter; nothing where most are."""
    letters = [glyph.text for glyph in word.glyphs if glyph.text.isalnum()]
    pieces = _find_standing_pieces(ink, word)
    if not letters or not pieces:
        return []
    letter_width = sum(piece.w for piece in pieces) / sum(map(_get_usual_width, letters))
    found = []
    for box, in_box in _match_pieces(pieces, letters, letter_width):
        width_ratio = box.w / sum(map(_get_usual_width, in_box)) / letter_width
        if not 1 / MAX_LETTER_WIDTH_RATIO <= width_ratio <= MAX_LETTER_WIDTH_RATIO:
            continue
        columns = _cut_piece(_crop(ink, box).sum(0), [_get_usual_width(letter) for letter in in_box])
        found += [(letter, Box(box.x + left, box.y, right - left, box.h), len(in_box) == 1)
                  for letter, left, right in zip(in_box, columns, columns[1:])]
    return found if 2 * len(found) >= len(letters) else []


def _find_text_letters(word: Word, ink: np.ndarray) -> list[tuple[str, Box, bool]]:
    letters = [glyph.text for glyph in word.glyphs if glyph.text.isalnum()]
    return [(letter, box, True) for letter, box in zip(letters, find_letter_boxes(ink, word) or [])]


def _find_standing_pieces(ink: np.ndarray, word: Word) -> list[Box]:
    """The pieces of a word's ink that are as high as its capitals, from left to right; none inside another, as the
    inner ring of an outlined "O" is."""
    crop = _crop(ink, word.box)
    if not crop.size:
        return []
    _, _, stats, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    left, top = max(word.box.x, 0), max(word.box.y, 0)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    tall_heights = heights[heights >= MIN_TALL_HEIGHT_SHARE * heights.max(initial=0)]
    min_height = MIN_CAPITAL_HEIGHT_SHARE * float(np.median(tall_heights)) if len(tall_heights) else 0.0
    pieces = [Box(left + x, top + y, w, h) for x, y, w, h, _ in stats[1:].tolist() if h >= min_height]
    return sorted((piece for piece in pieces if not any(_is_within(piece, other) for other in pieces)),
                  key=lambda piece: piece.x)


def _is_within(box: Box, other: Box) -> bool:
    return box != other and (box.x >= other.x and box.right <= other.right
                             and box.y >= other.y and box.bottom <= other.bottom)


def _match_pieces(pieces: list[Box], letters: list[str], letter_width: float) -> list[tuple[Box, list[str]]]:
    """Which letters each piece of ink holds, one or several that touch, or which pieces a broken letter is in: such
    that all are about as wide as these letters usually are, a common one being letter_width. Nothing if they cannot
    be."""
    ends = np.cumsum([0.0, *map(_get_usual_width, letters)]) * letter_width  # of the letters, set close
    misfits = np.full((len(pieces) + 1, len(letters) + 1), np.inf)  # of so many pieces with so many letters
    misfits[0, 0] = 0.0
    steps: dict[tuple[int, int], tuple[int, int]] = {}  # the pieces and letters without the last match
    for piece_end in range(1, len(pieces) + 1):
        for letter_end in range(1, len(letters) + 1):
            starts = [(piece_end - 1, letter_start) for letter_start in range(letter_end)]
            starts += [(piece_end - count, letter_end - 1) for count in range(2, min(MAX_LETTER_PIECES, piece_end) + 1)]
            for piece_start, letter_start in starts:
                width = _join_boxes(pieces[piece_start:piece_end]).w
                misfit = misfits[piece_start, letter_start] + (ends[letter_end] - ends[letter_start] - width) ** 2
                if misfit < misfits[piece_end, letter_end]:
                    misfits[piece_end, letter_end] = misfit
                    steps[piece_end, letter_end] = piece_start, letter_start
    matched, end = [], (len(pieces), len(letters))
    while end in steps:
        start = steps[end]
        matched.append((_join_boxes(pieces[start[0]:end[0]]), letters[start[1]:end[1]]))
        end = start
    return matched[::-1]


def _join_boxes(boxes: list[Box]) -> Box:
    left, top = min(box.x for box in boxes), min(box.y for box in boxes)
    return Box(left, top, max(box.right for box in boxes) - left, max(box.bottom for box in boxes) - top)


def _cut_piece(column_ink: np.ndarray, usual_widths: list[float]) -> list[int]:
    """The columns at which a piece of ink is cut into letters of these widths, its ends among them: those with the
    least ink near where the letters should end."""
    ends = np.cumsum(usual_widths) / sum(usual_widths) * len(column_ink)
    reach = MAX_CUT_SHIFT_SHARE * len(column_ink) / len(usual_widths)
    cuts = [0]
    for end in ends[:-1]:
        first = max(int(end - reach), cuts[-1] + 1)
        near = column_ink[first:max(int(end + reach) + 1, first + 1)]
        least = np.flatnonzero(near == near.min()) if len(near) else np.zeros(1, int)
        cuts.append(min(first + int(least[len(least) // 2]), len(column_ink) - 1))
    return [*cuts, len(column_ink)]


def _get_usual_width(letter: str) -> float:
    """How wide a capital is, in no unit but that of the others."""
    return USUAL_WIDTH_BY_CAPITAL.get(letter, 1.0)


def _crop(image: np.ndarray, box: Box) -> np.ndarray:
    return image[max(box.y, 0):max(box.bottom, 0), max(box.x, 0):max(box.right, 0)]


def _iterate_text_lines(page: Page) -> Iterable[Line]:
    return (line for region in page.regions if region.type in TEXT_REGIONS and region.fallback_image is None
            for line in region.lines)


def _scale_letter(darkness: np.ndarray) -> _LetterPrint | None:
    """The letter scaled to the compared height, in the middle of its canvas; None when it is too wide for one, or
    nothing."""
    height, width = darkness.shape
    if not height or not width:
        return None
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
