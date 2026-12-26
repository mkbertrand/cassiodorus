"""Bold is heavier than the book's words are among themselves (font_loop/bold_words.py)."""

import unittest

import numpy as np

from cassiodorus.shared.model import Box, Line, Word
from cassiodorus.stages.font_loop.bold_words import find_bold_words, has_bold_face


class Print:
    """A book's lines, each word with the weight it is given."""

    def __init__(self, spread: float = 0.045) -> None:
        self.pages: list[list[Line]] = []
        self.weights: dict[int, float] = {}
        self.strokes: dict[int, float] = {}
        self.sizes: dict[int, int] = {}
        self.random = np.random.default_rng(3)
        self.spread = spread

    def add_plain_page(self, line_count: int = 40, weight: float = 0.17) -> None:
        self.pages.append([])
        for _ in range(line_count):
            self.add_line("eorum adversum lectio versus", weight * self.random.normal(1, self.spread, 4))

    def add_line(self, text: str, weights, size: int = 0, xheight: float = 20) -> Line:
        """A line; words of fewer than three letters are not measured."""
        words = [Word(part, Box(0, 0, 10, 10)) for part in text.split()]
        for word, weight in zip(words, np.broadcast_to(weights, len(words))):
            self.sizes[id(word)] = size
            if len(word.text) >= 3:
                self.weights[id(word)] = float(weight)
                self.strokes[id(word)] = float(weight) * xheight
        line = Line(f"l{len(self.sizes)}", Box(0, 0, 10, 10), words)
        self.pages[-1].append(line)
        return line

    def find(self, min_support: int = 20, margin_notes: list[Line] = ()) -> set[int]:
        return find_bold_words(self.pages, self.weights, self.strokes, self.sizes, min_support, margin_notes)


def _get_ids(*lines: Line) -> set[int]:
    return {id(word) for line in lines for word in line.words}


class BoldWordsTest(unittest.TestCase):
    def test_a_mild_bold_is_found_with_the_short_words_beside_it(self):
        book = Print()
        for _ in range(6):
            book.add_plain_page()
        heading = book.add_line("Ad Vesperas II.", 0.17 * 1.24)
        name = book.add_line("S. Timothei Episc. et Mart.", [0, 0.17 * 1.26, 0.17, 0, 0.17])
        self.assertEqual(book.find(), _get_ids(heading) | {id(word) for word in name.words[:2]})

    def test_the_same_weight_is_not_bold_in_an_uneven_print(self):
        book = Print(spread=0.09)
        for _ in range(6):
            book.add_plain_page()
        book.add_line("Ad Vesperas II.", 0.17 * 1.24)
        self.assertEqual(book.find(), set())

    def test_a_short_word_alone_is_not_bold(self):
        book = Print()
        for _ in range(3):
            book.add_plain_page()
        book.add_line("eorum quia adversum", [0.17, 0.17 * 1.3, 0.17])
        self.assertEqual(book.find(), set())

    def test_paler_headings_are_bold_where_the_book_has_bold_ones(self):
        for bold_count, is_found in ((30, True), (5, False)):
            book = Print()
            for _ in range(6):
                book.add_plain_page()
            for _ in range(bold_count):
                book.add_line("Matutinum.", 0.17 * 1.26)
            pale = book.add_line("Ad Tertiam.", 0.17 * 1.15)
            self.assertEqual(_get_ids(pale) <= book.find(), is_found)

    def test_a_heavily_inked_page_is_not_bold_but_a_page_of_bold_type_is(self):
        book = Print()
        for _ in range(4):
            book.add_plain_page()
        book.add_plain_page(weight=0.17 * 1.25)
        self.assertEqual(book.find(), set())
        book.add_plain_page(weight=0.17 * 2)
        self.assertEqual(book.find(), _get_ids(*book.pages[-1]))

    def test_each_size_and_kind_of_word_has_its_own_weight(self):
        book = Print()
        book.add_plain_page(100)
        for n in range(40):
            book.add_line("minora verba", 0.17 * (1.45 + 0.01 * (n % 3)), size=1)
            book.add_line("MDCXXXI. CAPITULUM", 0.17 * (1.3 + 0.01 * (n % 3)))
        self.assertEqual(book.find(), set())

    def test_bold_lines_show_a_face_in_a_book_of_any_length(self):
        """The Missale's station lines are 565 of 286,227 words. Blots are words in lines of plain ones."""
        book = Print()
        book.pages.append([])
        bold_lines = [book.add_line("Statio ad Petrum", 0.3) for _ in range(40)]
        mixed_lines = [book.add_line("eorum adversum lectio", [0.3, 0.17, 0.17]) for _ in range(120)]
        blots = {id(line.words[0]) for line in mixed_lines}
        for bold_words, word_count, is_face in ((_get_ids(*bold_lines), 300_000, True), (blots, 300_000, False),
                                                (_get_ids(*bold_lines[:33]), 300_000, False), (blots, 60_000, True),
                                                (_get_ids(*bold_lines[:6]), 100, False)):
            self.assertEqual(has_bold_face([*bold_lines, *mixed_lines], bold_words, word_count, 20), is_face)

    def test_smaller_and_larger_type_is_not_bold(self):
        """A caption's strokes are thick for its height, a heading's are thick in themselves."""
        for xheight, weight, stroke in ((15, 1.3, "as thick as the text's"), (30, 1.0, "half as thick again")):
            with self.subTest(stroke):
                book = Print()
                for _ in range(6):
                    book.add_plain_page()
                for _ in range(10):
                    book.add_line("Schema einer Zelle nach der Natur", 0.17 * weight, xheight=xheight)
                self.assertEqual(book.find(), set())
                bold = book.add_line("Schema einer Zelle nach der Natur", 0.17 * weight * 1.4, xheight=xheight)
                self.assertEqual(book.find(), _get_ids(bold))

    def test_a_paler_word_beside_bold_ones_is_bold(self):
        """The same weight behind plain words is chance."""
        book = Print(spread=0.06)
        for _ in range(6):
            book.add_plain_page()
        lines = [book.add_line("Pastores loquebantur ad invicem eorum versus lectio",
                               0.17 * np.array([1.4, 1.37, 1, 1.26, 1, 1, 1.26])) for _ in range(12)]
        self.assertEqual(book.find(), {id(word) for line in lines for word in line.words[:4]})

    def test_letters_with_thick_strokes_are_not_bold(self):
        book = Print()
        for _ in range(6):
            book.add_plain_page()
            for _ in range(20):
                book.add_line("eorum mwmwmw versus wwmwmm",
                              0.17 * np.array([1, 1.12, 1, 1.12]) * book.random.normal(1, 0.045, 4))
        bold = book.add_line("Matutinum lectio", 0.17 * 1.3)
        self.assertEqual(book.find(), _get_ids(bold))

    def test_a_dark_part_of_a_page_is_not_bold(self):
        """The ink is a tenth heavier in the lower half; a bold passage there stays bold, however long it is."""
        book = Print(spread=0.03)
        for _ in range(6):
            book.add_plain_page()
        for _ in range(30):
            book.add_line("eorum adversum lectio versus", 0.17 * 1.1 * book.random.normal(1, 0.03, 4))
        darker = book.add_line("adversum lectio", 0.17 * 1.25)
        bold = [book.add_line("Matutinum lectio", 0.17 * 1.1 * 1.3) for _ in range(30)]
        found = book.find()
        self.assertFalse(found & _get_ids(darker))
        self.assertLessEqual(_get_ids(*bold), found)

    def test_a_word_sticking_out_of_an_uneven_page_is_not_bold(self):
        book = Print(spread=0.03)
        for _ in range(12):
            book.add_plain_page()
        bold_word = book.add_line("eorum adversum lectio", 0.17 * np.array([1, 1.25, 1])).words[1]
        self.assertEqual(book.find(), {id(bold_word)})
        book.pages.append([])
        for _ in range(40):
            book.add_line("eorum adversum lectio versus", 0.17 * book.random.normal(1, 0.08, 4))
        chance = book.add_line("eorum adversum lectio", 0.17 * np.array([1, 1.25, 1]))
        bold = book.add_line("Matutinum lectio", 0.17 * 1.5)
        found = book.find()
        self.assertFalse(found & _get_ids(chance))
        self.assertLessEqual(_get_ids(bold), found)

    def test_a_page_that_is_half_bold_keeps_its_plain_words(self):
        """A list of books, titles in bold: the page's median weight lies between the two."""
        book = Print()
        for _ in range(6):
            book.add_plain_page()
        book.pages.append([])
        lines = [book.add_line("adversum lectio versus eorum quia Matutinum",
                               0.17 * np.array([1.4, 1.4, 1.4, 1, 1, 1]) * book.random.normal(1, 0.04, 6))
                 for _ in range(30)]
        found = book.find()
        titles, names = ({id(line.words[idx]) for line in lines for idx in part} for part in ((0, 1, 2), (3, 4, 5)))
        self.assertGreater(len(found & titles), 0.95 * len(titles))
        self.assertFalse(found & names)

    def test_notes_in_the_margin_are_judged_by_themselves(self):
        book, notes = Print(), []
        for _ in range(6):
            book.add_plain_page(line_count=20)
            for word_weights in book.random.normal(1.05, 0.1, (4, 3)):
                notes.append(book.add_line("vyrovnání poměrech Badeniho", 0.17 * word_weights))
            book.add_plain_page(line_count=20)
        heading = book.add_line("Ad Vesperas", 0.17 * 1.3)
        heavy_words = book.find() - _get_ids(heading)
        self.assertGreaterEqual(len(heavy_words), 3)  # beside the text's words they seem to be bold
        self.assertEqual(book.find(margin_notes=notes), _get_ids(heading))
        bold_note = notes[5]
        for word in bold_note.words:
            book.weights[id(word)], book.strokes[id(word)] = 0.17 * 1.8, 0.17 * 1.8 * 20
        self.assertEqual(book.find(margin_notes=notes), _get_ids(heading, bold_note))
        few_notes = notes[:9]  # they do not tell what is usual among them
        self.assertEqual(book.find(margin_notes=few_notes), heavy_words | _get_ids(heading, bold_note))

    def test_even_notes_in_the_margin_have_the_books_limit(self):
        book, notes = Print(), []
        for _ in range(6):
            book.add_plain_page()
            notes += [book.add_line("vyrovnání poměrech Badeniho", 0.17 * w)
                      for w in book.random.normal(0.9, 0.02, (2, 3))]
        note = notes[5]
        for weight, bold_notes in ((1.16, [note]), (1.04, [])):  # 1.29 and 1.16 times what the notes usually weigh
            for word in note.words:
                book.weights[id(word)], book.strokes[id(word)] = 0.17 * weight, 0.17 * weight * 20
            self.assertEqual(book.find(margin_notes=notes), _get_ids(*bold_notes), weight)

    def test_nothing_measured(self):
        self.assertEqual(find_bold_words([[]], {}, {}, {}, 20), set())


if __name__ == "__main__":
    unittest.main()
