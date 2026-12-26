"""Pages printed sideways: noticed, and turned so that their print stands upright."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cassiodorus.shared.core.workspace import Workspace
from cassiodorus.shared.model import Page, PageImages
from cassiodorus.stages.assets.page_color import load_color_page
from cassiodorus.stages.preprocess import preprocess_stage
from cassiodorus.stages.preprocess.page_orientation import (
    find_letters,
    find_quarter_turns,
    is_sideways,
    measure_foot_lead,
)

LINES = (
    "the table of the old kings that held", "both lands of the lord after the fall", "duke Albert and his third child",
    "had left all that he had to the abbot", "both held the old tithe for the debt", "that his dead father had built",
)
WIDTH, HEIGHT = 1300, 1800


def draw_page(lines: tuple[str, ...] = LINES, seed: int = 0) -> np.ndarray:
    """An upright page of black print on white paper."""
    page = np.full((HEIGHT, WIDTH), 255, np.uint8)
    for line_idx in range(20):
        text = lines[(line_idx + seed) % len(lines)]
        cv2.putText(page, text, (120, 200 + 70 * line_idx), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3, cv2.LINE_AA)
    return page


def letters_of(page: np.ndarray) -> np.ndarray:
    return find_letters(page < 128)


class SidewaysTest(unittest.TestCase):
    def setUp(self):
        self.page = draw_page()
        self.foot_lead = measure_foot_lead([letters_of(draw_page(seed=1))])

    def test_only_a_page_with_its_letters_above_each_other_is_sideways(self):
        self.assertFalse(is_sideways(letters_of(self.page)))
        self.assertTrue(is_sideways(letters_of(np.rot90(self.page))))
        self.assertTrue(is_sideways(letters_of(np.rot90(self.page, 3))))

    def test_an_upright_page_number_changes_nothing(self):
        page = np.ascontiguousarray(np.rot90(self.page))
        cv2.putText(page, "188", (80, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3, cv2.LINE_AA)
        self.assertTrue(is_sideways(letters_of(page)))

    def test_a_heading_printed_sideways_does_not_turn_the_page(self):
        self.page[:900, 40:110] = np.rot90(self.page[140:210, 100:1000])
        self.assertFalse(is_sideways(letters_of(self.page)))

    def test_a_picture_or_an_empty_page_is_not_sideways(self):
        dots = np.zeros((HEIGHT, WIDTH), bool)
        for x, y in np.random.default_rng(0).integers(50, 1250, (900, 2)):
            dots[y:y + 12, x:x + 9] = True
        self.assertFalse(is_sideways(find_letters(dots)))
        self.assertFalse(is_sideways(find_letters(np.zeros((HEIGHT, WIDTH), bool))))
        few = np.full((HEIGHT, WIDTH), 255, np.uint8)
        cv2.putText(few, "the old house", (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3, cv2.LINE_AA)
        self.assertFalse(is_sideways(letters_of(np.rot90(few))))

    def test_its_letters_tell_which_way_up_it_is(self):
        self.assertGreater(self.foot_lead, 0.3)
        for turned_left in (1, 3):
            letters = letters_of(np.rot90(self.page, turned_left))
            self.assertEqual(find_quarter_turns(letters, self.foot_lead), 4 - turned_left)

    def test_type_whose_tops_are_level_tells_it_too(self):
        """As Cyrillic, with more letters below the line than above; here Latin print upside down."""
        page, other = (np.rot90(draw_page(seed=seed), 2) for seed in (0, 1))
        foot_lead = measure_foot_lead([letters_of(other)])
        self.assertLess(foot_lead, -0.3)
        self.assertEqual(find_quarter_turns(letters_of(np.rot90(page)), foot_lead), 3)

    def test_a_page_stays_where_nothing_tells(self):
        capitals = draw_page(("THE TABLE OF THE OLD KINGS",))
        self.assertEqual(find_quarter_turns(letters_of(np.rot90(capitals)), self.foot_lead), 0)
        self.assertEqual(find_quarter_turns(letters_of(np.rot90(self.page)), 0.05), 0)


class StageTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Workspace(Path(folder.name))

    def write_page(self, index: int, image: np.ndarray) -> Page:
        page_folder = self.workspace.root / f"pages/{index:04d}"
        page_folder.mkdir(parents=True)
        cv2.imwrite(str(page_folder / "master.png"), image)
        cv2.imwrite(str(page_folder / "bilevel.png"), np.where(image < 128, 0, 255).astype(np.uint8))
        path = f"pages/{index:04d}/"
        return Page(index, image.shape[1], image.shape[0], 200.0,
                    PageImages(path + "master.png", bilevel=path + "bilevel.png"))

    def test_only_the_sideways_pages_of_a_book_are_turned(self):
        images = [draw_page(), np.rot90(draw_page(seed=2)), draw_page(seed=3), np.rot90(draw_page(), 3)]
        pages = [self.write_page(page_idx, image) for page_idx, image in enumerate(images)]
        environment = SimpleNamespace(workers=1, workspace=self.workspace)
        self.assertEqual(preprocess_stage._find_sideways_pages(pages, environment), {1: 3, 3: 1})
        self.assertEqual(preprocess_stage._find_sideways_pages([pages[0], pages[2]], environment), {})

    def test_its_cleaned_and_its_colored_images_are_turned_alike(self):
        upright = np.repeat(draw_page()[..., None], 3, axis=2)
        upright[190:300, 100:700, 2] = 200  # red print, by which the side can be told
        page = self.write_page(0, np.rot90(upright))
        [cleaned] = preprocess_stage.PageCleaner(target_letter=0).process(
            Page(0, page.width, page.height, 200.0, page.images, quarter_turns=3), self.workspace)
        self.assertEqual((cleaned.width, cleaned.height), (WIDTH, HEIGHT))
        gray = cv2.imread(str(self.workspace.to_absolute(cleaned.images.gray)), cv2.IMREAD_GRAYSCALE)
        color = load_color_page(cleaned, self.workspace)
        self.assertGreater(np.corrcoef(gray[::3, ::3].ravel(), upright[::3, ::3, 1].ravel())[0, 1], 0.9)
        self.assertGreater(np.corrcoef(color[::3, ::3, 1].ravel(), upright[::3, ::3, 1].ravel())[0, 1], 0.9)


if __name__ == "__main__":
    unittest.main()
