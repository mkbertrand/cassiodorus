"""Checks of the training code for the network that redraws blurry letters. They need PyTorch: test_letter_training.py
runs them in the environment that has it."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cassiodorus.offline.training.letter_network import LetterRedrawer, stack_inputs
from cassiodorus.offline.training.letter_prints import blur_images, place_letters, print_letters, sharpen
from cassiodorus.offline.training.train_letter_network import TypefaceLetters

ROWS, COLUMNS = 160, 192


def draw_bars(widths, top=64, foot=114):
    """Upright bars in the canvas's middle, as distances to their edge, and their ink's first and last columns."""
    columns, rows = torch.arange(COLUMNS)[None, None] + 0.5, torch.arange(ROWS)[None, :, None] + 0.5
    widths = torch.tensor(widths, dtype=torch.float32)[:, None, None]
    beside = widths / 2 - (columns - COLUMNS / 2).abs()
    distances = torch.minimum(beside, torch.minimum(rows - top, foot - rows)).clamp(-12.7, 12.7)
    has_ink = (distances > 0).any(1).float()
    return distances, torch.stack((has_ink.argmax(1), COLUMNS - has_ink.flip(1).argmax(1)), 1)


def print_bars(count, seed=1):
    distances, ends = draw_bars([12.0] * count)
    generator = torch.Generator().manual_seed(seed)
    return print_letters(distances[:, None], ends, distances[:, None, None].expand(count, 4, 2, ROWS, COLUMNS),
                         ends[:, None, None].expand(count, 4, 2, 2), 0, generator)


class LetterPrintsTest(unittest.TestCase):
    def test_letters_are_placed(self):
        distances, ends = draw_bars([12.0, 20.0])
        placed, placed_ends = place_letters(distances, ends, torch.tensor([1.0, 1.5]), torch.tensor([10.0, 0.0]))
        rows = [torch.nonzero((image > 0).any(1)).flatten()[[0, -1]].tolist() for image in placed]
        self.assertEqual(rows[0], [74, 123])
        self.assertAlmostEqual(rows[1][1] - rows[1][0], 75, delta=1.5)
        self.assertEqual(int((placed[1, 85] > 0).sum()), 30)
        self.assertEqual(placed_ends[1].tolist(), [81.0, 111.0])
        self.assertAlmostEqual(float(placed[1].max()), 9.5 * 1.5, delta=0.1)  # distances grow with the letter

    def test_the_average_is_the_true_letter_blurred(self):
        letters = print_bars(32)
        is_letter = letters.in_cut > 0.5
        blurred, less, more = (blur_images(letters.truth, share * letters.blur) for share in (1.0, 0.75, 1.33))
        error, error_of_less, error_of_more = (float((image - letters.average)[is_letter].pow(2).mean().sqrt())
                                               for image in (blurred, less, more))
        self.assertLess(error, 0.1)
        self.assertLess(error, min(error_of_less, error_of_more))
        self.assertAlmostEqual(float((letters.average - blurred)[is_letter].mean()), 0.0, delta=0.04)

    def test_neighbours_stand_beside_the_cut(self):
        letters = print_bars(16)
        columns = torch.arange(COLUMNS)
        for average, in_cut in zip(letters.average[:, 0], letters.in_cut[:, 0, 0]):
            inside = columns[in_cut > 0.5]
            for beside in (average[70:110, :inside[0]], average[70:110, inside[-1] + 1:]):
                self.assertGreater(float(beside.max()), 0.3)
            for beyond in (average[:, :inside[0] - 27], average[:, inside[-1] + 28:]):
                self.assertEqual(float(beyond.max()), 0.0)  # the font loop shows no more

    def test_sharpening_takes_the_blur_out(self):
        bars = (draw_bars([12.0, 20.0])[0][:, None] + 0.5).clamp(0, 1)
        blur = torch.tensor([3.0, 3.0])
        widths = (sharpen(blur_images(bars, blur), blur) >= 0.5)[:, 0, 90].sum(1)
        self.assertEqual(widths.tolist(), [12, 20])


class LetterNetworkTest(unittest.TestCase):
    def test_untrained_it_gives_the_sharpened_letter_back(self):
        letters = print_bars(4)
        sharpened = sharpen(letters.average, letters.blur)
        inputs = stack_inputs(letters.average, sharpened, letters.blur, letters.print_xheight, letters.in_cut)
        with torch.no_grad():
            drawn = LetterRedrawer()(inputs)
        is_letter = letters.in_cut > 0.99
        self.assertTrue(torch.equal((drawn > 0)[is_letter], (sharpened > 0.5)[is_letter]))
        self.assertAlmostEqual(float(inputs[2, 2, 0, 0]), float(letters.blur[2]) / 8, places=5)
        self.assertAlmostEqual(float(inputs[2, 3, 0, 0]), float(letters.print_xheight[2]) / 30, places=5)


class TypefaceLettersTest(unittest.TestCase):
    def test_no_letter_has_its_usual_place(self):
        """A network that knows the rows of small letters stretches real letters to fill them."""
        distances, _ = draw_bars([12.0] * 24)
        with tempfile.TemporaryDirectory() as folder:
            np.save(Path(folder) / "distances.npy", (distances * 10).round().numpy().astype(np.int8))
            lines = [f"{row},{'train' if row < 20 else 'test'},Bars,Regular,l,bars{row // 12}.otf" for row in range(24)]
            (Path(folder) / "letters.csv").write_text("\n".join(["row,split,family,style,character,file", *lines]))
            letters = TypefaceLetters.load(Path(folder), "cpu")
        self.assertEqual(letters.unseen_rows.tolist(), [20, 21, 22, 23])
        self.assertEqual((int(letters.first_neighbour_rows[15]), int(letters.end_neighbour_rows[15])), (12, 24))
        batch = letters.simulate(letters.learned_rows, 0, torch.Generator().manual_seed(3))
        has_ink = (batch.truth[:, 0] > 0.5).any(2).float()
        tops, heights = has_ink.argmax(1).float(), has_ink.sum(1)
        self.assertGreater(float(tops.std()), 8.0)
        self.assertGreater(float(heights.max() / heights.min()), 1.15)


if __name__ == "__main__":
    unittest.main()
