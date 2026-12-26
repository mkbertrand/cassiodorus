"""Bumps that a letter's prints do not agree on, taken out of its outline (stages/font_loop/outline_smoothing.py)."""

import unittest

import numpy as np

from cassiodorus.stages.font_loop.outline_smoothing import estimate_edge_errors, smooth_contour

RADIUS_UPM = 300.0


def draw_ring(bump_upm: float, bump_count: int = 24) -> list[tuple]:
    """A round of radius 300 whose edge goes up and down so far, so many times."""
    angles = np.linspace(0, 2 * np.pi, 361)
    radii = RADIUS_UPM + bump_upm * np.sin(bump_count * angles)
    points = [(float(r * np.cos(a)), float(r * np.sin(a))) for r, a in zip(radii, angles)]
    return [("M", points[0]), *(("L", p) for p in points[1:])]


def draw_square(side_upm: float, bump_upm: float) -> list[tuple]:
    """A square whose lower side goes up and down."""
    lower = [(float(x), float(bump_upm * np.sin(np.pi * x / 50))) for x in np.arange(0, side_upm + 1, 5)]
    return [("M", lower[0]), *(("L", p) for p in lower[1:]), ("L", (side_upm, side_upm)), ("L", (0.0, side_upm)),
            ("L", (0.0, 0.0))]


def measure_unevenness(contour: list[tuple]) -> float:
    """How far the round's edge strays from its radius, on average."""
    points = np.array([c[-1] for c in contour])
    for i, command in enumerate(contour[1:], 1):  # and the middle of each curve
        if command[0] == "C":
            start, first, second, end = (np.array(p) for p in (contour[i - 1][-1], *command[1:]))
            points = np.vstack([points, (start + 3 * first + 3 * second + end) / 8])
    return float(np.abs(np.hypot(*points.T) - RADIUS_UPM).mean())


def state_error(error_upm: float):
    return lambda points: np.full(len(points), error_upm)


class SmoothContourTest(unittest.TestCase):
    def test_bumps_as_small_as_the_error_go(self):
        self.assertGreater(measure_unevenness(draw_ring(4.0)), 2.0)
        self.assertLess(measure_unevenness(smooth_contour(draw_ring(4.0), state_error(12.0))), 0.7)

    def test_bumps_that_every_print_has_stay(self):
        self.assertGreater(measure_unevenness(smooth_contour(draw_ring(4.0), state_error(0.5))), 2.0)

    def test_corners_stay_and_the_side_between_them_is_straightened(self):
        smoothed = smooth_contour(draw_square(400.0, 3.0), state_error(12.0))
        ends = np.array([c[-1] for c in smoothed])
        for corner in ((0, 0), (400, 0), (400, 400), (0, 400)):
            self.assertLess(np.hypot(*(ends - corner).T).min(), 6.0, corner)
        lower_side = ends[(ends[:, 1] < 50) & (ends[:, 0] > 60) & (ends[:, 0] < 340)]
        self.assertLess(np.abs(lower_side[:, 1]).max() if len(lower_side) else 0.0, 1.0)
        self.assertLess(len(smoothed), 25)  # curves, not a point every few units

    def test_a_round_keeps_its_size(self):
        self.assertLess(measure_unevenness(smooth_contour(draw_ring(0.0), state_error(12.0))), 0.5)

    def test_a_small_contour_is_left_alone(self):
        dot = draw_square(30.0, 0.0)
        self.assertIs(dot, smooth_contour(dot, state_error(12.0)))

    def test_a_small_round_keeps_its_shape(self):
        ring = [(c[0], tuple(v / 8 for v in c[1])) for c in draw_ring(0.0)]  # like the dot of an i
        smoothed = np.array([c[-1] for c in smooth_contour(ring, state_error(12.0))])
        self.assertLess(np.abs(np.hypot(*smoothed.T) - RADIUS_UPM / 8).max(), 1.0)


class EdgeErrorsTest(unittest.TestCase):
    def setUp(self):
        """Prints of an upright edge that stands 2 pixels to one side or the other, 12 pixels wide."""
        x = np.arange(80)
        first, second = (np.tile(np.clip((x - 40 - shift) / 12 + 0.5, 0, 1), (30, 1)) for shift in (-2, 2))
        self.mean = ((first + second) / 2).astype(np.float32)
        self.mean_square = (first ** 2 + second ** 2) / 2

    def estimate(self, **print_counts: int) -> dict[str, float]:
        errors = estimate_edge_errors(dict.fromkeys(print_counts, self.mean),
                                      dict.fromkeys(print_counts, self.mean_square), print_counts)
        return {key: float(np.median(image[5:-5, 40])) for key, image in errors.items()}

    def test_the_error_falls_with_the_prints(self):
        errors = self.estimate(a=16, b=64)
        self.assertAlmostEqual(0.5, errors["a"], delta=0.15)
        self.assertAlmostEqual(2.0, errors["a"] / errors["b"], delta=0.15)

    def test_a_letter_printed_once_has_the_spread_of_the_others(self):
        same = np.where(np.arange(80) > 40, 1.0, 0.0)[None].repeat(30, 0).astype(np.float32)
        errors = estimate_edge_errors({"a": self.mean, "z": self.mean}, {"a": self.mean_square, "z": self.mean ** 2},
                                      {"a": 64, "z": 1})
        self.assertAlmostEqual(2.0, float(np.median(errors["z"][5:-5, 40])), delta=0.5)
        self.assertEqual(0.0, float(estimate_edge_errors({"z": same}, {"z": same ** 2}, {"z": 1})["z"].max()))


if __name__ == "__main__":
    unittest.main()
