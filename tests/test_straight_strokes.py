"""Straight strokes drawn straight: wavy stems made straight, and curves, italics and good type left as they are."""

import math
import unittest

from cassiodorus.stages.font_loop.straight_strokes import straighten_strokes

K = 0.5523  # a quarter circle's control points
STEM_LEFT, STEM_RIGHT, FOOT, TOP, WIDTH, HEIGHT = 110.0, 190.0, 30.0, 670.0, 300.0, 700.0


def draw_serifed_stem(waves: float = 0.0, lean: float = 0.0, right_step: float = 0.0) -> list:
    """An I whose stem's edges waver by so many units, and have a step in the middle of the right one."""
    def draw_edge(x: float, start: float, end: float, step: float) -> list:
        heights = [start + (end - start) * i / 32 for i in range(33)]
        return [(x + waves * math.sin(y / 25) + (step if y > HEIGHT / 2 else 0), y) for y in heights]

    points = [(0, 0), (WIDTH, 0), (WIDTH, FOOT), *draw_edge(STEM_RIGHT, FOOT, TOP, right_step), (WIDTH, TOP),
              (WIDTH, HEIGHT), (0, HEIGHT), (0, TOP), *draw_edge(STEM_LEFT, TOP, FOOT, 0), (0, FOOT)]
    slant = math.tan(math.radians(lean))
    points = [(x + slant * y, y) for x, y in points]
    return [[("M", points[0]), *(("L", p) for p in points[1:])]]


def draw_ring(radius: float, x: float = 0.0, y: float = 0.0) -> list:
    r, k = radius, K * radius
    return [("M", (x + r, y)), ("C", (x + r, y + k), (x + k, y + r), (x, y + r)),
            ("C", (x - k, y + r), (x - r, y + k), (x - r, y)), ("C", (x - r, y - k), (x - k, y - r), (x, y - r)),
            ("C", (x + k, y - r), (x + r, y - k), (x + r, y))]


def find_edge(contour: list, x: float, lean: float = 0.0) -> list[float]:
    """How far the points of the edge at x, between the serifs, lie from it; every edge has its ends at least."""
    slant = math.tan(math.radians(lean))
    points = [c[-1] for c in contour]
    return [px - slant * py - x for px, py in points if abs(px - slant * py - x) < 20 and FOOT - 1 <= py <= TOP + 1]


class StraightStrokesTest(unittest.TestCase):
    def test_a_wavy_stem_becomes_straight_and_upright(self):
        contour, = straighten_strokes({"I": draw_serifed_stem(waves=3)}, is_upright=True)["I"]
        for x in (STEM_LEFT, STEM_RIGHT):
            edge = find_edge(contour, x)
            self.assertGreaterEqual(len(edge), 2)
            self.assertLess(max(edge) - min(edge), 1.5)
            self.assertLess(abs(sum(edge) / len(edge)), 1.5)

    def test_a_step_in_a_stem_goes(self):
        contour, = straighten_strokes({"I": draw_serifed_stem(right_step=12)}, is_upright=True)["I"]
        edge = find_edge(contour, STEM_RIGHT)
        self.assertLess(max(edge) - min(edge), 1.5)

    def test_a_stem_that_leans_a_little_is_set_upright_only_in_an_upright_font(self):
        letters = {"I": draw_serifed_stem(waves=2, lean=1.5)}
        for is_upright, lean in ((True, 0.0), (False, 1.5)):
            contour, = straighten_strokes(letters, is_upright)["I"]
            middle = STEM_LEFT + (math.tan(math.radians(1.5)) * HEIGHT / 2 if is_upright else 0)
            edge = find_edge(contour, middle, lean)
            self.assertGreaterEqual(len(edge), 2)
            self.assertLess(max(edge) - min(edge), 1.5, is_upright)

    def test_straight_type_stays_as_it_is(self):
        contour, = straighten_strokes({"H": draw_serifed_stem()}, is_upright=True)["H"]
        corners = {(round(x), round(y)) for _, *points in contour for x, y in points[-1:]}
        self.assertEqual({(0, 0), (300, 0), (300, 30), (190, 30), (190, 670), (300, 670), (300, 700), (0, 700),
                          (0, 670), (110, 670), (110, 30), (0, 30)}, corners)

    def test_letters_with_curved_strokes_and_accents_are_left_alone(self):
        dot = [("M", (50, 800)), *(("L", (50 + 5 * i, 800 + 3 * math.sin(i))) for i in range(1, 40)), ("L", (150, 900))]
        wavy = draw_serifed_stem(waves=3)
        letters = {"O": [draw_ring(350)], "B": wavy, "i": wavy + [dot]}
        straightened = straighten_strokes(letters, is_upright=True)
        self.assertEqual(letters["O"], straightened["O"])
        self.assertEqual(letters["B"], straightened["B"])
        self.assertEqual(dot, straightened["i"][1])
        self.assertNotEqual(wavy[0], straightened["i"][0])

    def test_a_curve_between_two_strokes_stays_a_curve(self):
        """The bracket of a serif, a quarter circle from the stem to the foot."""
        r = 60
        contour = [("M", (0, 0)), ("L", (300, 0)), ("C", (300 - K * r, 0), (300 - r, r - K * r), (300 - r, r)),
                   ("L", (240, 600)), ("L", (0, 600)), ("L", (0, 0))]
        straightened, = straighten_strokes({"L": [contour]}, is_upright=True)["L"]
        curves = [c for c in straightened if c[0] == "C"]
        self.assertTrue(curves)
        middle = (300 - r * math.sin(math.pi / 4), r - r * math.cos(math.pi / 4))
        curve_points = []
        for before, command in zip(straightened, straightened[1:]):
            if command[0] == "C":
                (a, b, c, d) = (before[-1], *command[1:])
                curve_points += [tuple((1 - t) ** 3 * a[i] + 3 * (1 - t) ** 2 * t * b[i] + 3 * (1 - t) * t * t * c[i]
                                       + t ** 3 * d[i] for i in (0, 1)) for t in (0, 0.25, 0.5, 0.75, 1)]
        self.assertLess(min(math.dist(middle, p) for p in curve_points), 5)

    def test_a_short_foot_becomes_level(self):
        foot = [(90 * i / 30, 1.5 * math.sin(i) + 0.03 * (90 * i / 30)) for i in range(31)]
        contour = [("M", foot[0]), *(("L", p) for p in foot[1:]), ("L", (90, 700)), ("L", (0, 700)), ("L", foot[0])]
        straightened, = straighten_strokes({"l": [contour]}, is_upright=True)["l"]
        heights = [c[-1][1] for c in straightened if c[-1][1] < 100]
        self.assertGreaterEqual(len(heights), 2)
        self.assertLess(max(heights) - min(heights), 0.1)

    def test_an_edge_that_bends_is_not_made_one_line(self):
        height, bend = 600, 6.5
        edge = [(200 + bend * (1 - (2 * i / 60 - 1) ** 2), height * i / 60) for i in range(61)]
        contour = [("M", (0, 0)), *(("L", p) for p in edge), ("L", (0, height)), ("L", (0, 0))]
        straightened, = straighten_strokes({"l": [contour]}, is_upright=False)["l"]
        points = sorted((c[-1] for c in straightened if c[-1][0] > 150), key=lambda p: p[1])
        middle = next(a[0] + (b[0] - a[0]) * (height / 2 - a[1]) / (b[1] - a[1]) for a, b in zip(points, points[1:])
                      if a[1] <= height / 2 < b[1])
        self.assertGreater(middle - (points[0][0] + points[-1][0]) / 2, bend / 2)

    def test_every_outline_stays_closed_and_near_the_traced_one(self):
        for waves in (0, 2, 4):
            traced = draw_serifed_stem(waves=waves, lean=1)[0]
            contour, = straighten_strokes({"I": [traced]}, is_upright=False)["I"]
            points = [c[-1] for c in contour]
            for i, point in enumerate(points):
                following = points[(i + 1) % len(points)]
                self.assertGreater(math.dist(point, following) + (i == len(points) - 1), 0)
            for x, y in points:
                self.assertLess(min(math.dist((x, y), c[-1]) for c in traced), 25)


if __name__ == "__main__":
    unittest.main()
