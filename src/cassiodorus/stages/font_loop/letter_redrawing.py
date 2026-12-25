"""Blurry letters drawn anew by a small neural network: an experiment, off unless `--set font_loop.redrawing=1`.

Taking the scan's blur out of an averaged letter (shape_sharpening.py) does not bring back what the blur has wiped out:
in small type the serifs come out as stumps and the thin strokes break. The network knows how letters are made. It has
seen those of published typefaces printed, scanned and averaged in simulation, and gives, for an average, the letter it
was printed with.

What it draws is a guess, so three rules bind it. Sharp averages are left alone (average_shapes.py): there it does worse
than sharpening. How heavy a font's letters are, their averages tell and not the network: all its edges are moved out or
in by the one distance at which the letters, blurred again, explain their averages best. And a letter is only taken if
it explains its average about as well as the sharpened letter does; otherwise that one stays. The rules need no truth to
compare with, so they hold on real pages as on simulated ones. The sharpened letter is kept beside the redrawn one until
its pieces and holes are checked (letter_wholeness.py).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cassiodorus.shared.core.stage_runner import MissingTool

# the averaged letter, the sharpened one, the blur, the size of the print, the letter's cut -> the redrawn letter's
# ink, above 0 where there is some
LetterNetwork = Callable[[np.ndarray], np.ndarray]

NETWORK_ROWS, NETWORK_COLUMNS = 160, 192  # pixels of the network's canvas, which is half as fine as the averages'
CANVAS_REDUCTION_FACTOR = 2
BLUR_UNIT_PX, XHEIGHT_UNIT_PX = 8.0, 30.0  # what a blur and an x-height of 1 are to the network
EDGE_ENLARGEMENT = 4  # the network's canvas is enlarged so many times for its letters' edges to be found
# how much worse than the sharpened letter it may explain its average: that one follows the paper's grain too, so that
# even the true letter does up to 1.2 times as badly; letters mixed up or cut in two do twice as badly or worse
MAX_MISFIT_RATIO, MAX_ADDED_MISFIT = 1.3, 0.002
MIN_EXPLAINED_INK_SHARE = 0.3  # share of the average's darkness that a letter must account for to explain it at all
MISFIT_REACH_BLURS = 2.0  # how far around the letters the average is explained, in blurs...
MIN_MISFIT_REACH_PX = 3  # ...and in pixels of the network's canvas, at least
EDGE_OFFSETS_PX = np.arange(-10, 11) / 10  # by which a font's redrawn edges may be moved, on the network's canvas
MAX_LETTERS_FOR_WEIGHT = 30  # letters, the commonest, that tell by how much


@dataclass(frozen=True)
class AveragedLetter:
    average: np.ndarray  # darkness, on the font builder's canvas
    sharpened: np.ndarray  # the same without its blur
    cut: tuple[float, float]  # the columns it lies between
    print_count: int
    print_xheight_px: float  # x-height of its prints on the page


@dataclass(frozen=True)
class _Drawing:
    """A letter on the network's canvas."""

    ink: np.ndarray  # what the network drew
    average: np.ndarray
    sharpened: np.ndarray
    in_cut: np.ndarray  # 1 between the letter's cuts
    left: int  # column that the font builder's canvas begins at


def load_letter_network(model_file: Path) -> LetterNetwork:
    if not model_file.is_file():
        raise MissingTool(f"stage 6 redraws blurry letters with the model {model_file}, which is not there "
                          "(--set font_loop.redrawing=0 does without)")
    network = cv2.dnn.readNetFromONNX(str(model_file))

    def draw(inputs: np.ndarray) -> np.ndarray:
        network.setInput(inputs[None])
        return network.forward()[0, 0].copy()

    return draw


def redraw_letters(letters: dict[str, AveragedLetter], blur: float, solid_ink: float,
                   network: LetterNetwork) -> dict[str, np.ndarray]:
    """The letters of a font that are better drawn anew, as ink from 0 to 1 on the font builder's canvas.

    `blur` and `solid_ink` are the averages' (shape_sharpening.py), in pixels and in darkness. Punctuation is left
    alone: the network draws a long dash as two or three."""
    letters = {key: letter for key, letter in letters.items() if any(character.isalnum() for character in key)}
    ink_blur = blur * solid_ink / CANVAS_REDUCTION_FACTOR  # as wide as it is for ink that is solid at 1
    drawings = {key: _draw_letter(letter, ink_blur, solid_ink, network) for key, letter in letters.items()}
    edge_offset = _fit_edge_offset(drawings, letters, ink_blur)
    redrawn = {}
    for key, drawing in drawings.items():
        image = _move_edges(_measure_edge_distances(drawing.ink), edge_offset)
        if _is_as_good(image, drawing, ink_blur):
            redrawn[key] = _return_to_canvas(image, drawing.left, letters[key].average.shape)
    return redrawn


def _draw_letter(letter: AveragedLetter, ink_blur: float, solid_ink: float, network: LetterNetwork) -> _Drawing:
    left = NETWORK_COLUMNS // 2 - round(letter.average.shape[1] / CANVAS_REDUCTION_FACTOR / 2)
    average, sharpened = _place_on_network(letter.average, left), _place_on_network(letter.sharpened, left)
    cut_left, cut_right = (left + end / CANVAS_REDUCTION_FACTOR for end in letter.cut)
    columns = np.arange(NETWORK_COLUMNS)
    in_cut = np.clip(columns - cut_left + 0.5, 0, 1) * np.clip(cut_right - columns + 0.5, 0, 1)
    in_cut = np.broadcast_to(in_cut.astype(np.float32), average.shape)
    inputs = np.stack([average / solid_ink, sharpened, np.full_like(average, ink_blur / BLUR_UNIT_PX),
                       np.full_like(average, letter.print_xheight_px / XHEIGHT_UNIT_PX), in_cut])
    return _Drawing(network(inputs.astype(np.float32)), average, sharpened, in_cut, left)


def _fit_edge_offset(drawings: dict[str, _Drawing], letters: dict[str, AveragedLetter], ink_blur: float) -> float:
    """How far, in pixels of the network's canvas, the font's edges are to be moved out for its letters, blurred again,
    to explain their averages best: one offset for all, by the letters printed most."""
    single_letters = [key for key in drawings if len(key) == 1 and key.isalpha()] or list(drawings)
    common_letters = sorted(single_letters, key=lambda key: -letters[key].print_count)[:MAX_LETTERS_FOR_WEIGHT]
    squared_misfits = np.zeros(len(EDGE_OFFSETS_PX))
    for key in common_letters:
        drawing = drawings[key]
        edge_distances = _measure_edge_distances(drawing.ink)
        images = [_move_edges(edge_distances, offset, 1) for offset in EDGE_OFFSETS_PX]
        is_near = _find_surroundings(images[-1] >= 0.5, drawing, ink_blur)
        if is_near.any():
            squared_misfits += letters[key].print_count * np.array(
                [_measure_misfit(image, drawing.average, ink_blur, is_near) for image in images]) ** 2
    return float(EDGE_OFFSETS_PX[int(np.argmin(squared_misfits))]) if squared_misfits.any() else 0.0


def _measure_edge_distances(ink: np.ndarray) -> np.ndarray:
    """How far each point of the enlarged canvas lies inside the ink's edge, in pixels of the network's canvas; below 0
    outside."""
    is_ink = (cv2.resize(ink, None, fx=EDGE_ENLARGEMENT, fy=EDGE_ENLARGEMENT, interpolation=cv2.INTER_CUBIC)
              > 0).astype(np.uint8)
    inside, outside = cv2.distanceTransform(is_ink, cv2.DIST_L2, 5), cv2.distanceTransform(1 - is_ink, cv2.DIST_L2, 5)
    return (inside - outside - np.where(is_ink, 0.5, -0.5).astype(np.float32)) / EDGE_ENLARGEMENT


def _move_edges(edge_distances: np.ndarray, offset: float, enlargement: int = CANVAS_REDUCTION_FACTOR) -> np.ndarray:
    """The letter with its edges `offset` pixels further out, on a canvas so many times as fine as the network's."""
    image = np.clip(enlargement * (edge_distances + offset) + 0.5, 0, 1)
    size = NETWORK_COLUMNS * enlargement, NETWORK_ROWS * enlargement
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _is_as_good(image: np.ndarray, drawing: _Drawing, ink_blur: float) -> bool:
    """Whether the redrawn letter explains its average about as well as the sharpened one."""
    redrawn = _reduce(image)
    sharpened = np.clip((drawing.sharpened - 0.5) * 3 + 0.5, 0, 1).astype(np.float32)
    is_near = _find_surroundings((redrawn >= 0.5) | (sharpened >= 0.5), drawing, ink_blur)
    if not is_near.any():
        return False
    old_misfit, new_misfit = (_measure_misfit(letter, drawing.average, ink_blur, is_near)
                              for letter in (sharpened, redrawn))
    return new_misfit <= MAX_MISFIT_RATIO * old_misfit + MAX_ADDED_MISFIT


def _find_surroundings(is_ink: np.ndarray, drawing: _Drawing, ink_blur: float) -> np.ndarray:
    """The letter and what lies as near to it as its blurred ink reaches, between its cuts."""
    reach = max(MIN_MISFIT_REACH_PX, round(MISFIT_REACH_BLURS * ink_blur))
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    return (cv2.dilate(is_ink.astype(np.uint8), kernel) > 0) & (drawing.in_cut > 0.5)


def _measure_misfit(letter: np.ndarray, average: np.ndarray, ink_blur: float, is_near: np.ndarray) -> float:
    """What the letter, blurred again, leaves unexplained of its average, with the ink and paper that suit it best."""
    reblurred = cv2.GaussianBlur(letter, (0, 0), max(ink_blur, 0.3))[is_near]
    reblurred, darkness = reblurred - reblurred.mean(), average[is_near] - average[is_near].mean()
    ink = float((reblurred * darkness).sum() / max(float((reblurred ** 2).sum()), 1e-6))
    return float(np.sqrt(np.mean((darkness - ink * reblurred) ** 2))) if ink > MIN_EXPLAINED_INK_SHARE else 1.0


def _place_on_network(image: np.ndarray, left: int) -> np.ndarray:
    placed, reduced = np.zeros((NETWORK_ROWS, NETWORK_COLUMNS), np.float32), _reduce(image)
    height = min(reduced.shape[0], NETWORK_ROWS)
    placed[:height, left:left + reduced.shape[1]] = reduced[:height]
    return placed


def _return_to_canvas(image: np.ndarray, left: int, shape: tuple[int, int]) -> np.ndarray:
    first_column = left * CANVAS_REDUCTION_FACTOR
    part = image[:shape[0], first_column:first_column + shape[1]]
    canvas = np.zeros(shape, np.float32)
    canvas[:part.shape[0], :part.shape[1]] = part
    return canvas


def _reduce(image: np.ndarray) -> np.ndarray:
    size = image.shape[1] // CANVAS_REDUCTION_FACTOR, image.shape[0] // CANVAS_REDUCTION_FACTOR
    return cv2.resize(image.astype(np.float32), size, interpolation=cv2.INTER_AREA)
