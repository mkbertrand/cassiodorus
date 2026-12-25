"""Averaged letters as the font loop sees them, made from the letters of published typefaces: what the network that
redraws blurry letters (stages/font_loop/letter_redrawing.py) learns from.

A letter is pressed a little rounder and heavier or lighter than the type, printed several times between other letters
of its typeface, each time slightly moved, bent and inked, averaged, and scanned: blurred by the lens and by the page's
pixels, with grain, uneven ink, paper that is not white and a faint halo. All of it happens on the network's canvas, on
which letters have an x-height of 50 pixels.

No letter stands where another stood: each is made larger or smaller and moved up or down. A network trained without
that knew the rows that small letters fill and stretched real ones, 47 pixels high, to fill them.

Runs in the environment with PyTorch (.venv-kraken); imports nothing from Cassiodorus.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

XHEIGHT_PX = 50.0  # of the network's canvas, as all lengths here unless said otherwise
MIN_MAX_PRINT_XHEIGHT_PX = 9.0, 70.0  # x-height on the scanned page, in its pixels
MIN_MAX_SPREAD_PX = -0.6, 2.2  # ink beyond the type's edge
MAX_PRESS_BLUR_PX = 1.8  # rounds the type's corners
MIN_MAX_LETTER_GAP_PX = 1.5, 11.0
MAX_PRINT_COUNT = 300
DRAWN_PRINTS = 4  # as many prints are drawn; more of them only thin the grain
MAX_KNOWN_PRINTS = 4  # letters printed no oftener are not blurred by their prints' places, which are drawn
MIN_MAX_LENS_BLUR = 0.35, 1.15  # pixels of the page
MAX_HALO_SHARE = 0.08  # of the ink, which lands 4 to 7 blurs away; small type of the 1852 Missale: 0.04 to 0.05
HALO_PROBABILITY = 0.7
MAX_PAPER_DARKNESS = 0.08
VISIBLE_MARGIN_PX = 25  # beyond the letter's cut the font loop shows no more
FAR_FROM_INK_PX = -12.7  # what the letters' distances hold at most


@dataclass(frozen=True)
class SimulatedLetters:
    """A batch: images [n, 1, rows, columns], one value per letter for the rest."""

    truth: torch.Tensor  # the letters' ink, 0 to 1
    average: torch.Tensor
    blur: torch.Tensor  # sigma in pixels
    print_xheight: torch.Tensor  # in pixels of the page
    in_cut: torch.Tensor


def place_letters(distances: torch.Tensor, ink_ends: torch.Tensor, size: torch.Tensor,
                  rows_down: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Letters [n, rows, columns], as distances to their edge, made `size` times as large about the canvas's middle and
    moved down; and their ink's first and last columns [n, 2]."""
    n, height, width = distances.shape
    columns = torch.arange(width, device=distances.device)[None, None] + 0.5 - width / 2
    rows = torch.arange(height, device=distances.device)[None, :, None] + 0.5 - height / 2
    x = columns / size[:, None, None] * 2 / width
    y = (rows - rows_down[:, None, None]) / size[:, None, None] * 2 / height
    grid = torch.stack((x.expand(n, height, width), y.expand(n, height, width)), -1)
    placed = F.grid_sample(distances[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    return placed * size[:, None, None], width / 2 + (ink_ends - width / 2) * size[:, None]


def print_letters(letters: torch.Tensor, ink_ends: torch.Tensor, neighbours: torch.Tensor,
                  neighbour_ends: torch.Tensor, fattening: int = 0,
                  generator: torch.Generator | None = None) -> SimulatedLetters:
    """Print, average and scan a batch of letters, given as distances to their edge (above 0 inside).

    letters: [n, 1, rows, columns]; neighbours: [n, DRAWN_PRINTS, 2, rows, columns], the letters before and after it
    in each print; the ends are their ink's first and last columns. All are made `fattening` columns wider each way."""
    n, _, height, width = letters.shape
    device = letters.device

    def draw(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, device=device, generator=generator)

    def draw_normal() -> torch.Tensor:
        return torch.randn(n, device=device, generator=generator)

    def draw_field(grain: torch.Tensor) -> torch.Tensor:
        field = blur_images(torch.randn(letters.shape, device=device, generator=generator), grain)
        return field / _spread(field.flatten(1).std(1))

    widening = torch.tensor([-fattening, fattening], device=device)
    ink_ends, neighbour_ends = ink_ends + widening, neighbour_ends + widening
    pressed = blur_images(_fatten(letters, fattening), draw(0.0, MAX_PRESS_BLUR_PX))
    usual_spread = draw(*MIN_MAX_SPREAD_PX)
    truth = _to_ink(pressed, usual_spread)

    print_xheight = torch.exp(draw(*map(math.log, MIN_MAX_PRINT_XHEIGHT_PX)))
    page_pixel = XHEIGHT_PX / print_xheight
    unevenness, gap = draw(0.0, 1.2), draw(*MIN_MAX_LETTER_GAP_PX)
    print_count = torch.exp(draw(0, math.log(MAX_PRINT_COUNT))).round()
    drawn_count, is_rare = print_count.clamp(1, DRAWN_PRINTS), print_count <= MAX_KNOWN_PRINTS
    misplacement, stretch, bend = draw(0.05, 0.45) * page_pixel, draw(0, 0.02), draw(0, 0.3) * page_pixel
    average = torch.zeros_like(letters)
    for k in range(DRAWN_PRINTS):
        spread, printed = usual_spread + unevenness * draw_normal(), pressed
        for side in (0, 1):
            this_gap, ends = gap * draw(0.7, 1.3), neighbour_ends[:, k, side]
            move = ink_ends[:, 0] - this_gap - ends[:, 1] if side == 0 else ink_ends[:, 1] + this_gap - ends[:, 0]
            neighbour = _fatten(neighbours[:, k, side][:, None], fattening)
            printed = torch.maximum(printed, _move_right(neighbour, move.round().long()))
        waves = F.interpolate(torch.randn(n, 2, 5, 6, device=device, generator=generator), size=(height, width),
                              mode="bicubic", align_corners=True) * _spread(bend)
        placing = misplacement * is_rare * (drawn_count > 1)
        printed = _warp(printed, stretch * draw_normal(), stretch * 0.5 * draw_normal(), placing * draw_normal(),
                        placing * draw_normal(), waves)
        average = average + _to_ink(printed, spread) * _spread((k < drawn_count) / drawn_count)
    average = average * (1 - (_spread(draw(0, 0.10)) * draw_field(draw(2.0, 6.0))).clamp_min(0))

    lens_blur = draw(*MIN_MAX_LENS_BLUR) * page_pixel
    scan_blur = (lens_blur ** 2 + torch.where(is_rare, 0.0, misplacement) ** 2).sqrt()
    scanned = average
    for _ in range(3):  # the page's pixels: once when it was scanned, and at each of two resamplings
        scanned = _blur_by_pixels(scanned, page_pixel)
    scanned = blur_images(scanned, scan_blur)
    halo = F.interpolate(blur_images(F.avg_pool2d(average, 4), scan_blur * draw(4.0, 7.0) / 4), scale_factor=4,
                         mode="bilinear")
    scanned = scanned + _spread(draw(0, MAX_HALO_SHARE) * (draw(0, 1) < HALO_PROBABILITY)) * halo
    paper = _spread(MAX_PAPER_DARKNESS * draw(0, 1) ** 2)
    paper = (paper * (1 + 0.5 * draw_field(draw(2.0, 10.0)))).clamp_min(-0.01)
    scanned = scanned * _spread((1 + 0.03 * draw_normal()).clamp(0.9, 1.1))  # the ink's darkness is not known exactly
    scanned = scanned + paper * (1 - scanned).clamp_min(0)
    scanned = scanned + _spread(draw(0.01, 0.08) / print_count.sqrt()) * draw_field(0.45 * page_pixel)

    blur = (lens_blur ** 2 + misplacement ** 2 + 3 * page_pixel ** 2 / 12 + 0.3 * (1.2 * unevenness) ** 2).sqrt()
    blur = blur * torch.exp(0.05 * draw_normal())  # nor is the blur
    columns = torch.arange(width, device=device)[None]
    first, last = ink_ends[:, :1] - (gap * draw(0.2, 0.8))[:, None], ink_ends[:, 1:] + (gap * draw(0.2, 0.8))[:, None]
    in_cut = (columns - first + 0.5).clamp(0, 1) * (last - columns + 0.5).clamp(0, 1)
    is_shown = (columns >= first - VISIBLE_MARGIN_PX) & (columns <= last + VISIBLE_MARGIN_PX)
    return SimulatedLetters(truth, scanned.clamp(0, 1.1) * is_shown[:, None, None], blur, print_xheight,
                            in_cut[:, None, None].expand(n, 1, height, width))


def sharpen(averages: torch.Tensor, blur: torch.Tensor, rounds: int = 20) -> torch.Tensor:
    """The averages without their blur, as the font loop takes it out (stages/font_loop/shape_sharpening.py)."""
    darkness = averages.clamp_min(0) + 1e-4
    ink = darkness.clamp_max(1)
    for _ in range(rounds):
        ink = (ink * blur_images(darkness / (blur_images(ink, blur) + 1e-4), blur)).clamp_max(1)
    return ink


def blur_images(images: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """Each image [n, 1, rows, columns] blurred by a Gaussian of its own sigma, in pixels."""
    offsets = torch.arange(-20, 21, device=images.device, dtype=images.dtype)
    return _convolve_each(images, torch.exp(-offsets[None] ** 2 / (2 * sigmas.clamp_min(0.05)[:, None] ** 2)))


def _blur_by_pixels(images: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
    """Each image averaged over squares of its own width: how a page's pixel gathers light."""
    offsets = torch.arange(-8, 9, device=images.device, dtype=images.dtype)
    return _convolve_each(images, (widths[:, None] / 2 + 0.5 - offsets[None].abs()).clamp(0, 1))


def _convolve_each(images: torch.Tensor, kernels: torch.Tensor) -> torch.Tensor:
    """Each image convolved with its own kernel [n, taps], across and down."""
    n, reach = len(images), kernels.shape[1] // 2
    kernels = kernels / kernels.sum(1, keepdim=True)
    across = F.conv2d(F.pad(images.transpose(0, 1), (reach, reach, 0, 0), mode="replicate"), kernels[:, None, None, :],
                      groups=n)
    return F.conv2d(F.pad(across, (0, 0, reach, reach), mode="replicate"), kernels[:, None, :, None],
                    groups=n).transpose(0, 1)


def _warp(distances: torch.Tensor, stretch_x: torch.Tensor, stretch_y: torch.Tensor, move_x: torch.Tensor,
          move_y: torch.Tensor, waves: torch.Tensor) -> torch.Tensor:
    """Each image stretched about its middle, moved, and bent by a field of moves [n, 2, rows, columns]."""
    n, _, height, width = distances.shape
    columns = torch.arange(width, device=distances.device, dtype=distances.dtype)[None, None].expand(n, height, width)
    rows = torch.arange(height, device=distances.device, dtype=distances.dtype)[None, :, None].expand(n, height, width)
    x = width / 2 + (columns - width / 2) * (1 + stretch_x[:, None, None]) + move_x[:, None, None] + waves[:, 0]
    y = height / 2 + (rows - height / 2) * (1 + stretch_y[:, None, None]) + move_y[:, None, None] + waves[:, 1]
    grid = torch.stack((2 * x / (width - 1) - 1, 2 * y / (height - 1) - 1), -1)
    return F.grid_sample(distances, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _move_right(distances: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    """Each image moved by whole columns; what comes in at the side is far from any ink."""
    n, _, height, width = distances.shape
    sources = torch.arange(width, device=distances.device)[None] - columns[:, None]
    is_outside = (sources < 0) | (sources >= width)
    moved = distances.gather(3, sources.clamp(0, width - 1)[:, None, None].expand(n, 1, height, width))
    return moved.masked_fill(is_outside[:, None, None], FAR_FROM_INK_PX)


def _fatten(distances: torch.Tensor, columns: int) -> torch.Tensor:
    return F.max_pool2d(distances, (1, 2 * columns + 1), 1, (0, columns)) if columns else distances


def _to_ink(distances: torch.Tensor, spread: torch.Tensor) -> torch.Tensor:
    return (distances + _spread(spread) + 0.5).clamp(0, 1)


def _spread(values: torch.Tensor) -> torch.Tensor:
    """One value per image, to go with [n, 1, rows, columns]."""
    return values[:, None, None, None]
