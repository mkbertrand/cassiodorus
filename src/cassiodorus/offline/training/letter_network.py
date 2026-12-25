"""The network that redraws blurry letters (stages/font_loop/letter_redrawing.py), and its file for the pipeline.

A small U-Net that corrects the sharpened letter: untrained, it gives that letter back. Runs in the environment with
PyTorch (.venv-kraken); the pipeline runs the exported file with OpenCV. Imports nothing from Cassiodorus.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

BLUR_UNIT_PX, XHEIGHT_UNIT_PX = 8.0, 30.0  # as in letter_redrawing.py
CHANNELS = 32  # of the finest of its four levels
MIN_SHARPENED_INK = 0.03  # a sharpened letter's ink is held this far from 0 and 1, so that it can be corrected
SHARPENED_WEIGHT, OUTSIDE_CUT_PENALTY = 1.5, 4.0  # of the letter it starts from; what ink beyond the cut has to outdo


class LetterRedrawer(nn.Module):
    """Images [n, 5, rows, columns] (average, sharpened letter, blur, x-height of the prints, the letter's cut) -> the
    ink the letter was printed with, as logits [n, 1, rows, columns]."""

    def __init__(self):
        super().__init__()
        widths = [CHANNELS, 2 * CHANNELS, 4 * CHANNELS, 6 * CHANNELS]
        self.first = nn.Conv2d(5, CHANNELS, 3, padding=1)
        self.down = nn.ModuleList(_Block(widths[max(level - 1, 0)], widths[level]) for level in range(4))
        self.middle = _Block(widths[3], widths[3])
        self.up = nn.ModuleList(_Block(widths[level + 1] + widths[level], widths[level]) for level in (2, 1, 0))
        self.last = nn.Conv2d(CHANNELS, 1, 3, padding=1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features, finer_levels = self.first(inputs), []
        for level, block in enumerate(self.down):
            features = block(features)
            finer_levels.append(features)
            if level < 3:
                features = F.avg_pool2d(features, 2)
        features = self.middle(features)
        for block, level in zip(self.up, (2, 1, 0)):
            enlarged = F.interpolate(features, scale_factor=2.0, mode="bilinear", align_corners=False)
            features = block(torch.cat((enlarged, finer_levels[level]), 1))
        sharpened = inputs[:, 1:2].clamp(MIN_SHARPENED_INK, 1 - MIN_SHARPENED_INK)
        return (self.last(features) + SHARPENED_WEIGHT * torch.log(sharpened / (1 - sharpened))
                - OUTSIDE_CUT_PENALTY * (1 - inputs[:, 4:5]))


def stack_inputs(average: torch.Tensor, sharpened: torch.Tensor, blur: torch.Tensor, print_xheight: torch.Tensor,
                 in_cut: torch.Tensor) -> torch.Tensor:
    """The network's input for a batch of letters; blur and x-height are one value per letter."""
    blur_image = (blur / BLUR_UNIT_PX)[:, None, None, None].expand_as(average)
    xheight_image = (print_xheight / XHEIGHT_UNIT_PX)[:, None, None, None].expand_as(average)
    return torch.cat((average, sharpened, blur_image, xheight_image, in_cut), 1)


def export_network(network: LetterRedrawer, example: torch.Tensor, model_file: Path) -> None:
    """The network as an ONNX file, for one letter at a time."""
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

    # this step only adds functions for custom operators, of which there are none, and needs one more package
    onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes
    torch.onnx.export(network.eval(), example[:1], model_file, opset_version=17, dynamo=False,
                      input_names=["letter"], output_names=["ink"])


class _Block(nn.Module):
    def __init__(self, channels_in: int, channels_out: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(channels_in, channels_out, 3, padding=1), nn.GroupNorm(8, channels_out),
                                  nn.SiLU(), nn.Conv2d(channels_out, channels_out, 3, padding=1),
                                  nn.GroupNorm(8, channels_out), nn.SiLU())
        self.shortcut = nn.Conv2d(channels_in, channels_out, 1) if channels_in != channels_out else nn.Identity()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.body(features) + self.shortcut(features)
