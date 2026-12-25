"""Train the network that redraws blurry letters, on a graphics card, from the letters of free typefaces.

    python -m cassiodorus.offline.training.typeface_letters LETTERS          # once, in the main environment
    PYTHONPATH=src .venv-kraken/bin/python -m cassiodorus.offline.training.train_letter_network LETTERS MODEL.pt

The second command runs in the environment with PyTorch. It takes its turn at the graphics card, so a book that is being
read has to wait: with `--minutes` it stops after that time, and goes on where it stopped when it is run again. In the
end MODEL.onnx stands beside MODEL.pt, for `--set font_loop.redrawing=...`; its scores on typefaces it has not learned
from are printed after each run.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cassiodorus.shared.core.gpu import build_gpu_environment, choose_default_device, take_gpu_turn
from .letter_network import LetterRedrawer, export_network, stack_inputs
from .letter_prints import DRAWN_PRINTS, SimulatedLetters, place_letters, print_letters, sharpen

STEPS, BATCH_LETTERS = 7000, 48
MAX_LEARNING_RATE, MIN_LEARNING_RATE_SHARE, WARMUP_STEPS, WEIGHT_DECAY = 1e-3, 0.02, 300, 1e-3
MAX_KEPT_WEIGHTS_SHARE = 0.998  # of the running mean of the weights, which is the model that is used
EDGE_PIXEL_WEIGHT = 5.0  # of a pixel on the letter's edge in the loss, against 1 elsewhere
MAX_SIZE_LOG, MAX_MOVE_ROWS = 0.17, 22.0  # letters are 0.84 to 1.19 times as large, and so far up or down
FATTENING_SHARES = (0.6, 0.1, 0.1, 0.1, 0.1)  # of the batches: letters 0, 1, ... columns wider each way, as fat faces
NEIGHBOUR_LETTERS = 52  # a face's first letters, a-z and A-Z, are those that stand beside others
MIN_THIN_STROKE_PIXELS = 8  # a letter with fewer in strokes thinner than 3 pixels has no thin stroke
EVALUATION_SEED = 7


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("letters", type=Path, help="folder that typeface_letters.py wrote")
    parser.add_argument("model", type=Path, help="file for the model and what is needed to go on training it")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--minutes", type=float, default=math.inf, help="stop after so many, to go on another time")
    parser.add_argument("--batch", type=int, default=BATCH_LETTERS, help="letters at once; 48 take 7.4 GB")
    parser.add_argument("--device", default=choose_default_device())
    args = parser.parse_args()
    device, environment = build_gpu_environment(args.device)
    os.environ.update(environment)
    with contextlib.nullcontext() if device == "cpu" else take_gpu_turn():
        letters = TypefaceLetters.load(args.letters, device)
        network, step = train_network(letters, args.model, args.steps, args.batch,
                                      time.monotonic() + 60 * args.minutes)
        scores, example = evaluate_network(network, letters, args.batch)
    print(f"step {step} of {args.steps}, {len(letters.unseen_rows)} letters of typefaces it has not learned from: "
          + ", ".join(f"{name} {ours:.3f} (sharpened only {sharpened:.3f})"
                      for name, (ours, sharpened) in scores.items()))
    export_network(network.cpu(), example.cpu(), args.model.with_suffix(".onnx"))


@dataclass
class TypefaceLetters:
    """The letters of typeface_letters.py on the training device, with what stands beside them."""

    distances: torch.Tensor  # tenths of a pixel to the edge, [letters, rows, columns]
    ink_ends: torch.Tensor  # first and last ink column
    first_neighbour_rows: torch.Tensor  # each letter's neighbours are drawn between these two
    end_neighbour_rows: torch.Tensor
    learned_rows: torch.Tensor
    unseen_rows: torch.Tensor

    @classmethod
    def load(cls, folder: Path, device: str) -> TypefaceLetters:
        with (folder / "letters.csv").open(encoding="utf-8", newline="") as f:
            letters = list(csv.DictReader(f))
        distances = torch.from_numpy(np.load(folder / "distances.npy")).to(device)
        has_ink = torch.cat([(part > 0).any(1) for part in distances.split(4096)]).float()
        ink_ends = torch.stack((has_ink.argmax(1), has_ink.shape[1] - has_ink.flip(1).argmax(1)), 1)
        rows_by_file: dict[str, list[int]] = {}
        for row, letter in enumerate(letters):
            rows_by_file.setdefault(letter["file"], []).append(row)
        firsts, ends = torch.zeros(len(letters), dtype=torch.long), torch.zeros(len(letters), dtype=torch.long)
        for rows in rows_by_file.values():
            firsts[rows], ends[rows] = rows[0], rows[0] + min(len(rows), NEIGHBOUR_LETTERS)
        learned, unseen = ([row for row, letter in enumerate(letters) if letter["split"] == split]
                           for split in ("train", "test"))
        return cls(distances, ink_ends, firsts.to(device), ends.to(device), torch.tensor(learned, device=device),
                   torch.tensor(unseen, device=device))

    def simulate(self, rows: torch.Tensor, fattening: int, generator: torch.Generator | None = None
                 ) -> SimulatedLetters:
        """These letters printed and scanned, each at a size and height of its own."""
        n, device = len(rows), rows.device
        choice = torch.rand(n, DRAWN_PRINTS, 2, device=device, generator=generator)
        firsts, ends = self.first_neighbour_rows[rows], self.end_neighbour_rows[rows]
        neighbour_rows = firsts[:, None, None] + (choice * (ends - firsts)[:, None, None]).long()
        spread = 2 * torch.rand(2, n, device=device, generator=generator) - 1
        size, rows_down = torch.exp(MAX_SIZE_LOG * spread[0]), MAX_MOVE_ROWS * spread[1]
        letters, letter_ends = place_letters(self.distances[rows].float() / 10, self.ink_ends[rows], size, rows_down)
        per_letter = 2 * DRAWN_PRINTS
        neighbours, neighbour_ends = place_letters(
            self.distances[neighbour_rows].float().flatten(0, 2) / 10, self.ink_ends[neighbour_rows].flatten(0, 2),
            size.repeat_interleave(per_letter), rows_down.repeat_interleave(per_letter))
        return print_letters(letters[:, None], letter_ends,
                             neighbours.view(n, DRAWN_PRINTS, 2, *neighbours.shape[1:]),
                             neighbour_ends.view(n, DRAWN_PRINTS, 2, 2), fattening, generator)


def train_network(letters: TypefaceLetters, model_file: Path, steps: int, batch_letters: int,
                  deadline: float) -> tuple[LetterRedrawer, int]:
    """Train until `steps` or the deadline, on from what the file holds; returns the model and the steps it has had."""
    device = letters.distances.device
    network, averaged = LetterRedrawer().to(device), LetterRedrawer().to(device)
    optimizer, step = torch.optim.AdamW(network.parameters(), MAX_LEARNING_RATE, weight_decay=WEIGHT_DECAY), 0
    averaged.load_state_dict(network.state_dict())
    if model_file.exists():
        saved = torch.load(model_file, map_location=device, weights_only=True)
        network.load_state_dict(saved["network"])
        averaged.load_state_dict(saved["averaged"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
    while step < steps and time.monotonic() < deadline:
        for group in optimizer.param_groups:
            group["lr"] = _compute_learning_rate(step, steps)
        rows = letters.learned_rows[torch.randint(len(letters.learned_rows), (batch_letters,), device=device)]
        fattening = int(torch.multinomial(torch.tensor(FATTENING_SHARES), 1))
        with torch.no_grad():
            batch = letters.simulate(rows, fattening)
            inputs = _build_inputs(batch)
        loss = _measure_loss(network(inputs), batch.truth)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        step += 1
        with torch.no_grad():
            kept_share = min(MAX_KEPT_WEIGHTS_SHARE, (step + 1) / (step + 10))
            for mean, new in zip(averaged.parameters(), network.parameters()):
                mean.lerp_(new, 1 - kept_share)
    partial_file = model_file.with_name(model_file.name + ".part")
    torch.save({"network": network.state_dict(), "averaged": averaged.state_dict(),
                "optimizer": optimizer.state_dict(), "step": step}, partial_file)
    partial_file.replace(model_file)
    return averaged.eval(), step


@torch.no_grad()
def evaluate_network(network: LetterRedrawer, letters: TypefaceLetters, batch_letters: int
                     ) -> tuple[dict[str, tuple[float, float]], torch.Tensor]:
    """The mean overlap with the true letters and the share of thin strokes kept, of the redrawn and of the sharpened
    letters, on the unseen typefaces; and a few of the network's inputs."""
    device = letters.unseen_rows.device
    generator = torch.Generator(device=device).manual_seed(EVALUATION_SEED)
    order = torch.randperm(len(letters.unseen_rows), generator=torch.Generator().manual_seed(EVALUATION_SEED))
    scores: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {"overlap": [], "thin strokes": []}
    inputs = None
    for rows in letters.unseen_rows[order.to(device)].split(batch_letters):
        batch = letters.simulate(rows, 0, generator)
        inputs = _build_inputs(batch)
        drawn = network(inputs).sigmoid()
        for name, score in (("overlap", _measure_overlap), ("thin strokes", _measure_thin_strokes)):
            scores[name].append(tuple(score(image, batch) for image in (drawn, inputs[:, 1:2])))
    means = {name: tuple(float(torch.cat(part).nanmean()) for part in zip(*pairs)) for name, pairs in scores.items()}
    return means, inputs


def _build_inputs(batch: SimulatedLetters) -> torch.Tensor:
    return stack_inputs(batch.average, sharpen(batch.average, batch.blur), batch.blur, batch.print_xheight,
                        batch.in_cut)


def _measure_loss(logits: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    is_edge = (truth > 0.02) & (truth < 0.98)
    by_pixel = F.binary_cross_entropy_with_logits(logits, truth, reduction="none") * torch.where(
        is_edge, EDGE_PIXEL_WEIGHT, 1.0)
    drawn = logits.sigmoid()
    shared, both = (drawn * truth).flatten(1).sum(1), (drawn + truth).flatten(1).sum(1)
    return 4 * by_pixel.mean() + (1 - (2 * shared + 1) / (both + 1)).mean()


def _compute_learning_rate(step: int, steps: int) -> float:
    """Up over the first steps, then down along half a cosine."""
    cosine = 0.5 * (1 + math.cos(math.pi * step / steps))
    return MAX_LEARNING_RATE * min(1.0, (step + 1) / WARMUP_STEPS) * (
        MIN_LEARNING_RATE_SHARE + (1 - MIN_LEARNING_RATE_SHARE) * cosine)


def _measure_overlap(drawn: torch.Tensor, batch: SimulatedLetters) -> torch.Tensor:
    """Intersection over union of each letter's ink with the true letter's, within its cut."""
    ours, true = _find_ink(drawn, batch), _find_ink(batch.truth, batch)
    return (ours & true).flatten(1).sum(1) / (ours | true).flatten(1).sum(1).clamp_min(1)


def _measure_thin_strokes(drawn: torch.Tensor, batch: SimulatedLetters) -> torch.Tensor:
    """The share of each true letter's ink in strokes under 3 pixels that is there; NaN for a letter without such."""
    true = _find_ink(batch.truth, batch)
    thick = F.max_pool2d(-F.max_pool2d(-(batch.truth * (batch.in_cut > 0.5)), 5, 1, 2), 5, 1, 2) >= 0.5
    thin = true & ~thick
    count = thin.flatten(1).sum(1)
    found = (thin & _find_ink(drawn, batch)).flatten(1).sum(1) / count.clamp_min(1)
    return torch.where(count >= MIN_THIN_STROKE_PIXELS, found, torch.nan)


def _find_ink(image: torch.Tensor, batch: SimulatedLetters) -> torch.Tensor:
    return (image >= 0.5) & (batch.in_cut > 0.5)


if __name__ == "__main__":
    main()
