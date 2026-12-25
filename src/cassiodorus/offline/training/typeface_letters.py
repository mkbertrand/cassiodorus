"""The letters of free typefaces that the network redrawing blurry letters learns from (letter_network.py): each as its
points' distances to its edge, drawn at the size and place that the font loop gives its averages.

    python -m cassiodorus.offline.training.typeface_letters OUT

The typefaces are listed in corpus/training_typefaces.csv with their licenses. Those of the split `test` are never
learned from: they show how the network does on type it has not seen. Files that are not installed are named and left
out.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from cassiodorus.shared.core.repository_paths import REPOSITORY_ROOT
from cassiodorus.stages.font_loop.average_shapes import CANVAS_XHEIGHT_PX, _compute_baseline_row
from cassiodorus.stages.font_loop.letter_redrawing import CANVAS_REDUCTION_FACTOR, NETWORK_COLUMNS, NETWORK_ROWS

TYPEFACES_FILE = REPOSITORY_ROOT / "corpus" / "training_typefaces.csv"
CHARACTERS = ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789æœÆŒßſ"
              "éèêëàâäáùûüúíìîïóòôöçñÉÈÀÂÄÖÜǽ.,;:!?()[]'\"-–*†‡§&«»“”’ﬁﬂﬀﬃﬄ")
DRAWING_ENLARGEMENT = 4  # letters are drawn so many times as large as the network's canvas
MIN_SIDE_MARGIN_PX, MIN_TOP_MARGIN_PX = 8, 4  # canvas left free around a letter; one that needs more is left out
MIN_DRAWN_INK_PX = 200  # of the enlarged canvas: a character with less is blank
DISTANCE_UNITS_PER_PX = 10  # distances are kept as whole tenths of a pixel, up to 12.7
WORKERS = 2


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    with TYPEFACES_FILE.open(encoding="utf-8", newline="") as f:
        faces = list(csv.DictReader(f))
    missing_files = [face["file"] for face in faces if not Path(face["file"]).is_file()]
    if missing_files:
        print(f"not installed, left out: {', '.join(missing_files)}")
    faces = [face for face in faces if Path(face["file"]).is_file()]
    distances, letters = [], []
    with ProcessPoolExecutor(WORKERS) as pool:
        for face, drawn in zip(faces, pool.map(draw_face, [face["file"] for face in faces])):
            for character, letter_distances in drawn.items():
                letters.append((len(letters), face["split"], face["family"], face["style"], character, face["file"]))
                distances.append(letter_distances)
    np.save(folder / "distances.npy", np.stack(distances))
    with (folder / "letters.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows([("row", "split", "family", "style", "character", "file"), *letters])
    print(f"{len(letters)} letters of {len(faces)} faces")


def draw_face(font_file: str) -> dict[str, np.ndarray]:
    """The face's letters by character: tenths of a pixel to the edge, above 0 inside, on the network's canvas."""
    face = TTFont(font_file, fontNumber=0, lazy=True)
    character_map, glyphs = face.getBestCmap(), face.getGlyphSet()
    bounds = BoundsPen(glyphs)
    glyphs[character_map[ord("x")]].draw(bounds)
    xheight_px = CANVAS_XHEIGHT_PX / CANVAS_REDUCTION_FACTOR * DRAWING_ENLARGEMENT
    font = ImageFont.truetype(font_file, xheight_px * face["head"].unitsPerEm / bounds.bounds[3],
                              layout_engine=ImageFont.Layout.BASIC)
    drawn = {character: _draw_letter(font, character) for character in CHARACTERS if ord(character) in character_map}
    return {character: distances for character, distances in drawn.items() if distances is not None}


def _draw_letter(font: ImageFont.FreeTypeFont, character: str) -> np.ndarray | None:
    """One letter; None when it is blank or does not fit."""
    size = NETWORK_COLUMNS * DRAWING_ENLARGEMENT, NETWORK_ROWS * DRAWING_ENLARGEMENT
    baseline = round(_compute_baseline_row() / CANVAS_REDUCTION_FACTOR) * DRAWING_ENLARGEMENT
    left, top, right, bottom = font.getbbox(character, anchor="ls")
    side_margin, top_margin = MIN_SIDE_MARGIN_PX * DRAWING_ENLARGEMENT, MIN_TOP_MARGIN_PX * DRAWING_ENLARGEMENT
    if (right <= left or right - left > size[0] - 2 * side_margin or -top > baseline - top_margin
            or bottom > size[1] - baseline - top_margin):
        return None
    image = Image.new("L", size, 0)
    ImageDraw.Draw(image).text((size[0] / 2 - (left + right) / 2, baseline), character, 255, font=font, anchor="ls")
    ink = (np.asarray(image) > 127).astype(np.uint8)
    if ink.sum() < MIN_DRAWN_INK_PX:
        return None
    distances = cv2.distanceTransform(ink, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    reduced = cv2.resize(distances, (NETWORK_COLUMNS, NETWORK_ROWS), interpolation=cv2.INTER_AREA)
    tenths = np.rint(reduced / DRAWING_ENLARGEMENT * DISTANCE_UNITS_PER_PX)
    return np.clip(tenths, -127, 127).astype(np.int8)


if __name__ == "__main__":
    main()
