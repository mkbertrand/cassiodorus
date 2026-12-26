"""Stage 1, preprocess: cleaned page images for the readers (level, flat, evenly lit and clear of the scan's dark
edges)."""

from __future__ import annotations

import logging
from dataclasses import replace

import cv2
import numpy as np

from cassiodorus.shared.core.page_workers import map_pages
from cassiodorus.shared.core.run_settings import Settings
from cassiodorus.shared.core.stage_runner import RunEnvironment, stage, add_flags
from cassiodorus.shared.model import Book, Flag, Page
from .clean_pages import MIN_FLATTEN_SPREAD_GRAY_LEVELS, MIN_ROTATION_DEG, TARGET_LETTER_HEIGHT_PX, PageCleaner
from .page_orientation import find_letters, find_quarter_turns, is_sideways, measure_foot_lead
from .scan_resolution import correct_resolutions

log = logging.getLogger(__name__)
PAGES_FOR_FOOT_LEAD = 12  # upright pages of a book that tell how its letters stand, for those printed sideways


@stage(1, "preprocess", "1", reads=("preprocess",))
def clean_pages(book: Book, environment: RunEnvironment) -> Book:
    settings = environment.tools.settings
    if settings.get("preprocess.enabled", "1") != "1":
        pages = [replace(page, images=replace(page.images, gray=page.images.gray or page.images.master,
                                              bilevel=page.images.bilevel or page.images.master))
                 for page in book.pages]
        return add_flags(replace(book, pages=pages), Flag(-1, "preprocessing skipped (preprocess.enabled=0)"))
    pages, note = correct_resolutions(book.pages, environment.workspace, environment.workers,
                                      float(settings.get("preprocess.dpi", 0)))
    if note:
        log.warning("preprocess: %s", note)
        book = add_flags(book, Flag(-1, note))
    cleaner = _build_page_cleaner(settings)
    processed = map_pages(environment.workers, "preprocess", pages,
                          lambda page: cleaner.process(page, environment.workspace))
    pages = [replace(page, index=i) for i, page in enumerate(out for outs in processed for out in outs)]
    if turns_by_page := _find_sideways_pages(pages, environment):
        log.info("preprocess: printed sideways and turned: pages %s", ", ".join(str(i + 1) for i in turns_by_page))
        turned = map_pages(environment.workers, "preprocess, turned pages",
                           [replace(page, quarter_turns=turns_by_page[page.index]) for page in pages
                            if page.index in turns_by_page],
                           lambda page: cleaner.process(page, environment.workspace)[0])
        for page in turned:
            pages[page.index] = page
    return replace(book, pages=pages)


def _find_sideways_pages(pages: list[Page], environment: RunEnvironment) -> dict[int, int]:
    """The quarter turns to the left that set each page printed sideways upright, by the page's index. One whose
    letters do not tell the way stays as it is."""
    def load_letters(page: Page) -> np.ndarray:
        bilevel = cv2.imread(str(environment.workspace.to_absolute(page.images.bilevel)), cv2.IMREAD_GRAYSCALE)
        return find_letters(bilevel < 128)

    flags = map_pages(environment.workers, "print direction", pages, lambda page: is_sideways(load_letters(page)))
    if not any(flags):
        return {}
    upright_pages = [page for page, flag in zip(pages, flags) if not flag]
    sample = upright_pages[::max(len(upright_pages) // PAGES_FOR_FOOT_LEAD, 1)][:PAGES_FOR_FOOT_LEAD]
    usual_foot_lead = measure_foot_lead(map(load_letters, sample))
    turns_by_page = {page.index: find_quarter_turns(load_letters(page), usual_foot_lead)
                     for page, flag in zip(pages, flags) if flag}
    return {page_idx: turns for page_idx, turns in turns_by_page.items() if turns}


def _build_page_cleaner(settings: Settings) -> PageCleaner:
    return PageCleaner(float(settings.get("preprocess.target_letter", TARGET_LETTER_HEIGHT_PX)),
                       float(settings.get("preprocess.min_rotation", MIN_ROTATION_DEG)),
                       float(settings.get("preprocess.flatten_spread", MIN_FLATTEN_SPREAD_GRAY_LEVELS)))
