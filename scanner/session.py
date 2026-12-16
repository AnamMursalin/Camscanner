import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import config
from .adjust import apply_adjustments
from .detect import Detection, detect_page
from .enhance import enhance, enhance_gray
from .export import write_pdf
from .geometry import full_image_quad, order_corners, rotate_quarter
from .io_utils import load_image, save_image
from .pipeline import assess_quality, correct_geometry, fix_glare
from .quality import match_signatures, page_warnings, signatures, split_spread


@dataclass
class Page:
    path: Path                      # original file, never written to
    original: np.ndarray            # photo as loaded (BGR)
    detection: Detection            # automatic detection, kept so "reset corners" can restore it
    corners: np.ndarray             # corners currently used, TL TR BR BL in photo pixels
    manual: bool = False            # True once the user moved a corner
    user_turns: int = 0             # extra clockwise quarter turns asked for with the rotate buttons
    straight: np.ndarray | None = None   # geometry-corrected page, before enhancement
    result: np.ndarray | None = None     # enhanced page in `result_mode`
    result_mode: str = ""
    paper: str | None = None
    auto_turns: int = 0
    orientation_method: str = ""
    skew: float = 0.0
    seconds: float = 0.0
    warnings: list = field(default_factory=list)
    quality: dict = field(default_factory=dict)   # sharpness, glare, blank, gutter (see pipeline.assess_quality)
    half: int | None = None         # 0 = left page, 1 = right page of a split book spread
    duplicate_of: int | None = None  # list index of the earlier page this one repeats
    signature: list | None = None    # duplicate-check fingerprint, computed once per scan (None for blank pages)
    glare_fix: bool = config.GLARE_FIX   # "Remove glare" switch for this page
    glare_removed: bool = False     # True when glare was found and subtracted
    adjustments: dict = field(default_factory=dict)   # manual sliders; always replaced, never edited in place


def open_page(path):
    image = load_image(path)
    detection = detect_page(image)
    return Page(Path(path), image, detection, detection.corners.copy())


def open_pages(path, mode, use_osd=True):
    page = process(open_page(path), mode, use_osd)
    if page.quality.get("gutter") is None:
        return [page]
    left = page
    right = replace(page, corners=page.corners.copy(), warnings=[], quality={})
    left.half, right.half = 0, 1
    return [process(left, mode, use_osd), process(right, mode, use_osd)]


def process(page, mode, use_osd=True):
    start = time.perf_counter()
    _, _, straight, paper, turns, method, skew = correct_geometry(page.original, page.corners, use_osd)
    page.quality = assess_quality(page.original, page.corners, straight)
    gutter = page.quality["gutter"]
    if page.half is not None and gutter is not None:
        straight = split_spread(straight, gutter)[page.half]
        paper = None
    page.glare_removed = False
    if page.glare_fix:
        straight, page.glare_removed = fix_glare(straight, page.quality["glare"])
    page.straight = rotate_quarter(straight, page.user_turns)
    page.signature = None if page.quality["blank"] else signatures(enhance_gray(page.straight))
    page.paper, page.auto_turns, page.orientation_method, page.skew = paper, turns, method, skew
    page.warnings = []
    if not page.detection.found and not page.manual:
        page.warnings.append("page border not found, drag the corners")
    if method == "own_low_confidence":
        page.warnings.append("orientation uncertain, use the rotate buttons if needed")
    page.warnings += page_warnings(page.quality["sharpness"], page.quality["glare"], page.quality["blank"])
    if page.glare_removed:
        page.warnings.append("glare reduced")
    restyle(page, mode)
    page.seconds = time.perf_counter() - start
    return page


def restyle(page, mode):
    if page.straight is None:
        return process(page, mode)
    page.result = enhance(page.straight, mode)
    page.result_mode = mode
    return page


def rotate(page, quarter_turns):
    page.user_turns = (page.user_turns + quarter_turns) % 4
    page.straight = rotate_quarter(page.straight, quarter_turns % 4)
    page.result = rotate_quarter(page.result, quarter_turns % 4)


def set_corners(page, corners):
    page.corners = order_corners(corners)
    page.manual = True


def reset_corners(page):
    page.corners = page.detection.corners.copy()
    page.manual = False


def use_whole_photo(page):
    page.corners = full_image_quad(page.original.shape)
    page.manual = True


def mark_duplicates(pages):
    for page, match in zip(pages, match_signatures([p.signature for p in pages])):
        page.duplicate_of = match


def final_image(page):
    return apply_adjustments(page.result, page.adjustments)


def ensure_mode(pages, mode):
    for page in pages:
        if page.result is None or page.result_mode != mode:
            restyle(page, mode)


def export_pdf(pages, out_path, mode, searchable=False):
    ensure_mode(pages, mode)
    return write_pdf([(final_image(p), p.paper) for p in pages], out_path, searchable)


def save_pages(pages, folder, mode):
    ensure_mode(pages, mode)
    protected = [p.path for p in pages]
    extension = ".png" if mode == "bw" else ".jpg"
    return [save_image(final_image(p), Path(folder) / f"{i:02d}_{p.path.stem}_{mode}{extension}", protected=protected)
            for i, p in enumerate(pages, 1)]
