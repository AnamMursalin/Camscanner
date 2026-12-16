from dataclasses import dataclass, field

import numpy as np

from . import config
from .adjust import apply_adjustments
from .detect import Detection, detect_page
from .enhance import enhance, remove_glare
from .geometry import order_corners, rotate_quarter, rotate_small, trim_border, warp_page
from .orient import detect_orientation, estimate_skew, upright_evidence
from .quality import (find_gutter, glare_fraction, glare_mask, is_blank, page_warnings, sharpness_score,
                      split_spread)


@dataclass
class ScanResult:
    page: np.ndarray                # final output image in the chosen mode
    geometry_only: np.ndarray       # flattened, upright page before enhancement (lets the app switch modes fast)
    mode: str                       # "color", "gray", "bw" or "original"
    detection: Detection            # automatic page detection, kept even if corners were set manually
    corners: np.ndarray             # corners actually used for the warp, TL TR BR BL
    paper: str | None               # standard size the page was snapped to, if any
    quarter_turns: int              # clockwise 90-degree turns applied to make the page upright
    orientation_method: str         # "own", "tesseract" or "own_low_confidence"
    skew_deg: float                 # small rotation applied by deskew
    parts: list = field(default_factory=list)    # output pages: [page], or [left, right] for a split book spread
    quality: dict = field(default_factory=dict)  # sharpness, glare share, blank flag, gutter position
    warnings: list = field(default_factory=list)
    stages: dict = field(default_factory=dict)   # stage name -> image, for --debug and the app


def correct_geometry(image, corners, use_osd=True):
    warped, _, paper = warp_page(image, corners)
    warped = trim_border(warped)
    if is_blank(warped):
        # with no text there is nothing to orient or straighten by, and guessing would only rotate noise
        return warped, warped, warped, paper, 0, "blank", 0.0
    quarter, method = detect_orientation(warped, use_osd)
    upright = rotate_quarter(warped, quarter)
    gutter = find_gutter(upright)
    if gutter is not None:
        # on a book spread each page has its own left margin, so judge up/down per page and add the evidence
        left, right = split_spread(upright, gutter)
        if upright_evidence(left) + upright_evidence(right) < 0:
            upright, quarter = rotate_quarter(upright, 2), (quarter + 2) % 4
    skew = estimate_skew(upright)
    straight = rotate_small(upright, skew) if abs(skew) >= config.MIN_SKEW_TO_FIX else upright
    return warped, upright, straight, paper, quarter, method, skew


def assess_quality(image, corners, straight):
    return {"sharpness": sharpness_score(image, corners), "glare": glare_fraction(straight),
            "blank": is_blank(straight), "gutter": find_gutter(straight)}


def fix_glare(straight, glare):
    # only pages where glare was actually found are touched
    mask = glare_mask(straight) if glare >= config.GLARE_WARN_FRACTION else None
    if mask is None:
        return straight, False
    return remove_glare(straight, mask), True


def scan_image(image, corners=None, mode="color", use_osd=True, split_spreads=True,
               glare_fix=config.GLARE_FIX, adjustments=None):
    detection = detect_page(image)
    warnings = []
    if corners is None:
        corners = detection.corners
        if not detection.found:
            warnings.append("page border not found, whole photo used; adjust corners manually")
    warped, upright, straight, paper, quarter, method, skew = correct_geometry(image, corners, use_osd)
    deskewed = straight
    if method == "own_low_confidence":
        warnings.append("orientation uncertain (little readable text)")
    checks = assess_quality(image, corners, straight)
    warnings += page_warnings(checks["sharpness"], checks["glare"], checks["blank"])
    glare_removed = False
    if glare_fix:
        straight, glare_removed = fix_glare(straight, checks["glare"])
        if glare_removed:
            warnings.append("glare reduced (text under fully white spots cannot be recovered)")
    enhanced = enhance(straight, mode)
    final = apply_adjustments(enhanced, adjustments)
    parts = [final]
    if split_spreads and checks["gutter"] is not None:
        parts = list(split_spread(final, checks["gutter"]))
        warnings.append("two-page spread split at the book's fold")
    stages = {**{f"detect_{k}": v for k, v in detection.debug.items()},
              "6_warped": warped, "7_upright": upright, "8_deskewed": deskewed, f"9_enhanced_{mode}": enhanced}
    if glare_removed:
        stages["8b_glare_removed"] = straight
    if final is not enhanced:
        stages["10_adjusted"] = final
    return ScanResult(final, straight, mode, detection, order_corners(corners), paper, quarter, method, skew,
                      parts, checks, warnings, stages)
