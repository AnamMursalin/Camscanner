import re

import cv2
import numpy as np
import pytesseract

from . import config
from .io_utils import resize_long_side


def ink_mask(image):
    small, _ = resize_long_side(image, config.TEXT_WORK_SIDE)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    h, w = gray.shape
    # a thin margin is cut because leftover background at the page border looks like ink
    my, mx = int(0.04 * h), int(0.04 * w)
    gray = gray[my:h - my, mx:w - mx]
    return cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                 config.TEXT_BLOCK, config.TEXT_C)


def has_text(mask):
    return mask.mean() >= config.MIN_INK_FRACTION


def rotate_mask(mask, angle_deg):
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


def profile_sharpness(mask):
    return float(np.var(mask.sum(axis=1)))


def search_angle(mask, center, half_range, step):
    angles = np.arange(center - half_range, center + half_range + step / 2, step)
    scores = [profile_sharpness(rotate_mask(mask, a)) for a in angles]
    return float(angles[int(np.argmax(scores))])


def estimate_skew(image):
    mask = ink_mask(image)
    if not has_text(mask):
        return 0.0
    coarse = search_angle(mask, 0.0, config.SKEW_RANGE, config.SKEW_COARSE_STEP)
    return search_angle(mask, coarse, config.SKEW_COARSE_STEP, config.SKEW_FINE_STEP)


def estimate_skew_min_area_rect(image):
    mask = ink_mask(image)
    if not has_text(mask):
        return 0.0
    ys, xs = np.nonzero(mask)
    angle = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))[2]
    if angle > 45:
        angle -= 90
    return float(angle)


def is_sideways(mask):
    return profile_sharpness(mask.T) > config.SIDEWAYS_RATIO * profile_sharpness(mask)


def text_line_bands(mask):
    profile = mask.sum(axis=1).astype(float)
    is_text_row = profile > max(1.0, 0.03 * profile.max())
    bands, start = [], None
    for row, on in enumerate(np.append(is_text_row, False)):
        if on and start is None:
            start = row
        elif not on and start is not None:
            if row - start >= 4:
                bands.append((start, row))
            start = None
    return bands


def ascender_score(mask, bands):
    profile = mask.sum(axis=1).astype(float)
    above = below = 0.0
    for top, bottom in bands:
        band = profile[top:bottom]
        core = np.nonzero(band >= 0.5 * band.max())[0]
        # ascenders (b d h k l t, capitals) outnumber descenders (g p q y) in English
        above += band[:core[0]].sum()
        below += band[core[-1] + 1:].sum()
    total = above + below
    return (above - below) / total if total else 0.0


def alignment_score(mask, bands):
    starts, ends = [], []
    for top, bottom in bands:
        columns = np.nonzero(mask[top:bottom].any(axis=0))[0]
        if len(columns):
            starts.append(columns[0])
            ends.append(columns[-1])
    if len(starts) < 3:
        return 0.0
    # most documents are left-aligned with a ragged right edge, so line starts vary less
    spread_start, spread_end = np.std(starts), np.std(ends)
    return (spread_end - spread_start) / (spread_end + spread_start + 1e-9)


def updown_score(mask):
    bands = text_line_bands(mask)
    return ascender_score(mask, bands) + alignment_score(mask, bands)


def upright_evidence(image):
    mask = ink_mask(image)
    return updown_score(mask) if has_text(mask) else 0.0


def orientation_own(image):
    mask = ink_mask(image)
    if not has_text(mask):
        return 0, 0.0
    quarter = 0
    if is_sideways(mask):
        quarter = 1
        mask = np.ascontiguousarray(np.rot90(mask, -1))
    score = updown_score(mask)
    if score < 0:
        quarter += 2
    return quarter % 4, abs(score)


def orientation_osd(image):
    small, _ = resize_long_side(image, config.TEXT_WORK_SIDE * 2)
    try:
        osd = pytesseract.image_to_osd(small, config="--psm 0 --dpi 300 -c min_characters_to_try=10")
    except (pytesseract.TesseractError, RuntimeError):
        return None
    rotate = int(re.search(r"Rotate: (\d+)", osd).group(1))
    confidence = float(re.search(r"Orientation confidence: ([\d.]+)", osd).group(1))
    return (rotate // 90) % 4, confidence


def detect_orientation(image, use_osd=True):
    quarter, own_conf = orientation_own(image)
    if own_conf >= config.UPDOWN_MIN_SCORE or not use_osd:
        return quarter, "own"
    osd = orientation_osd(image)
    if osd and osd[1] >= config.OSD_MIN_CONFIDENCE:
        return osd[0], "tesseract"
    return quarter, "own_low_confidence"
