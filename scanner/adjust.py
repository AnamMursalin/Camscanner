import cv2
import numpy as np

from . import config
from .enhance import scale_saturation, to_gray

NEUTRAL = {name: neutral for name, (_, _, neutral) in config.ADJUST_RANGES.items()}


def check(adjustments):
    clean = {}
    for name, value in (adjustments or {}).items():
        if name not in config.ADJUST_RANGES:
            raise ValueError(f"unknown adjustment '{name}', choose from {', '.join(config.ADJUST_RANGES)}")
        low, high, _ = config.ADJUST_RANGES[name]
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}, got {value}")
        clean[name] = value
    return clean


def is_neutral(adjustments):
    return all(value == NEUTRAL[name] for name, value in (adjustments or {}).items())


def tone_lut(brightness=0, contrast=0, exposure=0.0, gamma=1.0):
    # all four are point operations s = T(r), so they are folded into one 256-entry lookup table
    r = np.arange(256, dtype=np.float64)
    # exposure: light is multiplied by 2^stops in linear light (undo the ~2.2 display gamma first)
    linear = (r / 255.0) ** 2.2 * 2.0 ** exposure
    r = 255.0 * np.clip(linear, 0, 1) ** (1 / 2.2)
    r = r + brightness                                  # brightness: shift the histogram
    r = (r - 128.0) * (100.0 + contrast) / 100.0 + 128.0    # contrast: change the slope around mid-gray
    r = 255.0 * (np.clip(r, 0, 255) / 255.0) ** gamma   # gamma: power law, ends fixed
    return np.clip(np.round(r), 0, 255).astype(np.uint8)


def paper_level(image):
    gray = to_gray(image)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    hist = np.convolve(hist, np.ones(9) / 9, mode="same")
    # paper covers most of a page, so it is the highest histogram peak in the bright half
    return 128 + int(np.argmax(hist[128:]))


def whiten_background(image, strength):
    if strength <= 0:
        return image
    white = paper_level(image) * (1 - config.WHITEN_MAX_DROP * strength / 100)
    lut = np.clip(np.arange(256) / max(white, 1.0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def sharpen(image, amount):
    if amount == 0:
        return image
    if amount > 0:
        blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
        k = 2.0 * amount / 100
        return cv2.addWeighted(image, 1 + k, blurred, -k, 0)
    blurred = cv2.GaussianBlur(image, (0, 0), 2.0)
    k = -amount / 100
    return cv2.addWeighted(image, 1 - k, blurred, k, 0)


def apply_adjustments(image, adjustments=None):
    a = {**NEUTRAL, **check(adjustments)}
    if is_neutral(a):
        return image
    out = whiten_background(image, a["whiten"])
    out = cv2.LUT(out, tone_lut(a["brightness"], a["contrast"], a["exposure"], a["gamma"]))
    out = scale_saturation(out, 1 + a["saturation"] / 100)
    return sharpen(out, a["sharpness"])
