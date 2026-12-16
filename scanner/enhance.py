import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from . import config
from .io_utils import resize_long_side

MODES = ("color", "gray", "bw", "original", "auto", "magic", "lighten", "darken")


def odd(n):
    n = max(3, int(n))
    return n if n % 2 else n + 1


def background_of(small):
    size = odd(config.BG_KERNEL_FRACTION * max(small.shape))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    # closing = max filter then min filter: dark strokes thinner than the kernel vanish, paper brightness stays
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    return cv2.medianBlur(background, config.BG_MEDIAN)


def estimate_background(channel):
    small, _ = resize_long_side(channel, config.BG_WORK_SIDE)
    h, w = channel.shape[:2]
    return cv2.resize(background_of(small), (w, h), interpolation=cv2.INTER_LINEAR)


def divide_by_background(channel, background):
    flat = channel.astype(np.float32) / (background.astype(np.float32) + 1.0) * 255.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def remove_shadows(image):
    if image.ndim == 2:
        return divide_by_background(image, estimate_background(image))
    channels = [divide_by_background(c, estimate_background(c)) for c in cv2.split(image)]
    return cv2.merge(channels)


def denoise(image):
    return cv2.bilateralFilter(image, config.BILATERAL_D, config.BILATERAL_SIGMA_COLOR, config.BILATERAL_SIGMA_SPACE)


def stretch_contrast(image, white_point=config.WHITE_POINT):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    black = min(np.percentile(gray, config.BLACK_PERCENTILE), 120.0)
    white = float(white_point)
    lut = np.clip((np.arange(256) - black) / (white - black) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def unsharp_mask(image):
    blurred = cv2.GaussianBlur(image, (0, 0), config.SHARPEN_SIGMA)
    return cv2.addWeighted(image, 1 + config.SHARPEN_AMOUNT, blurred, -config.SHARPEN_AMOUNT, 0)


def remove_specks(binary):
    ink = (binary == 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_area = max(config.MIN_SPECK_AREA, config.SPECK_AREA_FRACTION * binary.size)
    small = np.zeros(count, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    cleaned = binary.copy()
    cleaned[small[labels]] = 255
    return cleaned


def binarize_sauvola(gray):
    window = odd(config.SAUVOLA_WINDOW_FRACTION * max(gray.shape))
    threshold = threshold_sauvola(gray, window_size=window, k=config.SAUVOLA_K)
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


def to_gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_color(page):
    return unsharp_mask(stretch_contrast(remove_shadows(denoise(page))))


def enhance_gray(page):
    return unsharp_mask(stretch_contrast(remove_shadows(denoise(to_gray(page)))))


def enhance_bw(page):
    flat = remove_shadows(denoise(to_gray(page)))
    return remove_specks(binarize_sauvola(flat))


def power_law(image, gamma):
    # s = 255 * (r / 255) ^ gamma: 0 and 255 map to themselves, only the tones in between move
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def scale_saturation(image, factor):
    if image.ndim == 2 or factor == 1:
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def white_balance(image):
    if image.ndim == 2:
        return image
    # white-patch assumption: the brightest pixels are paper, and paper should be neutral (R = G = B)
    paper = np.array([np.percentile(c, config.AUTO_WHITE_PERCENTILE) for c in cv2.split(image)], np.float32)
    gains = paper.max() / np.maximum(paper, 1.0)
    return np.clip(image.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def auto_levels(channel):
    low, high = np.percentile(channel, config.AUTO_LEVELS)
    high = max(high, low + 1.0)
    lut = np.clip((np.arange(256) - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(channel, lut)


def enhance_auto(page):
    # global and photo-like: fixes the colour cast and stretches the levels once for the whole page,
    # but keeps gentle shading (Clean Colour removes it locally by division)
    balanced = white_balance(denoise(page))
    if balanced.ndim == 2:
        return unsharp_mask(power_law(auto_levels(balanced), config.AUTO_GAMMA))
    lightness, a, b = cv2.split(cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB))
    lightness = power_law(auto_levels(lightness), config.AUTO_GAMMA)
    return unsharp_mask(cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR))


def enhance_magic(page):
    # Clean Colour with whiter paper and more vivid ink, stamps and highlighter
    page = page if page.ndim == 3 else cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    white = stretch_contrast(remove_shadows(denoise(page)), config.MAGIC_WHITE_POINT)
    return unsharp_mask(scale_saturation(white, config.MAGIC_SATURATION))


def enhance_lighten(page):
    return power_law(enhance_color(page), config.LIGHTEN_GAMMA)


def enhance_darken(page):
    return power_law(enhance_color(page), config.DARKEN_GAMMA)


def remove_glare(page, mask):
    # model: photo = paper * light + glare, where glare is an extra smooth bright bump.
    # the background (closing) contains light + glare; filling the glare area of that background from
    # the paper around it (inpainting) gives the light alone, and the difference is the glare to subtract.
    if mask is None or not mask.any():
        return page
    h, w = page.shape[:2]
    small, _ = resize_long_side(page, config.BG_WORK_SIDE)
    spots = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(config.GLARE_HALO * max(small.shape)),) * 2)
    spots = cv2.dilate(spots, halo)
    channels = cv2.split(small) if small.ndim == 3 else [small]
    full = cv2.split(page) if page.ndim == 3 else [page]
    out = []
    sh, sw = small.shape[:2]
    tiny_size = (max(1, sw // config.GLARE_INPAINT_SHRINK), max(1, sh // config.GLARE_INPAINT_SHRINK))
    tiny_spots = cv2.resize(spots, tiny_size, interpolation=cv2.INTER_NEAREST)
    for c_small, c_full in zip(channels, full):
        background = background_of(c_small)
        # illumination is smooth, so it is filled in at 1/4 size (16x fewer pixels) and scaled back up
        tiny = cv2.resize(background, tiny_size, interpolation=cv2.INTER_AREA)
        tiny = cv2.inpaint(tiny, tiny_spots, config.GLARE_INPAINT_RADIUS, cv2.INPAINT_TELEA)
        light = cv2.resize(tiny, (sw, sh), interpolation=cv2.INTER_LINEAR)
        glare = np.clip(background.astype(np.float32) - light.astype(np.float32), 0, 255)
        glare = cv2.resize(glare, (w, h), interpolation=cv2.INTER_LINEAR)
        out.append(np.clip(c_full.astype(np.float32) - glare, 0, 255).astype(np.uint8))
    return cv2.merge(out) if page.ndim == 3 else out[0]


FILTERS = {"color": enhance_color, "gray": enhance_gray, "bw": enhance_bw, "auto": enhance_auto,
           "magic": enhance_magic, "lighten": enhance_lighten, "darken": enhance_darken}


def enhance(page, mode="color"):
    if mode not in MODES:
        raise ValueError(f"unknown mode '{mode}', choose from {', '.join(MODES)}")
    if mode == "original":
        return page.copy()
    return FILTERS[mode](page)
