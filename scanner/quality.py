import cv2
import numpy as np

from . import config
from .enhance import estimate_background, to_gray
from .geometry import rotate_quarter
from .io_utils import resize_long_side
from .orient import ink_mask


def sharpness_score(photo, corners):
    small, scale = resize_long_side(photo, config.BLUR_WORK_SIDE)
    gray = to_gray(small).astype(np.float32)
    page = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(page, [(np.asarray(corners) * scale).astype(np.int32)], 1)
    # the page outline itself is a strong edge whatever the focus, so stay a little inside it
    page = cv2.erode(page, np.ones((15, 15), np.uint8)).astype(bool)
    if page.sum() < 1000:
        page[:] = True
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gradient = cv2.magnitude(gx, gy)
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    strong = page & (gradient >= np.percentile(gradient[page], config.BLUR_EDGE_PERCENTILE))
    return float(laplacian[strong].mean() / (gradient[strong].mean() + 1e-6))


def is_blurry(score):
    return score < config.BLUR_THRESHOLD


def character_count(page):
    mask = ink_mask(page)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h = mask.shape[0]
    areas, heights = stats[1:, cv2.CC_STAT_AREA], stats[1:, cv2.CC_STAT_HEIGHT]
    # letters are small blobs; a pen, a fold or the page border is one long blob and is ignored
    letters = (areas >= config.CHAR_MIN_AREA) & (heights <= config.CHAR_MAX_HEIGHT * h)
    return int(letters.sum())


def is_blank(page):
    return character_count(page) < config.BLANK_MAX_CHARACTERS


def perceptual_hash(page):
    small = cv2.resize(to_gray(page), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:config.HASH_SIZE, :config.HASH_SIZE].flatten()
    # the DC term is just overall brightness, so it is left out of the median
    return low > np.median(low[1:])


def hash_distance(a, b):
    return int(np.count_nonzero(a != b))


def coarse_signature(page):
    small = cv2.resize(to_gray(page), (64, 80), interpolation=cv2.INTER_AREA).astype(np.float32)
    # a slight blur makes the comparison tolerant to the few-pixel crop differences between two photos
    small = cv2.GaussianBlur(small, (0, 0), 1.5)
    return small - small.mean()


def correlation(sig_a, sig_b):
    return float((sig_a * sig_b).sum() / (np.sqrt((sig_a ** 2).sum() * (sig_b ** 2).sum()) + 1e-6))


def signatures(page):
    # one (hash, coarse picture) per quarter turn, computed once per page instead of once per comparison
    small = cv2.resize(to_gray(page), (256, 320), interpolation=cv2.INTER_AREA)
    return [(perceptual_hash(rotate_quarter(small, k)), coarse_signature(rotate_quarter(small, k))) for k in range(4)]


def same_page(sig_a, sig_b):
    hash_a, coarse_a = sig_a[0]
    # compare under all four quarter turns so a wrongly-oriented copy is still recognised
    return any(hash_distance(hash_a, hash_b) <= config.HASH_MAX_DISTANCE
               and correlation(coarse_a, coarse_b) >= config.DUPLICATE_MIN_CORRELATION for hash_b, coarse_b in sig_b)


def match_signatures(sigs):
    duplicate_of = [None] * len(sigs)
    for j in range(len(sigs)):
        for i in range(j):
            if sigs[i] is not None and sigs[j] is not None and duplicate_of[i] is None and same_page(sigs[i], sigs[j]):
                duplicate_of[j] = i
                break
    return duplicate_of


def find_duplicates(pages, blank=None):
    blank = blank or [False] * len(pages)
    return match_signatures([None if is_blank_page else signatures(p) for p, is_blank_page in zip(pages, blank)])


def find_gutter(page):
    h, w = page.shape[:2]
    if not config.SPREAD_MIN_ASPECT <= w / h <= config.SPREAD_MAX_ASPECT:
        return None
    small, scale = resize_long_side(page, 1000)
    gray = to_gray(small)
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                config.TEXT_BLOCK, config.TEXT_C)
    # a crisp fold is itself a long dark line; it is not text, so tall thin blobs are removed before
    # looking for the emptiest column (otherwise the search lands in the margin beside the fold)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    h, w = ink.shape
    tall = np.zeros(count, bool)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    # mean thickness = area / height, so a few specks touching the line don't make it look wide
    tall[1:] = (heights >= config.FOLD_MIN_HEIGHT * h) & \
               (stats[1:, cv2.CC_STAT_AREA] / np.maximum(heights, 1) <= config.FOLD_MAX_THICKNESS * w)
    fold_columns = [float(np.nonzero(labels == i)[1].mean()) for i in np.nonzero(tall)[0]]
    ink = np.where(tall[labels], 0, ink).astype(np.uint8)
    column_ink = cv2.blur(ink.sum(axis=0).astype(np.float32)[None, :], (9, 1))[0]
    paper = estimate_background(gray).mean(axis=0)
    lo, hi = (int(f * gray.shape[1]) for f in config.GUTTER_SEARCH)
    folds = [c for c in fold_columns if lo <= c < hi]
    if folds:
        # a visible fold line is the most precise place to cut
        x = int(round(min(folds, key=lambda c: abs(c - w / 2))))
    else:
        x = lo + int(np.argmin(column_ink[lo:hi] + 1e-3 * paper[lo:hi]))
    text_level = np.percentile(column_ink, 75)
    left_text, right_text = column_ink[:x].mean(), column_ink[x:].mean()
    if text_level == 0 or min(left_text, right_text) < 0.25 * text_level:
        return None
    if column_ink[x] > config.GUTTER_MAX_INK * text_level:
        return None
    if paper[x] > config.GUTTER_DARKNESS * np.percentile(paper, 75):
        return None
    return int(round(x / scale))


def split_spread(page, gutter_x):
    # a thin strip either side of the fold is dropped: it holds the fold line and the gutter's shadow
    trim = round(config.FOLD_TRIM * page.shape[1])
    return page[:, :max(1, gutter_x - trim)], page[:, min(page.shape[1] - 1, gutter_x + trim):]


def glare_spots(page):
    if page.ndim == 2:
        return None
    small, _ = resize_long_side(page, 800)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2].astype(np.float32)
    # glare is a highlight brighter than the paper around it; evenly bright paper is not glare
    tiny = cv2.resize(value, (value.shape[1] // 8, value.shape[0] // 8), interpolation=cv2.INTER_AREA)
    tiny = cv2.GaussianBlur(tiny, (0, 0), config.GLARE_CONTEXT_SIGMA * max(tiny.shape))
    surroundings = cv2.resize(tiny, (value.shape[1], value.shape[0]), interpolation=cv2.INTER_LINEAR)
    bright = ((value >= config.GLARE_MIN_VALUE) & (hsv[:, :, 1] <= config.GLARE_MAX_SATURATION)
              & (value - surroundings >= config.GLARE_MIN_EXCESS)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    h, w = bright.shape
    keep = np.zeros(count, bool)
    for i, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
        touches_border = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        # a lamp reflection is a compact spot inside the page; bright regions running off the edge are just lighting
        keep[i] = config.GLARE_MIN_AREA * bright.size <= area <= config.GLARE_MAX_AREA * bright.size and not touches_border
    return keep[labels]


def glare_fraction(page):
    spots = glare_spots(page)
    return 0.0 if spots is None else float(spots.mean())


def glare_mask(page):
    spots = glare_spots(page)
    if spots is None or not spots.any():
        return None
    h, w = page.shape[:2]
    return cv2.resize(spots.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


def page_warnings(sharpness, glare, blank):
    warnings = []
    if is_blurry(sharpness):
        warnings.append(f"photo looks blurry (sharpness {sharpness:.2f}), consider retaking")
    if glare >= config.GLARE_WARN_FRACTION:
        warnings.append(f"glare covers {glare * 100:.1f}% of the page")
    if blank:
        warnings.append("page looks blank")
    return warnings
