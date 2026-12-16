import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config

Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS


class InputError(Exception):
    pass


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", Path(path).name)]


def collect_inputs(path):
    path = Path(path)
    if not path.exists():
        raise InputError(f"{path}: path does not exist")
    if path.is_file():
        return [path]
    # unsupported files are kept so they get reported as failures instead of silently skipped
    files = [p for p in path.iterdir() if p.is_file() and not p.name.startswith(".")]
    return sorted(files, key=natural_key)


def unique_stems(paths):
    # page.jpg and page.png would both be saved as page_color.jpg and one page would be lost,
    # so clashing names get their extension added (page_jpg, page_png) and, if needed, a number
    counts = Counter(Path(p).stem.lower() for p in paths)
    used, stems = set(), []
    for p in map(Path, paths):
        stem = p.stem if counts[p.stem.lower()] == 1 else f"{p.stem}_{p.suffix[1:].lower()}"
        candidate, n = stem, 2
        while candidate.lower() in used:
            candidate, n = f"{stem}_{n}", n + 1
        used.add(candidate.lower())
        stems.append(candidate)
    return stems


def is_video(path):
    return Path(path).suffix.lower() in config.VIDEO_EXTENSIONS


def load_image(path):
    path = Path(path)
    if not path.is_file():
        raise InputError(f"{path.name}: file not found")
    if path.suffix.lower() not in config.IMAGE_EXTENSIONS:
        raise InputError(f"{path.name}: unsupported format '{path.suffix or 'none'}'")
    try:
        with Image.open(path) as im:
            # phones save portrait photos sideways and record the rotation in EXIF
            im = ImageOps.exif_transpose(im)
            rgb = np.asarray(im.convert("RGB"))
    except Image.DecompressionBombError:
        raise InputError(f"{path.name}: image is too large to process safely")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as err:
        raise InputError(f"{path.name}: not a readable image ({type(err).__name__})")
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    validate_image(image, path.name)
    return image


def validate_image(image, name="image"):
    h, w = image.shape[:2]
    if min(h, w) < config.MIN_IMAGE_SIDE:
        raise InputError(f"{name}: too small ({w}x{h}), need at least {config.MIN_IMAGE_SIDE}px per side")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.std() < config.UNIFORM_STD_LIMIT:
        raise InputError(f"{name}: image is blank or uniform, no document visible")


def resize_long_side(image, long_side):
    h, w = image.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return image.copy(), 1.0
    resized = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def save_image(image, out_path, protected=(), jpeg_quality=95):
    out_path = Path(out_path)
    if out_path.resolve() in {Path(p).resolve() for p in protected}:
        raise InputError(f"{out_path.name}: refusing to overwrite an original input file")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if out_path.suffix.lower() in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(out_path.suffix, image, params)
    if not ok:
        raise InputError(f"{out_path.name}: could not encode image")
    # tofile instead of cv2.imwrite so paths with spaces/unicode work on every OS
    buf.tofile(str(out_path))
    return out_path
