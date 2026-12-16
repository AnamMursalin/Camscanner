import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.detect import detect_page  # noqa: E402 -- needs the sys.path line above
from scanner.geometry import output_size, order_corners, rotate_quarter, rotate_small  # noqa: E402
from scanner.io_utils import load_image  # noqa: E402
from scanner.orient import (estimate_skew, estimate_skew_min_area_rect, orientation_osd,  # noqa: E402
                            orientation_own, detect_orientation)


def upright_pages(folder):
    labels = json.loads((Path(folder) / "labels.json").read_text())
    for item in labels:
        photo = load_image(Path(folder) / item["file"])
        clean = cv2.imread(str(Path(folder) / "clean" / item["file"].replace(".jpg", ".png")))
        h, w = clean.shape[:2]
        truth = np.array(item["corners"], np.float32)
        target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        page = cv2.warpPerspective(photo, cv2.getPerspectiveTransform(truth, target), (w, h))
        yield item, photo, page, clean


def eval_orientation(pages, osd_limit):
    results = {"own": [], "tesseract": [], "combined": []}
    seconds = {"own": [], "tesseract": [], "combined": []}
    for index, (_, _, page, _) in enumerate(pages):
        for k in range(4):
            rotated = rotate_quarter(page, k)
            expected = (4 - k) % 4
            start = time.perf_counter()
            results["own"].append(orientation_own(rotated)[0] == expected)
            seconds["own"].append(time.perf_counter() - start)
            start = time.perf_counter()
            results["combined"].append(detect_orientation(rotated)[0] == expected)
            seconds["combined"].append(time.perf_counter() - start)
            if index < osd_limit:
                start = time.perf_counter()
                osd = orientation_osd(rotated)
                seconds["tesseract"].append(time.perf_counter() - start)
                results["tesseract"].append(osd is not None and osd[0] == expected)
    for name, hits in results.items():
        if hits:
            print(f"orientation {name:10s} accuracy {np.mean(hits) * 100:5.1f}%  ({len(hits)} tests, "
                  f"{np.mean(seconds[name]) * 1000:.0f} ms each)")
    return {k: float(np.mean(v)) for k, v in results.items() if v}


def eval_skew(pages, rng):
    errors = {"projection_profile": [], "min_area_rect": []}
    for _, _, page, _ in pages:
        true_angle = rng.uniform(-10, 10)
        tilted = rotate_small(page, -true_angle)
        errors["projection_profile"].append(abs(estimate_skew(tilted) - true_angle))
        errors["min_area_rect"].append(abs(estimate_skew_min_area_rect(tilted) - true_angle))
    for name, err in errors.items():
        err = np.array(err)
        print(f"skew {name:20s} mean error {err.mean():.2f}°  median {np.median(err):.2f}°  "
              f"within 0.5°: {np.mean(err <= 0.5) * 100:.0f}%")
    return {k: float(np.mean(v)) for k, v in errors.items()}


def eval_aspect(pages):
    errors = {"side_lengths": [], "with_paper_snap": []}
    for _, photo, _, clean in pages:
        det = detect_page(photo)
        h, w = clean.shape[:2]
        true_ratio = max(h, w) / min(h, w)
        quad = order_corners(det.corners)
        for name, snap in (("side_lengths", False), ("with_paper_snap", True)):
            ow, oh, _ = output_size(quad, snap)
            errors[name].append(abs(max(ow, oh) / min(ow, oh) - true_ratio) / true_ratio)
    for name, err in errors.items():
        err = np.array(err)
        print(f"aspect {name:16s} mean error {err.mean() * 100:.2f}%  exact (<0.5%): {np.mean(err < 0.005) * 100:.0f}%")
    return {k: float(np.mean(v)) for k, v in errors.items()}


def main():
    parser = argparse.ArgumentParser(description="Evaluate orientation, skew and aspect-ratio estimation")
    parser.add_argument("folder")
    parser.add_argument("--osd-pages", type=int, default=15, help="pages tested with slow Tesseract OSD")
    parser.add_argument("--save")
    args = parser.parse_args()
    pages = list(upright_pages(args.folder))
    summary = {"orientation": eval_orientation(pages, args.osd_pages),
               "skew": eval_skew(pages, np.random.default_rng(1)),
               "aspect": eval_aspect(pages)}
    if args.save:
        Path(args.save).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
