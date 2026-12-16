import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.eval_enhance import ink_f1, ocr_similarity, ocr_text, reference_gray  # noqa: E402 -- needs sys.path
from eval.eval_geometry import upright_pages  # noqa: E402
from scanner import config  # noqa: E402
from scanner.enhance import enhance_bw, enhance_gray, odd, remove_glare  # noqa: E402
from scanner.quality import glare_fraction, glare_mask  # noqa: E402


def region_ssim(a, b, region):
    _, full = structural_similarity(a, b, data_range=255, full=True)
    return float(full[region].mean())


def evaluate(folders, use_ocr):
    rows = []
    for folder in folders:
        for item, _, page, clean in upright_pages(folder):
            glare = glare_fraction(page)
            mask = glare_mask(page) if glare >= config.GLARE_WARN_FRACTION else None
            if mask is None:
                continue
            fixed = remove_glare(page, mask)
            halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(config.GLARE_HALO * max(mask.shape)),) * 2)
            region = cv2.dilate(mask, halo).astype(bool)
            ref = reference_gray(clean)
            row = {"file": item["file"], "real_glare": "glare" in item["tags"], "glare_pct": round(glare * 100, 2)}
            for name, image in (("before", page), ("after", fixed)):
                gray, bw = enhance_gray(image), enhance_bw(image)
                row[f"ssim_region_{name}"] = region_ssim(gray, ref, region)
                row[f"ssim_page_{name}"] = float(structural_similarity(gray, ref, data_range=255))
                row[f"ink_f1_region_{name}"] = ink_f1(np.where(region, bw, 255), np.where(region[..., None], clean, 255))
                if use_ocr and item["tags"][0] == "printed":
                    row[f"ocr_{name}"] = ocr_similarity(gray, ocr_text(ref))
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Does glare removal help? Compares enhancement with and without it")
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--save")
    args = parser.parse_args()
    rows = evaluate(args.folders, not args.no_ocr)
    for group, wanted in (("pages with real glare", True), ("false alarms (no glare in truth)", False)):
        chosen = [r for r in rows if r["real_glare"] == wanted]
        if not chosen:
            continue
        print(f"{group}: {len(chosen)}")
        for metric in ("ssim_region", "ssim_page", "ink_f1_region", "ocr"):
            before = [r[f"{metric}_before"] for r in chosen if f"{metric}_before" in r]
            after = [r[f"{metric}_after"] for r in chosen if f"{metric}_after" in r]
            if before:
                better = sum(a > b + 1e-4 for a, b in zip(after, before))
                print(f"  {metric:14s} before {np.mean(before):.3f}  after {np.mean(after):.3f}  "
                      f"improved on {better}/{len(before)}")
    if args.save:
        Path(args.save).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
