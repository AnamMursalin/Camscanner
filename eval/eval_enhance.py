import argparse
import difflib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.eval_geometry import upright_pages  # noqa: E402 -- needs the sys.path line above
from scanner import enhance as en  # noqa: E402


def clahe(page):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(en.to_gray(page))


def otsu_raw(page):
    return cv2.threshold(en.to_gray(page), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def adaptive_mean(page):
    return cv2.adaptiveThreshold(en.to_gray(page), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, 10)


def bw_without_denoise(page):
    return en.remove_specks(en.binarize_sauvola(en.remove_shadows(en.to_gray(page))))


def bw_otsu_after_shadow_removal(page):
    flat = en.remove_shadows(en.denoise(en.to_gray(page)))
    return cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def gray_without_shadow_removal(page):
    return en.unsharp_mask(en.stretch_contrast(en.denoise(en.to_gray(page))))


GRAY_METHODS = {"raw photo": en.to_gray, "CLAHE (baseline)": clahe,
                "ours w/o shadow removal": gray_without_shadow_removal, "ours gray": en.enhance_gray,
                "Auto Enhance filter": en.enhance_auto, "Magic Color filter": en.enhance_magic}
BW_METHODS = {"global Otsu (baseline)": otsu_raw, "adaptive mean (baseline)": adaptive_mean,
              "ours w/o denoise": bw_without_denoise, "ours with Otsu": bw_otsu_after_shadow_removal,
              "ours B&W": en.enhance_bw}
OCR_METHODS = {"raw photo", "CLAHE (baseline)", "ours gray", "Auto Enhance filter", "Magic Color filter", "global Otsu (baseline)",
               "adaptive mean (baseline)", "ours B&W"}


def reference_gray(clean):
    gray = en.to_gray(clean).astype(np.float32)
    return np.clip(gray / np.percentile(gray, 90) * 255, 0, 255).astype(np.uint8)


def ink_f1(binary, clean):
    pred, truth = binary == 0, en.to_gray(clean) < 128
    tp = np.count_nonzero(pred & truth)
    precision, recall = tp / max(1, np.count_nonzero(pred)), tp / max(1, np.count_nonzero(truth))
    return 2 * precision * recall / max(1e-9, precision + recall)


def ocr_text(image):
    return " ".join(pytesseract.image_to_string(image, config="--psm 6").lower().split())


def ocr_similarity(image, reference_text):
    return difflib.SequenceMatcher(None, ocr_text(image), reference_text).ratio()


def main():
    parser = argparse.ArgumentParser(description="Compare enhancement methods against the clean pages")
    parser.add_argument("folder")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--save")
    args = parser.parse_args()

    scores = {name: {"ssim": [], "psnr": [], "f1": [], "ocr": [], "ms": []} for name in {**GRAY_METHODS, **BW_METHODS}}
    for item, _, page, clean in upright_pages(args.folder):
        ref = reference_gray(clean)
        printed = item["tags"][0] != "handwritten"
        ref_text = ocr_text(ref) if printed and not args.no_ocr else None
        for name, method in {**GRAY_METHODS, **BW_METHODS}.items():
            start = time.perf_counter()
            out = en.to_gray(method(page))
            scores[name]["ms"].append((time.perf_counter() - start) * 1000)
            scores[name]["ssim"].append(structural_similarity(out, ref, data_range=255))
            scores[name]["psnr"].append(peak_signal_noise_ratio(ref, out, data_range=255))
            if name in BW_METHODS:
                scores[name]["f1"].append(ink_f1(out, clean))
            if ref_text and name in OCR_METHODS:
                scores[name]["ocr"].append(ocr_similarity(out, ref_text))

    summary = {}
    print(f"{'method':28s} {'SSIM':>6s} {'PSNR':>6s} {'ink F1':>7s} {'OCR sim':>8s} {'time':>7s}")
    for name, s in scores.items():
        row = {k: float(np.mean(v)) if v else None for k, v in s.items()}
        summary[name] = row
        f1 = f"{row['f1']:.3f}" if row["f1"] is not None else "-"
        ocr = f"{row['ocr'] * 100:.1f}%" if row["ocr"] is not None else "-"
        print(f"{name:28s} {row['ssim']:6.3f} {row['psnr']:6.2f} {f1:>7s} {ocr:>8s} {row['ms']:5.0f}ms")
    if args.save:
        Path(args.save).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
