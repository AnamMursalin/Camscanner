import argparse
import sys
import time
from pathlib import Path

import cv2

from scanner import config
from scanner.adjust import check
from scanner.batch import BatchOptions, build_pdf, pdf_pages, run_batch
from scanner.detect import detect_page
from scanner.enhance import MODES
from scanner.export import write_report
from scanner.io_utils import InputError, collect_inputs, load_image, save_image, unique_stems


def draw_detection(image, det):
    canvas = image.copy()
    thickness = max(2, image.shape[1] // 300)
    color = (0, 200, 0) if det.found else (0, 0, 255)
    cv2.polylines(canvas, [det.corners.astype(int)], True, color, thickness)
    for (x, y), name in zip(det.corners.astype(int), ("TL", "TR", "BR", "BL")):
        cv2.circle(canvas, (x, y), 3 * thickness, color, -1)
        cv2.putText(canvas, name, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, thickness * 0.5, color, thickness)
    return canvas


def run_detect(args):
    inputs = collect_inputs(args.input)
    out_dir = Path(args.out)
    failures = 0
    for path, stem in zip(inputs, unique_stems(inputs)):
        try:
            image = load_image(path)
        except InputError as err:
            failures += 1
            print(f"[FAILED] {err}")
            continue
        det = detect_page(image)
        status = "OK" if det.found else "NOT FOUND, using full image"
        print(f"[{status}] {path.name}: method={det.method} confidence={det.confidence:.2f}")
        save_image(draw_detection(image, det), out_dir / f"{stem}_detected.jpg", protected=inputs)
        if args.debug:
            for stage, img in det.debug.items():
                save_image(img, out_dir / "debug" / stem / f"{stage}.png", protected=inputs)
    print(f"done: {len(inputs) - failures} processed, {failures} failed, results in {out_dir}")


def print_row(row):
    if row["status"] == "failed":
        print(f"[FAILED] {row['error']}")
        return
    flags = [f for f, on in (("BLANK", row["blank"]), (f"DUPLICATE of {row['duplicate_of']}", row["duplicate_of"])) if on]
    part = f" part {row['part']}" if row["part"] != "1/1" else ""
    print(f"[{row['status'].upper()}] {row['input']}{part}: detect={row['detect_method']} ({row['detect_confidence']:.2f}) "
          f"paper={row['paper'] or '-'} rotated={row['rotation_deg']}° skew={row['skew_deg']:+.1f}° "
          f"sharpness={row['sharpness']:.2f} {row['seconds']:.1f}s {' '.join(flags)}"
          f"{(' | ' + row['warnings']) if row['warnings'] else ''}")


def run_scan(args):
    inputs = collect_inputs(args.input)
    try:
        adjustments = check({name: getattr(args, name) for name in config.ADJUST_RANGES
                             if getattr(args, name) is not None})
    except ValueError as err:
        sys.exit(f"error: {err}")
    options = BatchOptions(Path(args.out), args.mode, not args.no_osd, args.debug, not args.no_split,
                           not args.no_glare_fix, tuple(adjustments.items()))
    start = time.perf_counter()
    rows = run_batch(inputs, options, args.workers)
    for row in rows:
        print_row(row)
    report = write_report(rows, options.out_dir)
    failed = sum(row["status"] == "failed" for row in rows)
    print(f"done: {len(rows) - failed} page(s) scanned, {failed} failed in {time.perf_counter() - start:.1f}s; "
          f"report: {report}")
    if args.pdf:
        keep = pdf_pages(rows, args.keep_blank, args.keep_duplicates)
        dropped = len(rows) - failed - len(keep)
        pdf = build_pdf(keep, options.out_dir / args.pdf, args.searchable)
        print(f"PDF: {pdf} ({len(keep)} page{'s' if len(keep) != 1 else ''}"
              f"{', searchable' if args.searchable else ''}"
              f"{f', left out {dropped} blank/duplicate page(s)' if dropped else ''})")


def main():
    parser = argparse.ArgumentParser(description="Intelligent document scanner")
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="detect, flatten, straighten and save each page")
    scan.add_argument("input", help="image file or folder")
    scan.add_argument("--out", default="output/scan")
    scan.add_argument("--debug", action="store_true", help="also save every intermediate stage")
    scan.add_argument("--no-osd", action="store_true", help="never ask Tesseract about orientation")
    scan.add_argument("--mode", choices=MODES, default="color",
                      help="filter: color (clean colour), gray, bw, original, auto (auto enhance), "
                           "magic (magic color), lighten, darken (default: color)")
    scan.add_argument("--pdf", metavar="NAME.pdf", help="also combine all pages, in file-name order, into one PDF")
    scan.add_argument("--searchable", action="store_true", help="add an invisible OCR text layer to the PDF")
    scan.add_argument("--workers", type=int, default=0, help="parallel processes (default: one per CPU core)")
    scan.add_argument("--no-split", action="store_true", help="never split open-book photos into two pages")
    scan.add_argument("--keep-blank", action="store_true", help="put blank pages in the PDF too")
    scan.add_argument("--keep-duplicates", action="store_true", help="put repeated pages in the PDF too")
    scan.add_argument("--no-glare-fix", action="store_true", help="only warn about glare, don't remove it")
    adjust = scan.add_argument_group("manual adjustments, applied after the filter")
    for name, (low, high, neutral) in config.ADJUST_RANGES.items():
        adjust.add_argument(f"--{name}", type=type(neutral), metavar="N",
                            help=f"{low} to {high} (neutral {neutral})")
    scan.set_defaults(func=run_scan)
    detect = sub.add_parser("detect", help="find the page in each image and draw its corners")
    detect.add_argument("input", help="image file or folder")
    detect.add_argument("--out", default="output/detect")
    detect.add_argument("--debug", action="store_true", help="also save every intermediate stage")
    detect.set_defaults(func=run_detect)
    args = parser.parse_args()
    try:
        args.func(args)
    except InputError as err:
        sys.exit(f"error: {err}")


if __name__ == "__main__":
    main()
