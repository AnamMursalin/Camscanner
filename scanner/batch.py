import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

import cv2

from . import config
from .export import write_pdf
from .io_utils import InputError, load_image, save_image, unique_stems
from .pipeline import scan_image
from .quality import find_duplicates


@dataclass(frozen=True)
class BatchOptions:
    out_dir: Path                   # every output goes here, never next to the originals
    mode: str = "color"             # color / gray / bw / original
    use_osd: bool = True            # allow Tesseract as orientation second opinion
    debug: bool = False             # also save every intermediate stage
    split_spreads: bool = True      # cut open-book photos into two pages at the fold
    glare_fix: bool = config.GLARE_FIX   # subtract glare spots before enhancement
    adjustments: tuple = ()         # manual adjustments as (name, value) pairs, e.g. (("gamma", 1.5),)


def output_path(stem, options, part=None):
    extension = ".png" if options.mode == "bw" else ".jpg"
    suffix = f"_p{part}" if part else ""
    return options.out_dir / f"{stem}{suffix}_{options.mode}{extension}"


def limit_threads():
    # each process already gets its own core; letting OpenCV/Tesseract spawn more threads only slows things down
    cv2.setNumThreads(1)
    os.environ["OMP_THREAD_LIMIT"] = "1"


def process_file(path, stem, options, protected):
    base = {"input": Path(path).name, "status": "failed"}
    start = time.perf_counter()
    try:
        result = scan_image(load_image(path), mode=options.mode, use_osd=options.use_osd,
                            split_spreads=options.split_spreads, glare_fix=options.glare_fix,
                            adjustments=dict(options.adjustments))
        if options.debug:
            for stage, img in result.stages.items():
                save_image(img, options.out_dir / "debug" / stem / f"{stage}.jpg", protected=protected)
        q = result.quality
        base.update(status="warning" if result.warnings else "ok",
                    detect_method=result.detection.method, detect_confidence=round(result.detection.confidence, 3),
                    paper=result.paper or "", rotation_deg=result.quarter_turns * 90,
                    skew_deg=round(result.skew_deg, 2), orientation_method=result.orientation_method,
                    sharpness=round(q["sharpness"], 3), glare_pct=round(q["glare"] * 100, 2), blank=q["blank"],
                    warnings="; ".join(result.warnings))
        split = len(result.parts) > 1
        rows = []
        for number, part in enumerate(result.parts, 1):
            saved = save_image(part, output_path(stem, options, number if split else None), protected=protected,
                               jpeg_quality=config.IMAGE_JPEG_QUALITY)
            rows.append({**base, "part": f"{number}/{len(result.parts)}", "output": str(saved),
                         **({"paper": ""} if split else {})})
    except InputError as err:
        rows = [{**base, "error": str(err)}]
    except Exception as err:  # noqa: BLE001 -- one bad file must be reported, not abort the whole batch
        rows = [{**base, "error": f"unexpected {type(err).__name__}: {err}"}]
    for row in rows:
        row["seconds"] = round(time.perf_counter() - start, 2)
    return rows


def mark_duplicates(rows):
    scanned = [r for r in rows if r["status"] != "failed"]
    pages = [cv2.imread(r["output"], cv2.IMREAD_GRAYSCALE) for r in scanned]
    for row, match in zip(scanned, find_duplicates(pages, [r["blank"] for r in scanned])):
        row["duplicate_of"] = Path(scanned[match]["output"]).name if match is not None else ""


def run_batch(inputs, options, workers=config.BATCH_WORKERS):
    inputs = [Path(p) for p in inputs]
    workers = min(workers or os.cpu_count() or 1, len(inputs)) or 1
    protected = tuple(inputs)
    stems = unique_stems(inputs)
    if workers == 1:
        per_file = [process_file(p, s, options, protected) for p, s in zip(inputs, stems)]
    else:
        with ProcessPoolExecutor(workers, initializer=limit_threads) as pool:
            # map keeps the input order, so page 1 stays page 1 in the PDF
            per_file = list(pool.map(process_file, inputs, stems, repeat(options), repeat(protected)))
    rows = [row for file_rows in per_file for row in file_rows]
    mark_duplicates(rows)
    return rows


def pdf_pages(rows, keep_blank=False, keep_duplicates=False):
    return [r for r in rows if r["status"] != "failed" and (keep_blank or not r["blank"])
            and (keep_duplicates or not r["duplicate_of"])]


def build_pdf(rows, pdf_path, searchable=False):
    pages = []
    for row in rows:
        image = cv2.imread(row["output"], cv2.IMREAD_UNCHANGED)
        pages.append((image, row.get("paper") or None))
    if not pages:
        raise InputError("no page was scanned successfully, so no PDF was written")
    return write_pdf(pages, pdf_path, searchable)
