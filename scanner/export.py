import csv
import io
import json
from pathlib import Path

import cv2
import fitz
import numpy as np
import pytesseract
from PIL import Image

from . import config


def page_size_points(image, paper):
    h, w = image.shape[:2]
    if paper in config.PAPER_POINTS:
        short, long = config.PAPER_POINTS[paper]
        return (short, long) if h >= w else (long, short)
    width = config.DEFAULT_PAGE_WIDTH_PT
    return width, width * h / w


def is_binary(image):
    return image.ndim == 2 and np.isin(image, (0, 255)).all()


def encode_for_pdf(image):
    if is_binary(image):
        pil = Image.fromarray(image).convert("1")
        buffer = io.BytesIO()
        pil.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, config.PDF_JPEG_QUALITY])
    return buf.tobytes()


def searchable_page(image, dpi):
    rgb = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pdf_bytes = pytesseract.image_to_pdf_or_hocr(Image.fromarray(rgb), extension="pdf",
                                                 config=f"--dpi {round(dpi)}")
    return fitz.open("pdf", pdf_bytes)


def write_pdf(ordered_pages, out_path, searchable=False, progress=None):
    doc = fitz.open()
    for number, (image, paper) in enumerate(ordered_pages, 1):
        if progress:
            progress((number - 1) / len(ordered_pages), f"Writing page {number} of {len(ordered_pages)}", image)
        width, height = page_size_points(image, paper)
        if searchable:
            # Tesseract sizes the page as pixels / dpi, so this dpi makes it exactly the paper width
            ocr = searchable_page(image, image.shape[1] / (width / 72))
            doc.insert_pdf(ocr)
            ocr.close()
        else:
            page = doc.new_page(width=width, height=height)
            page.insert_image(page.rect, stream=encode_for_pdf(image))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path), garbage=3, deflate=True)
    doc.close()
    return out_path


REPORT_FIELDS = ["input", "part", "status", "output", "detect_method", "detect_confidence", "paper",
                 "rotation_deg", "skew_deg", "orientation_method", "sharpness", "glare_pct", "blank",
                 "duplicate_of", "warnings", "error", "seconds"]


def write_report(rows, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in REPORT_FIELDS})
    (out_dir / "report.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return out_dir / "report.csv"
