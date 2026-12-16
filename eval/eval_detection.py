import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import corner_error, quad_iou  # noqa: E402 -- needs the sys.path line above
from scanner.detect import detect_page, detect_page_baseline  # noqa: E402
from scanner.io_utils import load_image  # noqa: E402

SUCCESS_IOU = 0.90


def evaluate(folder, detector):
    labels = json.loads((Path(folder) / "labels.json").read_text())
    rows = []
    for item in labels:
        image = load_image(Path(folder) / item["file"])
        start = time.perf_counter()
        det = detector(image)
        seconds = time.perf_counter() - start
        iou = quad_iou(det.corners, item["corners"], image.shape)
        rows.append({"file": item["file"], "tags": item["tags"], "method": det.method, "found": det.found,
                     "confidence": round(det.confidence, 3), "iou": round(iou, 4),
                     "corner_err": round(corner_error(det.corners, item["corners"]), 4),
                     "success": iou >= SUCCESS_IOU, "seconds": round(seconds, 3)})
    return rows


def summarise(name, rows):
    iou = np.array([r["iou"] for r in rows])
    err = np.array([r["corner_err"] for r in rows])
    ok = np.array([r["success"] for r in rows])
    print(f"{name:10s} success {ok.mean() * 100:5.1f}%  mean IoU {iou.mean():.3f}  "
          f"median corner error {np.median(err) * 100:.2f}% of diagonal  "
          f"mean time {np.mean([r['seconds'] for r in rows]) * 1000:.0f} ms")


def main():
    parser = argparse.ArgumentParser(description="Compare page detection against ground-truth corners")
    parser.add_argument("folder", help="folder containing images and labels.json")
    parser.add_argument("--save", help="write per-image results to this JSON file")
    args = parser.parse_args()

    results = {"baseline": evaluate(args.folder, detect_page_baseline), "ours": evaluate(args.folder, detect_page)}
    for name, rows in results.items():
        summarise(name, rows)
    failures = [r for r in results["ours"] if not r["success"]]
    for r in failures:
        print(f"  FAIL {r['file']}  iou={r['iou']}  method={r['method']}  conf={r['confidence']}  tags={r['tags']}")
    if args.save:
        Path(args.save).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
