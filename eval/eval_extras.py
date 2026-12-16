import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner import quality  # noqa: E402 -- needs the sys.path line above
from scanner.enhance import enhance_gray  # noqa: E402
from scanner.io_utils import load_image  # noqa: E402
from scanner.pipeline import scan_image  # noqa: E402


def confusion(name, truth, predicted):
    tp = sum(t and p for t, p in zip(truth, predicted))
    fp = sum(p and not t for t, p in zip(truth, predicted))
    fn = sum(t and not p for t, p in zip(truth, predicted))
    tn = len(truth) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    print(f"{name:10s} cases {tp + fn:2d}/{len(truth)}  TP {tp:2d} FP {fp:2d} FN {fn:2d} TN {tn:2d}  "
          f"precision {precision * 100:5.1f}%  recall {recall * 100:5.1f}%  accuracy {(tp + tn) / len(truth) * 100:5.1f}%")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall}


def evaluate(folder):
    labels = json.loads((Path(folder) / "labels.json").read_text())
    rows, pages = [], []
    for item in labels:
        photo = load_image(Path(folder) / item["file"])
        # glare_fix off: the checks must see the page as photographed, not after glare was removed
        result = scan_image(photo, mode="original", use_osd=False, glare_fix=False)
        page = result.page
        rows.append({"file": item["file"], "tags": item["tags"], "duplicate_of": item.get("duplicate_of"),
                     "sharpness": quality.sharpness_score(photo, result.corners),
                     "blank": quality.is_blank(page), "gutter": quality.find_gutter(page),
                     "glare": quality.glare_fraction(page)})
        pages.append(enhance_gray(page))
    found = quality.find_duplicates(pages, [r["blank"] for r in rows])
    for row, match in zip(rows, found):
        row["found_duplicate_of"] = rows[match]["file"] if match is not None else None
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate blur, blank, duplicate, two-page and glare checks")
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--save")
    args = parser.parse_args()
    rows = [r for folder in args.folders for r in evaluate(folder)]
    summary = {
        "blur": confusion("blur", ["blur" in r["tags"] for r in rows],
                          [quality.is_blurry(r["sharpness"]) for r in rows]),
        "blank": confusion("blank", ["blank" in r["tags"] for r in rows], [r["blank"] for r in rows]),
        "spread": confusion("two-page", ["spread" in r["tags"] for r in rows], [r["gutter"] is not None for r in rows]),
        "glare": confusion("glare", ["glare" in r["tags"] for r in rows],
                           [r["glare"] >= quality.config.GLARE_WARN_FRACTION for r in rows]),
        "duplicate": confusion("duplicate", [r["duplicate_of"] is not None for r in rows],
                               [r["found_duplicate_of"] is not None for r in rows]),
    }
    wrong_source = [r["file"] for r in rows if r["duplicate_of"] and r["found_duplicate_of"]
                    and r["found_duplicate_of"] != r["duplicate_of"]]
    print(f"duplicates matched to the wrong original: {len(wrong_source)}")
    for r in rows:
        mistakes = []
        if ("blur" in r["tags"]) != quality.is_blurry(r["sharpness"]):
            mistakes.append(f"blur score {r['sharpness']:.3f}")
        if ("spread" in r["tags"]) != (r["gutter"] is not None):
            mistakes.append("two-page")
        if ("blank" in r["tags"]) != r["blank"]:
            mistakes.append("blank")
        if (r["duplicate_of"] is not None) != (r["found_duplicate_of"] is not None):
            mistakes.append(f"duplicate (truth {r['duplicate_of']}, found {r['found_duplicate_of']})")
        if mistakes:
            print(f"  {r['file']} {r['tags']}: {', '.join(mistakes)}")
    if args.save:
        Path(args.save).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
