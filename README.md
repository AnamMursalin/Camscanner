# Intelligent Document Scanner

A desktop document scanner (CamScanner-style) built with a custom digital image processing pipeline in Python and OpenCV.

## Install
```bash
pip install -r requirements.txt
```
Two system packages are also needed: Tesseract OCR (orientation fallback, searchable PDFs, readability measurements) and Tk for the desktop app: `sudo apt install tesseract-ocr python3-tk`.

## Usage
Desktop app:
```bash
python3 app.py [image-or-folder]
```
While photos load, the app shows the photo being scanned, the current step and a progress bar with a Cancel button.

Command line:
```bash
python3 scan.py scan <image-or-folder> --mode magic --pdf scans.pdf [--searchable] [--debug]
python3 scan.py scan <image-or-folder> --mode color --gamma 1.4 --whiten 30 --sharpness 20
python3 scan.py detect <image-or-folder> --out output/detect --debug
```
Filters (`--mode`): `original`, `auto` (Auto Enhance), `magic` (Magic Color), `color` (Clean Colour, the default), `gray`, `bw` (Black & White), `lighten`, `darken`.

Manual adjustments, applied after the filter: `--brightness`, `--contrast`, `--exposure`, `--gamma`, `--saturation`, `--sharpness`, `--whiten` (run `python3 scan.py scan --help` for ranges). In the app they are the sliders in the "Adjust this page" panel.

Glare spots are removed automatically; `--no-glare-fix` (or unticking "Remove glare" in the app) only warns instead.

Other options: `--keep-blank`, `--keep-duplicates`, `--no-split` (open-book photos), `--no-osd`, `--workers N`.

## Evaluation
```bash
python3 tools/make_synthetic.py --out data/synthetic_test --count 40 --seed 2026
python3 eval/eval_detection.py data/synthetic_test
python3 eval/eval_geometry.py data/synthetic_test
python3 eval/eval_enhance.py data/synthetic_test
python3 tools/make_synthetic.py --out data/extras_test --count 40 --seed 3030 --blank-fraction 0.15 --duplicate-fraction 0.25 --spread-fraction 0.2
python3 eval/eval_extras.py data/extras_test data/synthetic_test
python3 eval/eval_glare.py data/synthetic_test data/extras_test
```

Harder detection sets: patterned backgrounds (blankets, carpets) and pages running off the photo. `hard_tune` was used for tuning; `hard_test` is held out.
```bash
python3 tools/make_synthetic.py --out data/hard_tune --count 40 --seed 4040 --texture-fraction 0.6 --off-frame-fraction 0.5 --spread-fraction 0.25
python3 tools/make_synthetic.py --out data/hard_test --count 40 --seed 5050 --texture-fraction 0.6 --off-frame-fraction 0.5 --spread-fraction 0.25
python3 eval/eval_detection.py data/hard_test
python3 eval/eval_detection.py data/real
```
`data/real/labels.json` holds hand-marked corners for 8 of the real phone photos in `data/my_photos`.

## Project layout
See `docs/VIVA_GUIDE.md` for the full map of files, functions and the DIP concept behind every stage.
