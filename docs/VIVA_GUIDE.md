# Viva Guide: Intelligent Document Scanner

This guide grows with every build step. For each step it gives:
**what it does → where it is in the code → the DIP concept and maths → how to change it live → likely viva questions → a try-it-yourself exercise.**

Run commands from inside the `DocScanner/` folder.

---

## Project map (where everything lives)

| File | Pipeline stage | Key functions |
|---|---|---|
| `scanner/config.py` | All tunable numbers | every threshold / kernel size, with a one-line note |
| `scanner/io_utils.py` | Step 1: input and validation | `collect_inputs`, `load_image`, `validate_image`, `resize_long_side`, `save_image` |
| `scanner/detect.py` | Step 2: page detection | `detect_page`, `edge_maps`, `gradient_canny`, `paper_mask`, `merged_lines`, `score_quad`, `detect_page_baseline` |
| `scanner/geometry.py` | Step 3: corner maths, perspective warp, rotation | `order_corners`, `output_size`, `snap_to_paper`, `warp_page`, `rotate_quarter`, `rotate_small` |
| `scanner/orient.py` | Step 3: orientation + deskew | `detect_orientation`, `orientation_own`, `is_sideways`, `updown_score`, `estimate_skew` |
| `scanner/enhance.py` | Step 4 + 7b: shadow removal, denoise, contrast, sharpen, the 8 filters, glare removal | `enhance`, `remove_shadows`, `estimate_background`, `denoise`, `stretch_contrast`, `unsharp_mask`, `binarize_sauvola`, `remove_specks`, `enhance_auto`, `enhance_magic`, `power_law`, `white_balance`, `remove_glare` |
| `scanner/adjust.py` | Step 7b: manual adjustments (sliders) | `apply_adjustments`, `tone_lut`, `whiten_background`, `paper_level`, `sharpen`, `check` |
| `scanner/export.py` | Step 5: PDF (plain / searchable) + CSV/JSON report | `write_pdf`, `page_size_points`, `encode_for_pdf`, `searchable_page`, `write_report` |
| `scanner/batch.py` | Step 5: parallel batch processing | `run_batch`, `process_file`, `build_pdf`, `BatchOptions` |
| `scanner/quality.py` | Step 7: blur, blank, duplicate, two-page split, glare | `sharpness_score`, `character_count`, `is_blank`, `perceptual_hash`, `signatures`, `match_signatures`, `find_gutter`, `split_spread`, `glare_fraction`, `glare_mask` |
| `eval/eval_extras.py` | Step 7 evaluation (precision / recall) | `confusion`, `evaluate` |
| `eval/eval_glare.py` | Step 7b: glare removal before/after | `evaluate`, `region_ssim` |
| `scanner/session.py` | Step 6: per-page state used by the app (no GUI code) | `Page`, `open_page`, `process`, `restyle`, `rotate`, `set_corners`, `reset_corners`, `export_pdf` |
| `app.py` | Step 6: desktop app (Tkinter) | `ScannerApp`: `load_paths`, `on_press/on_drag/on_release`, `draw_loupe`, `run_async`, `report` |
| `widgets.py` | Step 6: look and custom widgets of the app | `LoadingView`, `LampLine`, `Slider`, `FilterStrip`, `PageTray`, `Button` |
| `scanner/pipeline.py` | Chains all stages together | `scan_image`, `correct_geometry`, `ScanResult` |
| `scan.py` | Command-line tool | `scan.py scan <file-or-folder> --debug`, `scan.py detect …` |
| `eval/eval_geometry.py` | Orientation / skew / aspect evaluation | `eval_orientation`, `eval_skew`, `eval_aspect` |
| `eval/eval_enhance.py` | Enhancement vs baselines (SSIM, PSNR, ink F1, OCR) | `reference_gray`, `ink_f1`, `ocr_similarity` |
| `tools/make_synthetic.py` | Test-image generator with known corners | `make_sample`, `apply_shadow`, `apply_glare` |
| `eval/eval_detection.py` | Baseline vs ours, with metrics | `evaluate`, `summarise` |
| `eval/metrics.py` | IoU and corner error | `quad_iou`, `corner_error` |

---

## Step 1: Input loading and validation

### What it does
Accepts a single image **or a whole folder**, loads every file safely, and **rejects bad inputs with a clear reason** instead of crashing. The brief asks for exactly this: "handle invalid inputs, report failures, preserve original files".

### Where in the code
| Job | Function |
|---|---|
| File or folder → sorted list of files | `io_utils.collect_inputs` (uses `natural_key` so `page2` comes before `page10`) |
| Open and decode an image | `io_utils.load_image` |
| Reject tiny / blank images | `io_utils.validate_image` |
| Shrink for fast processing | `io_utils.resize_long_side` |
| Save without ever overwriting an input | `io_utils.save_image` (the `protected=` argument) |

### What gets rejected (tested)
| Bad input | Message |
|---|---|
| Text file renamed to `.jpg` | `not a readable image (UnidentifiedImageError)` |
| Half-downloaded / truncated JPEG | `not a readable image (OSError)` |
| Empty file | `not a readable image` |
| `.docx`, `.gif`, … | `unsupported format` |
| 60×80 image | `too small (60x80)` |
| All-white image | `image is blank or uniform` |
| Giant image (>80 MP) | `too large to process safely` |
| Missing path | `path does not exist` |

### Concepts to explain
- **EXIF orientation.** Phones store a portrait photo sideways and write "rotate 90°" in the EXIF metadata. `ImageOps.exif_transpose` applies it; without it, many phone photos would arrive sideways.
- **Blank-image test.** A uniform image has almost no variation, so the **standard deviation** of its gray levels is ≈ 0. Below `UNIFORM_STD_LIMIT = 3` there is nothing to scan.
- **Why resize for detection?** Detection only needs the page *shape*, not the fine text. Working at 900 px on the long side is ~10× faster. The corners are divided by the scale factor afterwards to map back to full resolution, so **the final scan is still made from the full-quality original**.
- **`INTER_AREA`** is the interpolation used for shrinking. It averages pixel areas, which avoids aliasing (moiré).
- **Originals are never touched.** Outputs go to `output/`, and `save_image` refuses to write to an input's path.

### If the teacher asks…
| Request | What to change |
|---|---|
| "Accept GIF files too" | add `".gif"` to `IMAGE_EXTENSIONS` in `config.py` |
| "Reject images smaller than 500 px" | `MIN_IMAGE_SIDE = 500` in `config.py` |
| "Where do you check for corrupt files?" | `load_image`: the `except (UnidentifiedImageError, OSError, …)` block |
| "Where do you protect the originals?" | `save_image`, the `protected` check |

### Likely viva questions
1. *Why not just `cv2.imread`?* It returns `None` silently for bad files and ignores EXIF rotation in some cases. Pillow raises a specific error we can report, and it handles EXIF.
2. *How do you detect a blank page?* By the standard deviation of gray levels (a fuller blank-page detector that ignores the page border comes in Step 7).
3. *How do you preserve originals?* All writes go to a separate output folder, and the save function refuses to overwrite any input path.

### Try it yourself
```bash
python3 scan.py detect data/synthetic --out output/try1
```
Then put a `.txt` file renamed to `.jpg` into a folder and run the same command on that folder. Watch it get reported, not crash.

---

## Step 2: Page detection

### What it does
Finds the **4 corners of the page** in a photo with a cluttered background. It uses **three independent methods**, gives every candidate quadrilateral a **confidence score**, and keeps the best. If nothing scores above `MIN_CONFIDENCE`, it reports "not found" and falls back to the full image, so it never crashes.

```
photo ─► resize to 900 px ─► Gaussian blur
           │
           ├─ Method A: EDGES  ─ Canny (3 threshold strategies) ─► morphological closing ─► contours ─► 4-point polygon
           ├─ Method B: PAPER  ─ HSV "paperness" ─► Otsu threshold ─► opening + closing ─► largest region ─► 4-point polygon
           └─ Method C: LINES  ─ outlines of A+B ─► Hough transform ─► longest lines + most edge-like lines
                                  + the photo's 4 borders ─► pair parallel sides ─► intersect
                                                                             │
                     every candidate ─► score = 0.5·side evidence + 0.2·area + 0.3·right-angles ─► best one
                     (side evidence = edge on the side × paper on one side / background on the other, sharp step)
                                                                             │
                     best one ─► whole page? (cut by a printed line) ─► open book? (facing page) ─► corners
```

### Where in the code (`scanner/detect.py`)
| Job | Function |
|---|---|
| The whole stage | `detect_page` |
| Classic baseline used for comparison | `detect_page_baseline` |
| Gaussian blur + 3 Canny edge maps | `edge_maps` |
| Canny with thresholds from **brightness median** | `auto_canny` |
| Canny with thresholds from **Otsu on gradient magnitude** | `gradient_canny` |
| Morphological closing of edges | `close_edges` |
| Paper segmentation (HSV + Otsu + opening/closing) | `paper_mask` |
| Contour → 4 corners (convex hull + Douglas–Peucker) | `contour_to_quad` |
| Hough lines + merging of duplicates | `line_segments`, `merged_lines` |
| Lines used for quads: longest + most edge-like | `shortlist`, `segment_evidence` |
| The photo's borders as extra lines | `frame_lines` |
| Line through 2 points / intersection of 2 lines | `homogeneous_line`, `intersect` |
| Build quads from line pairs | `quads_from_lines` |
| Confidence score | `score_quad`, `edge_support`, `side_evidence`, `side_support` |
| Paper inside vs background outside, sharp step | `side_separation`, `side_samples` |
| Page running off the photo | `on_frame`, `frame_side_paper`, `reaches_frame`, `background_beyond` |
| Page cut by a printed line / open book | `whole_page`, `facing_page`, `same_paper` |
| Sort corners TL, TR, BR, BL | `geometry.order_corners` |

### Concepts and maths

**1. Gaussian blur** (`BLUR_KSIZE = 5`). This is a low-pass filter. It removes noise and fine paper texture so Canny doesn't fire on every grain.
$G(x,y) = \frac{1}{2\pi\sigma^2} e^{-(x^2+y^2)/2\sigma^2}$

**2. Gradient (Sobel)**: how fast brightness changes.
$G_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix} * I,\quad G_y = G_x^T * I,\quad |\nabla I| = \sqrt{G_x^2+G_y^2}$

**3. Canny edge detector** in 4 steps:
blur → gradient magnitude and direction → **non-maximum suppression** (keep only the thinnest ridge of each edge) → **hysteresis** with two thresholds (pixels above *high* are edges; pixels between *low* and *high* are kept only if connected to a strong edge).

**4. Choosing Canny thresholds: a key design decision with measured evidence**
- `auto_canny` (common online version): thresholds = median brightness × (1 ± 0.33). **Problem:** it uses *brightness*, but Canny thresholds act on the *gradient*. For a white page on a light table, the median is 203, so the thresholds are 136/255 and the 35-level page border is lost.
- `gradient_canny` (ours): apply **Otsu's method to the histogram of gradient magnitudes**, which splits "flat" pixels from "edge" pixels whatever the brightness. A second, looser pass at half the threshold (`LOOSE_STRICTNESS = 0.5`) catches faint borders.
- Adding this raised success from 70% to 87% on the synthetic set.

**5. Otsu's method** picks the threshold *t* that maximises the **between-class variance**:
$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,[\mu_0(t)-\mu_1(t)]^2$
where ω are the class probabilities and μ the class means. Used twice: on gradients (`gradient_canny`) and on paperness (`paper_mask`).

**6. Morphology** (from your Lecture 07!):
- **Closing** = dilation then erosion (`close_edges`). It joins small gaps in the page outline caused by shadows, glare or a pen crossing the edge.
- **Opening** = erosion then dilation (in `paper_mask`). It removes small bright specks (salt) from the paper mask.

**7. Paper segmentation** (`paper_mask`). In HSV, paper is **bright (high V)** and **colourless (low S)**, so `paperness = V − S`. Otsu then separates paper from most desks. It fails when the desk is also white, which is why it's only one of three methods.

**8. Contours → quadrilateral** (`contour_to_quad`):
- `findContours(RETR_EXTERNAL)` gives only outer boundaries, so the text inside the page is ignored.
- **Convex hull** removes dents (a finger or shadow biting into the edge).
- **Douglas–Peucker** (`approxPolyDP`) simplifies the outline to fewer vertices. We increase its tolerance ε step by step until exactly 4 vertices remain.

**9. Hough transform** (`merged_lines`). Each edge pixel votes for all lines through it in (ρ, θ) space:
$\rho = x\cos\theta + y\sin\theta$
Peaks in the accumulator are straight lines. A page side stays one long line **even when a pen or a touching object breaks the contour**. Segments with almost the same θ and ρ are merged into one line.

**10. Homogeneous coordinates.** A point is (x, y, 1). Then:
- the line through two points is $\ell = p_1 \times p_2$ (cross product): `homogeneous_line`
- the intersection of two lines is $p = \ell_1 \times \ell_2$, then divide by the 3rd coordinate: `intersect`

That's how hidden corners are recovered: intersect the two side lines.

**11. Confidence score** (`score_quad`):
$\text{score} = 0.5\cdot\text{edge support} + 0.2\cdot\text{area score} + 0.3\cdot\text{angle score}$
- **edge support**: the fraction of each side lying on real edges (within 4 px). We use `0.5·mean + 0.5·min` over the 4 sides, because a real page has an edge on **all four** sides, so one invented side pulls the score down. This raised success from 91.7% to 93.3%.
- **area score**: the page should cover a good part of the photo (≥ 10%).
- **angle score**: corners close to 90° (perspective bends them, so the score is soft).

**13. Is this line really the page's edge? (added after real photos failed)**
On real photos the detector cropped *inside* the page: a receipt's table box won, and on a page filling the photo's width two text lines plus the photo's own left/right border won. Edges alone can't tell these apart, because a table border is a strong, straight edge too. Three rules fix it (`side_evidence`):
- **Paper on one side, background on the other** (`side_separation`). For 40 points along each side we compare the colour (Lab, after a median blur that removes text) 8 px inside and 8 px outside. A page edge changes colour; a line *drawn on* the page has paper on both sides. Side evidence = edge support × fraction of points that change by ΔE ≥ 10.
- **A sharp step, not a ramp.** A shadow edge or a book's fold also changes brightness, but slowly (penumbra). So the change measured only 2 px from the side must already be ≥ 40% of the change at 8 px. A paper edge is a step and passes; soft shadows fail. This removed the "page cut along a shadow" errors.
- **Sides on the photo's frame** (`on_frame`). When the page runs out of the photo there is nothing outside to compare with. Such a side counts only if there's paper just inside it (`frame_side_paper`), and at most 2 sides may lie on the frame (3–4 = the whole photo, which is the normal fallback). Hough lines lying on the frame are ignored: they're just contours cut off by the photo's edge (rule 15 adds the frame itself as lines instead).

Result: real photos 2/4 → **4/4** correct; synthetic 170/180 → **172/180**; main held-out set 97.5% → **100%**.

**14. Open books: the facing-page rule** (`facing_page`)
- In an open book the fold is a crisp dark line, so **one page** often looks like the perfect rectangle (on your book photo: left page 0.84, whole book only 0.64, because its outer edges are faint on a light table).
- After choosing the best quad, we look for a candidate that **contains it** (≥ 95%), is **about twice as big** (1.75–2.35×, two equal pages), **scores ≥ 0.55**, shows **some evidence on all four sides** (≥ 0.1), and whose **extra half is paper of the same tint** (≥ 80% in the paper mask, `same_paper`), i.e. the facing page rather than desk.
- The tint check was added after a spice box's front was "grown" over the white table below it: the table is paper-coloured but not the same colour as the box.
- If one exists, the whole book is used (method name ends in `+facing_page`), and Step 7 splits it at the fold.
- The 1.75–2.35 range matters: with 1.6 it chose a box ending in the middle of the right page (1.63×).
- Synthetic sets: no change (180 photos, nothing lost). Real book photo: one page → **both pages**.

**15. Patterned backgrounds and pages that run off the photo (added after more real photos failed)**
Three causes, found on photos of pages lying on a blanket or larger than the photo:
- **The real edge never reached the quad builder.** Only the 10 longest merged Hough lines are paired into quads (more lines = far more quads: 20 lines took ~5 s per photo). On a blanket, many short texture segments merge into "long" lines. On `2page` the page's top edge ranked 17th and 24th, while the top-ranked line had almost no page-edge evidence (0.01 vs 1.00). Fix (`shortlist`): keep the 10 longest lines **plus the 6 single segments that look most like a page edge**, where `segment_evidence` = edge support × paper/background separation × length; duplicates of kept lines are skipped. Single segments are used because a real side can get merged into a texture line next to it.
- **A page running off the photo had no fourth side.** Segments on the photo's border are thrown away, so no quad could close such a page. Fix (`frame_lines`): the 4 photo borders are added as lines. One border, or two opposite borders (a page wider than the photo), may be used. Two borders meeting at a photo corner may not: a printed band meeting the page's edge imitates that too easily.
- **Stricter tests for a side on the frame**, because the border is always a perfect straight line:
  - the neighbouring sides must be real edges right up to the photo's edge (`reaches_frame`, last 30 px). Otherwise the quad is only using the border to close off a light background;
  - frame-side evidence below 0.2 rejects the quad;
  - **desk beyond** (`background_beyond`): at least one neighbouring side must show a different colour 24 px beyond it; with two frame sides, both remaining sides must. A printed band across a receipt, or a form filling the photo, has the same paper again beyond its edge, so it is rejected.

**16. A page cut by a printed line: the whole-page rule** (`whole_page`)
- A printed band, a ruled line or a table border across the page cuts it into a smaller rectangle with very sharp sides. That can outscore the real page, whose sides may lie on the photo's edge or on a pale desk.
- After choosing the best quad, we look for a candidate that is **≥ 15% bigger**, **contains it** (≥ 95%), **runs along two of its opposite sides** (the page sides the printed line crosses, `shares_opposite_sides`), scores ≥ 0.55, has evidence ≥ 0.1 on every side, and whose extra part is **paper of the same tint** (≥ 80% paper; median a\*, b\* within 10 of the best's, `same_paper`).
- Lightness is not compared, because one page of a book can lie in shadow; the colour (a\*, b\*) is, because paper is colourless while a table or a printed box usually is not.
- If several qualify (a receipt can have several bands), the largest is the page. The method name then ends in `+whole_page`.
- Example: the receipt `bill.jpeg`, where the best quad was a printed band across the middle of the receipt; the rule grows it to the whole receipt.

**12. Corner ordering** (`order_corners`): sort the 4 points by angle around their centre (clockwise in image coordinates), then start at the point with the smallest x + y, which is top-left.

### Results (synthetic photos with known corners)
Success = IoU ≥ 0.90 with the true page. Corner error = mean corner distance as a % of the page diagonal.

| Set | Method | Success | Mean IoU | Median corner error |
|---|---|---|---|---|
| Tuning set (60 images) | Baseline: Canny 75/200 + largest 4-point contour | 31.7% | 0.450 | 42.2% |
| Tuning set (60 images) | **Ours** | **100%** | **0.993** | **0.16%** |
| **Held-out set (40 new images, never tuned on)** | Baseline | 32.5% | 0.474 | 36.2% |
| **Held-out set** | **Ours** | **100%** | **0.994** | **0.17%** |
| Held-out extras set (40, blanks/books/duplicates) | Ours | 95.0% | 0.964 | 0.19% |
| Hard tuning set (40: patterned backgrounds, pages off the photo) | Ours, before rules 15–16 | 50.0% | 0.804 | 10.1% |
| Hard tuning set | **Ours** | **87.5%** | **0.947** | 5.2% |
| **Hard held-out set (40, never tuned on)** | Ours, before rules 15–16 | 52.5% | 0.786 | 9.3% |
| **Hard held-out set** | **Ours** | **92.5%** | **0.970** | 2.8% |
| **Real phone photos with marked corners (8)** | Baseline | 1/8 | 0.353 | 34.7% |
| **Real phone photos** | Ours, before rules 15–16 | 6/8 | 0.859 | 1.6% |
| **Real phone photos** | **Ours** | **7/8** | **0.951** | 2.0% |

Corner error is large on the hard sets because many of their pages run off the photo: the true corners lie outside it, where no detector can put them. IoU is measured inside the photo, so it is the fair number there.

How each idea helped (tuning set): baseline 31.7% → +multi-method/scoring 70.0% → +gradient-Otsu Canny 86.7% → +Hough lines 91.7% → +per-side support 93.3% → +paper/background separation, sharp-step test, frame sides 96.7% → +edge-like lines, photo borders as sides, whole-page rule 100%.

Old vs new scoring on all 180 synthetic photos: 170 → 172 correct (lost 3, gained 5); held-out 76 → 76; real photos 2 → 4.

Rules 15–16 on every labelled set (268 photos): 219 → 257 correct, gaining 39 and losing 1 (`hard_tune/syn_008`, where the page's bottom edge never becomes a line candidate). On 44 more unlabelled phone photos, compared by eye, about 18 got clearly better and one got worse: a ruled notebook page filling the photo is now cut at a ruled line.

**Remaining failures:** white or **blank** pages on a light-grey table with shadows or glare: paper and table have almost the same colour, so neither the edge nor the colour change is strong. Book spreads on light tables sometimes lose one page. A page filling the whole photo has no background to separate from, so a ruled or printed line can still win (the notebook photo above; `iPhone13_0520` reaches IoU 0.88, just under 0.90). The manual corner adjustment in the app (Step 6) is the fallback.

### If the teacher asks…
| Request | What to change |
|---|---|
| "Use a 7×7 blur" | `BLUR_KSIZE = 7` in `config.py` (must be odd) |
| "Use fixed Canny thresholds 50 and 150" | in `edge_maps`, replace a map with `cv2.Canny(blurred, 50, 150)` |
| "Use a cross-shaped structuring element for closing" | in `close_edges`: `cv2.MORPH_RECT` → `cv2.MORPH_CROSS` |
| "Make the closing stronger" | `CLOSE_KSIZE = 11` |
| "Accept smaller pages" | `MIN_PAGE_AREA = 0.05` |
| "Trust edges more than angles" | change `WEIGHT_EDGE / WEIGHT_AREA / WEIGHT_ANGLE` (keep the sum = 1) |
| "Turn off the Hough method" | in `detect_page`, delete the two `line_…` lines |
| "Show me the edges / mask" | `python3 scan.py detect <image> --debug`, then open `output/detect/debug/<name>/` |
| "Where is Otsu? Where is morphology? Where is Hough?" | `gradient_canny` + `paper_mask`; `close_edges` + `paper_mask`; `merged_lines` |
| "Run the comparison" | `python3 eval/eval_detection.py data/synthetic_test` |
| "Turn off the paper/background check" | in `side_evidence`, drop the `* side_separation(...)` factor |
| "Allow soft (shadow) edges again" | `EDGE_SHARPNESS = 0` in `config.py` |
| "Don't merge open books" | in `detect_page`, replace `facing_page(best, everything, cues) or best` with `best` |
| "Turn off the whole-page rule" | in `detect_page`, delete the line `best = whole_page(best, everything, cues) or best` |
| "Use only the longest Hough lines, as before" | `EVIDENCE_LINES = 0` in `config.py` |
| "Don't use the photo's borders as page sides" | in `candidates_from_lines`, use `quads_from_lines(lines, shape)` |
| "Why does the receipt work now?" | its table box has paper outside it (`side_separation` ≈ 0), so the paper-mask outline of the whole receipt wins |

### Likely viva questions
1. *Why three methods instead of one?* Each fails in different situations. Edges fail on low contrast, paper colour fails on white desks, contours fail when objects touch the page. The score picks whichever succeeded, so the system is robust and the decision is explainable.
2. *Why blur before Canny?* Derivatives amplify noise. Smoothing first suppresses noise and paper texture.
3. *Why is your Canny threshold better than the median rule?* Canny thresholds compare *gradient* values. Otsu on the gradient histogram adapts to the real edge strength; the median rule uses brightness, which is unrelated. Evidence: 70% → 87%.
4. *What does closing do here?* It connects broken page edges (dilation fills gaps, erosion restores thickness), so the page outline becomes one closed contour.
5. *Why convex hull before approxPolyDP?* A page is convex. The hull removes dents from shadows or fingers, so the polygon simplifies cleanly to 4 points.
6. *How does Hough find a line?* Every edge pixel votes in (ρ, θ) space; collinear pixels vote for the same cell, so peaks are lines.
7. *How do you get the corner from two lines?* Cross product of the two homogeneous lines, then divide by the last coordinate.
8. *What happens if no page is found?* The confidence is below 0.45, so `found=False`. The full image is used and a warning is reported. No crash.
9. *Why does your detector run at 900 px?* Speed: about 0.25 s per synthetic photo and 0.6 s per real phone photo (most of it is scoring ~1000–2000 line quads; each measured side is cached, because many quads share it). Corners are scaled back, so output quality is unaffected.
10. *How did you evaluate?* Synthetic photos with known corners, using IoU and corner error, against the classic baseline, on a **held-out** set to show it isn't overfitted.
11. *How do you avoid cropping a table or box inside the page?* A page edge has paper inside and background outside; a table border has paper on both sides. We compare colours 8 px each side of every candidate side.
12. *How do you tell a shadow edge from the page edge?* A shadow's edge is a slow ramp (penumbra), a paper edge is a sharp step: the colour change 2 px from the side must already be ≥ 40% of the change at 8 px.
13. *Why not simply keep more Hough lines for a blanket background?* The number of quads grows roughly with the 4th power of the number of lines: 20 lines took ~5 s per photo. Instead we add the 6 segments that look most like a page edge.
14. *How do you handle a page that runs off the photo?* The photo's borders are offered as lines, but such a side must have paper inside it, real edges meeting it, and desk visible beyond the page's other sides; otherwise any printed band plus the border would look like a page.
15. *How did you check you didn't overfit to your own photos?* A second generated set (`hard_test`, different seed) was evaluated once, at the end: 52.5% → 92.5%.

### Try it yourself (practice for live code changes)
1. Set `CLOSE_KSIZE = 1` in `config.py`, which effectively removes closing. Run `python3 eval/eval_detection.py data/synthetic_test`. How much does success drop? Set it back to 7.
2. Run `python3 scan.py detect data/synthetic_test/syn_012.jpg --debug --out output/try2` and open `output/try2/debug/syn_012/`. Explain each picture out loud, in order.
3. In `edge_support`, change `0.5 * np.mean(sides) + 0.5 * min(sides)` to `np.mean(sides)` and re-run the evaluation. You'll see why the minimum matters.
4. Set `EVIDENCE_LINES = 0` and run `python3 eval/eval_detection.py data/hard_tune`. How many pages on patterned backgrounds are lost? Set it back to 6.

---

## Step 3: Geometric correction (perspective, orientation, deskew)

### What it does
Turns the detected tilted quadrilateral into a **flat, upright, straight page**:

```
photo + 4 corners ─► perspective warp (homography) ─► rotate 0/90/180/270 ─► remove small skew ─► straight page
                       size from side lengths,         sideways? profile test   projection-profile
                       snapped to A4 / Letter          upside-down? ascenders   angle search
                                                       + left-margin alignment
```

### Where in the code
| Job | Function |
|---|---|
| Whole stage | `pipeline.correct_geometry` (called by `pipeline.scan_image`) |
| Output width/height from the corners | `geometry.output_size`, `geometry.side_lengths` |
| Snap to A4 / Letter | `geometry.snap_to_paper` |
| Homography + warp | `geometry.warp_page` |
| 90° / 180° turns | `geometry.rotate_quarter` |
| Small-angle rotation | `geometry.rotate_small` |
| Text pixels (ink) mask | `orient.ink_mask` (adaptive threshold) |
| Is the text sideways? | `orient.is_sideways` |
| Is the page upside-down? | `orient.updown_score` = `ascender_score` + `alignment_score` |
| Text lines from the profile | `orient.text_line_bands` |
| Orientation decision (+ Tesseract fallback) | `orient.detect_orientation`, `orient.orientation_own`, `orient.orientation_osd` |
| Skew angle (ours) | `orient.estimate_skew` → `search_angle` → `profile_sharpness` |
| Skew baseline | `orient.estimate_skew_min_area_rect` |

### Concepts and maths

**1. Homography (perspective transform).** A flat page photographed from an angle is related to the flat page by a 3×3 matrix H (8 unknowns, since H is defined up to scale):
$$\begin{bmatrix}x'\\y'\\w\end{bmatrix} = H\begin{bmatrix}x\\y\\1\end{bmatrix},\qquad (x_{out}, y_{out}) = (x'/w,\ y'/w)$$
Each corner pair gives 2 equations, so **4 corners → 8 equations → H is solved exactly** (`cv2.getPerspectiveTransform`). It's the same homogeneous-coordinate idea as the translation and scaling you did by hand, but with a 3rd row that is no longer [0 0 1]. That row is what makes far things look smaller.

**2. Inverse mapping + interpolation.** `warpPerspective` loops over **output** pixels and uses H⁻¹ to find where each came from (no holes, like your scaling code). The source position is fractional, so we use **bicubic interpolation** (`INTER_CUBIC`, 4×4 neighbourhood), which is sharper for text than bilinear.

**3. Output size.** Width = max(top, bottom) side; height = max(left, right) side. **Why max?** Perspective makes the far side shorter, so the longer side is closer to the true length.
**Paper snapping:** if long/short is within 6% of A4 (√2 = 1.414) or Letter (1.294), use the exact ratio. Measured: exact aspect on 40% of pages vs 5% without snapping.

**4. Ink mask with an adaptive threshold** (`ink_mask`). Each pixel is compared with the Gaussian-weighted mean of its 31×31 neighbourhood minus C = 15:
$T(x,y) = \text{mean}_{31\times31}(x,y) - C$
A pixel is ink if it's darker than T. This is local, so it works even with shadows (a global threshold would fail).

**5. Horizontal projection profile** = ink count per row, $P(y) = \sum_x \text{ink}(x,y)$.
- Straight text lines → profile alternates **high (line) / zero (gap)** → **high variance**.
- Tilted text → lines smear across rows → profile flat → **low variance**.

**6. Deskew by profile search** (`estimate_skew`): rotate the mask by every angle in ±15° (step 1°), keep the angle with the **largest profile variance**, then refine ±1° around it (step 0.1°). This is coarse-to-fine search: 31 + 21 rotations instead of 301.
Baseline (`minAreaRect`): fit the smallest rotated rectangle around all ink. It fails because the text **block's** outline isn't the same as the **line** direction (ragged line ends, headings). Measured: 0.03° error vs 4.07°.

**7. Sideways test** (`is_sideways`): compare the variance of the row profile with that of the column profile (`mask.T`). Sideways text gives striped **columns**, so the column profile is sharper → rotate 90°. Measured: 0 mistakes on 400 tests.

**8. Upside-down test**: two independent cues added together:
- **Ascender score:** in each text line, find the core band (rows ≥ 50% of the line's peak). Ink **above** the core comes from ascenders/capitals (b, d, h, k, l, t, A–Z); ink **below** comes from descenders (g, p, q, y). English has more ascenders, so upright pages have above > below. Upside down, this flips.
- **Alignment score:** most text is left-aligned with a ragged right edge, so the line **start** positions vary less than the line **end** positions. Upside down, this flips.
- Accuracy: ascenders alone 87%, alignment alone 97%, **both together 99%**, because each one covers the other's weak cases.

**9. Tesseract OSD as a second opinion.** A pretrained model (disclosed). It's only asked when our own score is near 0 (no clear evidence), and its answer is used only if its confidence is ≥ 2. Measured alone: 81.7% (60 tests), ~0.9–1.3 s per page. Ours: 97.5%, ~20–30 ms.

### Results (held-out synthetic set: 40 pages × 4 rotations = 160 orientation tests)
| Task | Ours | Baseline / alternative |
|---|---|---|
| Orientation (0/90/180/270) | **97.5%**, 20–30 ms | Tesseract OSD: 81.7%, ~1 s |
| Skew error (random ±10°) | **0.03° mean, 100% within 0.5°** | minAreaRect: 4.07° mean, 35% within 0.5° |
| Exact page aspect (<0.5% error) | **40%** with paper snap | 5% from side lengths only |

**Why the aspect ratio can't be fully recovered:** a homography exists between *any* two convex quadrilaterals, so 4 corners alone are consistent with a rectangle of **any** aspect ratio. The true ratio needs extra information, such as the camera focal length (Zhang & He's method) or a known paper size (our snapping).

**Honest limitation:** the mean aspect error stays about 6.5%. Side lengths can't fully undo strong perspective, and a page snapped to the wrong standard is ~9% off. A full fix needs the camera's focal length (Zhang & He's rectangle-aspect method), which is listed as future work.

### If the teacher asks…
| Request | What to change |
|---|---|
| "Use bilinear interpolation" | `geometry.warp_page`: `cv2.INTER_CUBIC` → `cv2.INTER_LINEAR` |
| "Don't snap to paper sizes" | `warp_page(image, corners, snap=False)` in `pipeline.correct_geometry` |
| "Add Legal paper" | add `"Legal": 14 / 8.5` to `PAPER_RATIOS` |
| "Search skew up to 30°" | `SKEW_RANGE = 30` |
| "Finer skew steps" | `SKEW_FINE_STEP = 0.05` |
| "Turn off Tesseract" | `python3 scan.py scan <in> --no-osd` |
| "Show the warp matrix" | `warp_page` returns `homography`; print it |
| "Where is the homography?" | `geometry.warp_page` → `cv2.getPerspectiveTransform` |
| "Use a global (Otsu) threshold for the ink mask" | in `ink_mask`: `cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]`. Watch it fail on shadowed pages |

### Likely viva questions
1. *How many points do you need for a homography, and why?* 4. H has 9 entries but scale doesn't matter → 8 unknowns; each point gives 2 equations.
2. *Difference between affine and perspective?* Affine (6 DOF) keeps parallel lines parallel; its last row is [0 0 1]. Perspective (8 DOF) does not, so a rectangle can become any quadrilateral.
3. *Why inverse mapping?* Forward mapping leaves holes; inverse mapping gives every output pixel exactly one value (interpolated).
4. *How do you estimate skew?* Rotate the ink mask over candidate angles and maximise the variance of the row projection profile, coarse then fine.
5. *Why not Hough or minAreaRect for skew?* minAreaRect follows the text block's outline, not the lines; it was 4° off on average in our test.
6. *How do you know a page is upside down?* Ascender/descender balance plus left-margin alignment, both measured from projection profiles.
7. *What if the page has no text (a diagram)?* `has_text` fails (ink < 0.3%), so orientation and skew are skipped rather than guessed.
8. *Why adaptive and not global thresholding for the ink?* Shadows change the background brightness across the page; a local mean follows them.

### Try it yourself
1. `python3 scan.py scan data/synthetic_test/syn_035.jpg --debug --out output/try3`, then open `output/try3/debug/syn_035/` and explain `6_warped` → `7_upright` → `8_deskewed`.
2. Set `SKEW_COARSE_STEP = 5.0` and run `python3 eval/eval_geometry.py data/synthetic_test --osd-pages 0`. Does the skew error change? Why does the fine search save it? Set it back to 1.0.
3. In `orient.updown_score`, return only `ascender_score(mask, bands)` and re-run the evaluation. You'll see the orientation accuracy drop, which proves why two cues are used.

---

## Step 4: Enhancement and scan modes

### What it does
Makes the flattened page look like a real scan: **white paper, dark sharp text, no shadows**, in three output modes.

```
colour mode:  bilateral denoise ─► shadow removal (÷ background, per channel) ─► contrast stretch ─► unsharp mask
gray mode:    to gray ─► bilateral denoise ─► shadow removal ─► contrast stretch ─► unsharp mask
B&W mode:     to gray ─► bilateral denoise ─► shadow removal ─► Sauvola threshold ─► remove specks
```

### Where in the code (`scanner/enhance.py`)
| Job | Function |
|---|---|
| Choose the mode | `enhance(page, mode)` → `enhance_color` / `enhance_gray` / `enhance_bw` |
| Background (illumination) estimate | `estimate_background` (grayscale **closing** + median blur) |
| Shadow removal | `remove_shadows` → `divide_by_background` |
| Noise reduction | `denoise` (bilateral filter) |
| Contrast | `stretch_contrast` (look-up table) |
| Sharpening | `unsharp_mask` |
| Black & white | `binarize_sauvola` |
| Remove dust specks | `remove_specks` (connected components) |
| Trim desk slivers at the page edge | `geometry.trim_border` |

### Concepts and maths

**1. Image formation model: why division removes shadows.** A photographed pixel is roughly
$I(x,y) = R(x,y)\cdot L(x,y)$
R is the reflectance (paper white ≈ 1, ink ≈ 0.1); L is the illumination (lower in a shadow). If we can estimate L, then $R = I / L$ is **free of shadows**. On paper, L is just "how bright the paper is here", which is the **background**.

**2. Background estimation by grayscale closing** (`estimate_background`). Closing = **dilation (max filter) then erosion (min filter)**:
- Dilation spreads the bright paper over dark letters thinner than the kernel, so **the text disappears**.
- Erosion shrinks the result back, so **shadow boundaries stay in place**.
- The kernel is 3% of the page width (`BG_KERNEL_FRACTION`), which must be **wider than any letter stroke**.
- A median blur then smooths the blocky shapes left by the elliptical kernel.
- It's computed at 800 px and upscaled with bilinear interpolation, because illumination changes slowly, so a small copy is enough (and 10× faster).

This is Lecture 07's closing ("fills small dark details") used on grayscale.

**3. Division** (`divide_by_background`): $\text{out} = \dfrac{I}{B+1}\cdot 255$. The paper becomes ≈ 255 everywhere, whether it was in light or shadow; ink stays dark. In colour mode each B, G, R channel is divided separately, which also **white-balances** the paper (yellowish lamp light → white).

**4. Bilateral filter** (`denoise`): a weighted average where the weight depends on **distance and on intensity difference**:
$w = \exp\!\left(-\frac{\|p-q\|^2}{2\sigma_s^2}\right)\exp\!\left(-\frac{(I_p-I_q)^2}{2\sigma_r^2}\right)$
Pixels across an edge (big intensity difference) get almost no weight, so **noise is smoothed but letter edges stay sharp**. It's done *before* division, because dividing a dark shadow by a small background amplifies its noise.
- **Chosen by measurement:** bilateral 4 ms (B&W F1 0.702) vs non-local means 411 ms (0.692) vs median 1 ms (0.685) vs none (0.694).

**5. Contrast stretch** (`stretch_contrast`): a linear mapping through a look-up table:
$\text{out} = \text{clip}\!\left(\frac{I - b}{w - b}\cdot 255\right)$
with b = darkest 1% (→ black) and w = 235 (→ paper becomes pure white, removing faint background noise). It's a point operation, like the intensity transformations in Lecture 03.

**6. Unsharp mask** (`unsharp_mask`): $\text{sharp} = I + a\,(I - G_\sigma * I)$. The blurred copy holds the low frequencies, so $I - \text{blur}$ is the **detail (high-pass) layer**; adding it back boosts edges. σ = 1, a = 0.8. (Lecture 06, spatial filtering.)

**7. Sauvola thresholding** (`binarize_sauvola`): a **local** threshold for every pixel from its window's mean m and standard deviation s:
$T = m\left[1 + k\left(\frac{s}{R} - 1\right)\right],\quad R = 128,\ k = 0.2$
- In plain background (s small) T drops below m, so faint noise stays white.
- Near text (s large) T ≈ m, so strokes are captured.
- The window is 2% of the page side, so it scales with resolution.
Compare **Otsu**, which uses one global threshold for the whole page and fails under shadows (F1 0.40).

**8. Speck removal** (`remove_specks`): label the 8-connected ink blobs (**connected-component labelling**, Lecture 05/07) and delete blobs smaller than 2×10⁻⁶ of the page area (at least 3 px), so full stops and i-dots survive.

### Results
Held-out synthetic set (40 pages). The reference is the clean original page with white paper. OCR similarity = how close Tesseract's text from our output is to its text from the clean page (printed pages only).

| Method | SSIM ↑ | PSNR ↑ | Ink F1 ↑ | OCR similarity ↑ | Time |
|---|---|---|---|---|---|
| Raw photo (no enhancement) | 0.823 | 14.7 | – | 41.8% | – |
| CLAHE (baseline) | 0.718 | 13.4 | – | 42.4% | 3 ms |
| Ours gray **without** shadow removal (ablation) | 0.823 | 13.7 | – | – | 18 ms |
| **Ours gray** | **0.933** | **20.3** | – | **64.0%** | 65 ms |
| Global Otsu B&W (baseline) | 0.688 | 9.3 | 0.438 | 36.4% | 2 ms |
| Adaptive-mean B&W (OpenCV baseline) | 0.830 | 12.6 | 0.595 | 41.4% | 5 ms |
| Ours B&W with Otsu instead of Sauvola (ablation) | 0.866 | 14.2 | 0.662 | – | 50 ms |
| Ours B&W **without** denoise (ablation) | 0.876 | 15.1 | 0.682 | – | 135 ms |
| **Ours B&W** | **0.875** | **15.5** | **0.685** | **48.6%** | 130 ms |

What the numbers show:
- **Readability:** our gray mode raises OCR similarity from 41.8% to **64.0%** (+22 points). CLAHE barely helps (42.4%): it boosts contrast but keeps the shadows.
- **The ablation proves shadow removal matters:** without it SSIM stays at 0.823 (same as raw); with it, 0.933.
- **Sauvola beats Otsu** even after shadow removal (F1 0.685 vs 0.662).
- **Denoising barely changes B&W F1** (0.682 → 0.685); it's kept because it's cheap (bilateral, ~4 ms) and helps the gray/colour modes.
- **Honest finding:** B&W reads worse in OCR (48.6%) than gray (64.0%). Thresholding throws away the anti-aliased grey edge pixels that Tesseract uses on small, low-resolution text. B&W is still the cleanest for printing and smallest in file size. For OCR, recommend gray mode.

Tuning-set decision that led here: non-local-means denoise (411 ms) was replaced by the bilateral filter (4 ms) after it gave equal or better results.

### If the teacher asks…
| Request | What to change |
|---|---|
| "Make the shadow removal use a bigger kernel" | `BG_KERNEL_FRACTION = 0.05` |
| "Use a rectangular structuring element" | `estimate_background`: `cv2.MORPH_ELLIPSE` → `cv2.MORPH_RECT` |
| "Use Otsu instead of Sauvola" | in `enhance_bw`: `cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]` |
| "Use a median filter for noise" | `denoise`: `return cv2.medianBlur(image, 3)` |
| "Sharpen more" | `SHARPEN_AMOUNT = 1.5` |
| "Don't whiten the paper so strongly" | `WHITE_POINT = 250` |
| "Show me the background image" | `cv2.imwrite("bg.png", estimate_background(gray))` |
| "Output grayscale" | `python3 scan.py scan <in> --mode gray` |
| "Remove bigger dust" | `SPECK_AREA_FRACTION = 1e-5` |

### Likely viva questions
1. *How do you remove shadows?* Estimate the paper brightness with a large grayscale closing (removes text), then divide the image by it. The reflectance model I = R·L explains why division works.
2. *Why closing and not opening?* Text is **dark** on bright paper. Closing removes dark details smaller than the kernel; opening would remove bright details.
3. *How big must the kernel be?* Wider than the thickest letter stroke (otherwise text leaks into the background and gets faded), but small enough to follow shadow edges. We use 3% of the page width.
4. *Why bilateral and not Gaussian blur?* Gaussian blurs letter edges too; bilateral ignores neighbours with very different intensity, so it preserves edges.
5. *Why Sauvola over Otsu?* Otsu picks one global threshold; uneven lighting breaks it. Sauvola adapts per pixel using the local mean and standard deviation.
6. *Why denoise before shadow removal?* Division multiplies dark (shadowed) pixels by a large gain, amplifying any noise there.
7. *What is the unsharp mask doing in frequency terms?* Adding a scaled high-pass (I − low-pass) to the image boosts high frequencies, i.e. edges.
8. *How did you prove the enhancement helps?* Against the clean originals: SSIM/PSNR (image similarity), ink F1 (B&W accuracy) and OCR text similarity (readability), against CLAHE, global Otsu and adaptive-mean baselines, plus ablations.

### Try it yourself
1. `python3 scan.py scan data/synthetic_test/syn_007.jpg --mode gray --debug --out output/try4`, then compare `8_deskewed` with `9_enhanced_gray`. The diagonal shadow is gone.
2. Set `BG_KERNEL_FRACTION = 0.005` (smaller than a letter) and scan the same page. The text fades because closing now treats letters as "background". Set it back to 0.03.
3. Run `python3 eval/eval_enhance.py data/synthetic_test --no-ocr` and read the ablation rows: "ours w/o shadow removal" shows how much that one step contributes.

---

## Step 5: Export, batch processing and the run report

### What it does
Processes a whole folder **in parallel**, saves every page image, combines the pages **in file-name order** into one PDF (optionally **searchable**), and writes a **report** of every input: OK, warning, or failed with a reason.

```bash
python3 scan.py scan data/synthetic_test --mode gray --pdf scans.pdf               # images + PDF + report
python3 scan.py scan data/synthetic_test --mode bw --pdf scans_bw.pdf              # tiny 1-bit PDF
python3 scan.py scan data/synthetic_test --mode gray --pdf ocr.pdf --searchable    # PDF you can search / copy text from
python3 scan.py scan data/synthetic_test --workers 1                               # no parallelism (for comparison)
```
Outputs: `output/scan/<name>_<mode>.jpg|png`, `output/scan/<NAME>.pdf`, `output/scan/report.csv` + `report.json`.

### Where in the code
| Job | Function |
|---|---|
| Run a folder in parallel, keeping page order | `batch.run_batch` (`ProcessPoolExecutor.map`) |
| Scan one file and catch every error | `batch.process_file` |
| Collect saved pages into a PDF | `batch.build_pdf` → `export.write_pdf` |
| PDF page size (A4 / Letter / proportional) | `export.page_size_points` |
| JPEG for colour/gray, 1-bit PNG for B&W | `export.encode_for_pdf`, `export.is_binary` |
| Invisible OCR text layer | `export.searchable_page` (Tesseract PDF renderer) |
| CSV/JSON report | `export.write_report` |
| Command-line options | `scan.py` → `run_scan`, `print_row` |

### Concepts
- **Page size in points.** PDF units are points (1/72 inch). A4 = 595 × 842 pt, Letter = 612 × 792 pt. If the page was snapped to a paper size, it gets that exact size; otherwise it gets A4 width and its own aspect ratio.
- **Compression choice per mode** (a DIP trade-off):
  - colour/gray → **JPEG (lossy, DCT-based)**, quality 90: good for continuous tones.
  - B&W → **1-bit PNG (lossless)**: a binary image needs only 1 bit per pixel instead of 8 (or 24 for colour), and JPEG would add ringing artefacts around sharp black/white edges.
  - Measured: 40 pages = **0.6 MB in B&W** vs 5.9 MB in gray.
- **Searchable PDF.** Tesseract finds the words and their positions and writes them as **invisible text** exactly on top of the image. The page looks the same but supports Ctrl+F and copy-paste. The page DPI is set to `pixels / (paper width in inches)` so the page has the real paper size.
- **Parallel processing.** Each page is independent, so pages are spread over CPU cores with separate **processes**. Python threads would be limited by the GIL. Inside each worker, OpenCV and Tesseract are limited to 1 thread so they don't fight over cores. `map` returns results in input order, so page order is preserved. Measured: 40 pages in **5.1 s with 8 workers vs 15.2 s with 1** (3× faster).
- **Unique output names.** `page.jpg` and `page.png` would both become `page_color.jpg`, the second would overwrite the first, and the duplicate check would then drop the "copy" from the PDF: a page silently lost. `io_utils.unique_stems` gives clashing names their extension (`page_jpg_color.jpg`, `page_png_color.jpg`) and, if still needed, a number. Names that don't clash are unchanged. (Found in the project audit and fixed.)
- **Robustness.** Each file runs inside its own try/except. A corrupt file becomes a `failed` row with the reason, and the rest of the batch continues. Originals are never overwritten (the `protected` check in `save_image`).

### Tested behaviour
| Test | Result |
|---|---|
| 40 pages, gray, PDF | 40-page PDF, 5.9 MB, report with 40 OK + 1 unsupported file (`labels.json`) |
| 40 pages, B&W, PDF | 0.6 MB |
| Searchable PDF (3 pages) | `search_for("scanner")` finds the word on every page; the plain PDF has no text |
| Folder of 6 broken files + 1 good | 1 scanned, 6 failed with reasons, 1-page PDF, exit code 0 (no crash) |
| 1 vs 8 workers | 15.2 s vs 5.1 s |
| `page.jpg` + `page.png` (two different pages) | before the fix: one output, 1-page PDF; after: `page_jpg_color.jpg` + `page_png_color.jpg`, 2-page PDF (serial and parallel) |

### If the teacher asks…
| Request | What to change |
|---|---|
| "Higher PDF quality" | `PDF_JPEG_QUALITY = 98` in `config.py` |
| "Save pages as PNG" | `batch.output_path`: always use `".png"` |
| "Make every PDF page A4" | `export.page_size_points`: `return config.PAPER_POINTS["A4"]` |
| "Use only 2 CPU cores" | `python3 scan.py scan <in> --workers 2` |
| "Two files with the same name?" | `io_utils.unique_stems`, called in `batch.run_batch` and `scan.run_detect` |
| "Where are failures recorded?" | `batch.process_file` (the `except` blocks) → `report.csv` |
| "Change the page order" | the order comes from `io_utils.collect_inputs` (natural sort by file name); rename files or sort differently there |

### Likely viva questions
1. *Why is the B&W PDF so much smaller?* 1 bit per pixel vs 8 or 24, and lossless run-length-friendly compression of large white areas.
2. *Why not JPEG for B&W?* JPEG's DCT blocks create ringing/blocking noise around sharp text edges; for two-level images, lossless compression is both smaller and cleaner.
3. *How is page order guaranteed with parallel processing?* `ProcessPoolExecutor.map` returns results in the order of the inputs, whichever finishes first.
4. *How does the searchable PDF work?* OCR text is placed invisibly over the image at the detected word positions.
5. *What happens if one file in the folder is corrupt?* It's caught, written to the report as failed with the reason, and the batch continues.
6. *What if two inputs have the same name, like scan.jpg and scan.png?* They get different output names (`scan_jpg_…`, `scan_png_…`), so neither overwrites the other.

### Try it yourself
1. `python3 scan.py scan data/synthetic_test --mode bw --pdf test.pdf --out output/try5`, then open `output/try5/test.pdf` and `output/try5/report.csv`.
2. Make a searchable PDF and use Ctrl+F in your PDF viewer to find a word.
3. Time `--workers 1` vs the default and explain the speed-up.

---

## Step 6: Desktop app with manual corner adjustment

### Start it
```bash
python3 app.py                         # empty window, then use "Add photos" or "Add folder"
python3 app.py data/synthetic_test     # opens straight away with a folder loaded (good for the demo)
```

### What the window does
```
┌ Intelligent Document Scanner                                        [Add photos] [Add folder] ┐
├───────────────┬───────────────────────────┬───────────────────────────┬───────────────────────┤
│ Pages (3)     │ Photo                     │ Scan                      │ Adjust this page      │
│ ▌picture      │  ● green = automatic      │  the finished page        │  7 sliders            │
│ ▌Page 1       │  ● orange = moved by you  │                           │  ☑ Remove glare       │
│  picture      │  ● red = page not found   │                           │  [Reset][Apply to all]│
│  Page 2       │  [Find corners]           │  [⟲ Turn left]            │ Export all pages      │
│               │  [Use whole photo]        │  [⟳ Turn right]           │  □ Searchable text    │
│ [Up][Down]    ├───────────────────────────┴───────────────────────────┤  [Export PDF]         │
│ [Remove]      │ filter strip: the current page shown in all 8 filters │  [Save as images]     │
├───────────────┴───────────────────────────────────────────────────────┴───────────────────────┤
│ status: page1.jpg | detected by lines (0.96) | paper A4 | auto-rotated 90° (own) | skew +0.3°  │
```
- **Loading view:** while photos are scanned, the current photo is shown under a moving light with a progress bar, the photo number, the current step and a **Cancel** button. Exports use the same view.
- **Page notes:** red text = something to check (page not found, orientation uncertain, duplicate), "edited" = corners moved by hand.
- **Mode switch** re-runs only the enhancement (fast). **Dragging a corner** re-runs geometry + enhancement for that page.
- **Find corners** restores the detector's corners; **Use whole photo** uses the full image (for pages filling the frame).
- **Turn left / Turn right** override the automatic orientation if it's ever wrong.
- **Up / Down** reorder pages; the PDF follows this order.

### Where in the code
| Job | Function |
|---|---|
| Load files, scan them, report skipped ones | `app.ScannerApp.load_paths` → `session.open_page` + `session.process` |
| Keep the window responsive | `run_async` (background thread + `after()` polling) |
| Progress bar | `session.open_pages` calls `progress(fraction, step, image)` → `app.report` stores it → `widgets.LoadingView.render` draws it |
| Photo ↔ screen coordinates | `to_view`, `to_image` (scale + offset) |
| Pick up / move / drop a corner | `on_press`, `on_drag`, `on_release` |
| Magnifier while dragging | `draw_loupe` |
| Page state (no GUI) | `scanner/session.py` → `Page` dataclass |
| Re-run geometry for new corners | `session.process` |
| Change mode only | `session.restyle` |
| Rotate 90° by hand | `session.rotate` |
| Export | `session.export_pdf`, `session.save_pages` |

### Concepts to explain
- **Separation of logic and interface.** `session.py` contains all page logic and calls the same pipeline as the command line; `app.py` only draws and handles mouse/keyboard. The same results come from both, and the logic can be tested without a window.
- **Coordinate mapping.** The photo is shown scaled by s and shifted by (ox, oy) to fit the canvas:
  screen = image · s + offset, image = (screen − offset) / s. Corners are stored in **full-resolution photo pixels**, so dragging on a small preview still gives a precise full-quality warp.
- **Nearest-corner picking.** On mouse press, compute the distance to all 4 handles and pick the closest within 28 px.
- **Magnifier (loupe).** Crops a small region of the *original* photo around the cursor, enlarges it 4× with **nearest-neighbour interpolation** (shows the real pixels without blurring) and draws a red crosshair. It's placed on the side away from the cursor so it never covers the point being placed.
- **Why a background thread?** Tkinter can only redraw when its event loop runs. A 1–2 s scan on the main thread would freeze the window; running it on a worker thread and checking every 33 ms with `after()` keeps the UI alive.
- **How does the progress bar know the percentage?** It shows real work, not a timer: progress = (photos finished + fraction of the current photo) / total photos. Inside one photo the steps count as reading 0%, finding edges 10%, straightening 50%, cleaning 80%. These weights are estimates. The worker only stores the numbers; the window reads them, because Tkinter is not thread-safe.
- **Mode change is cheap** because `Page.straight` (the geometry-corrected page) is cached; only `enhance()` runs again.
- **Originals are never modified**: export uses `save_image(..., protected=[originals])`.

### Tested (automated, with screenshots)
| Action | Result |
|---|---|
| Load 3 photos + `labels.json` | 3 pages; warning dialog "labels.json: unsupported format" |
| Drag top-left corner | corner moved (343,196) → (454,279), outline turned orange, magnifier shown, page re-scanned |
| Switch to B&W | preview updated, result is binary |
| Rotate right on page 3 | user turns = 1, preview rotated |
| ▲ Up on page 3 | order became 007, 035, 012 |
| Export | 3-page PDF written |

### If the teacher asks…
| Request | What to change |
|---|---|
| "Make the corner handles bigger" | `HANDLE_RADIUS = 14` in `app.py` |
| "Stronger magnifier" | `LOUPE_ZOOM = 6` |
| "Default to black & white" | `self.mode = tk.StringVar(value="bw")` in `ScannerApp.__init__` |
| "Change the app's colours" | the theme constants at the top of `widgets.py` (`BED`, `CASE`, `LAMP`, …) |
| "Change handle colours" | `COLOR_AUTO`, `COLOR_MANUAL`, `COLOR_MISSING` |
| "Where does a drag become a new scan?" | `on_release` → `session.set_corners` → `reprocess` |
| "Show me the corner coordinates" | `print(self.page().corners)` inside `on_release` |

### Live demo script (about 2 minutes)
1. `python3 app.py` → **Add folder** → choose a folder of your photos (include one non-image file to show error reporting).
2. Click through pages: point out the status bar (method, confidence, paper, rotation, skew).
3. Pick a page where the corners are slightly off (e.g. `syn_018`), **drag a corner** and show the magnifier and the orange outline.
4. Switch **Colour → Grayscale → B&W** on a shadowed page: the shadow disappears.
5. Use **Turn right** on a page and **Up/Down** to reorder.
6. Tick **Searchable text (OCR)**, click **Export PDF**, open the PDF and use Ctrl+F to find a word.

### Try it yourself
1. Run `python3 app.py data/synthetic_test` and drag corners on a few pages; notice that the preview updates after you release.
2. Change `LOUPE_ZOOM` to 8, restart, and drag again.
3. Open `scanner/session.py` and follow what happens on a corner drag: `set_corners` → `process` → `correct_geometry` → `enhance`.

---

## Step 7: Quality checks and extras (blur, blank, duplicates, two-page split, glare)

### What it does
After geometry correction every page is checked automatically:

| Check | What the user sees | Action |
|---|---|---|
| **Blur** | "photo looks blurry (sharpness 0.11), consider retaking" | warning |
| **Blank page** | "[blank]" in the app, `blank=True` in the report | left out of the PDF (`--keep-blank` keeps it) |
| **Duplicate page** | "[same as 3]" in the app, `duplicate_of` in the report | left out of the PDF (`--keep-duplicates` keeps it) |
| **Open book (two pages)** | "(left)" / "(right)" pages | split into two pages at the fold (`--no-split` turns it off) |
| **Glare** | "glare covers 2.5% of the page" | warning (text under a saturated highlight can't be recovered, so the honest action is to ask for a retake) |

```bash
python3 scan.py scan data/extras_test --mode gray --pdf book.pdf
python3 eval/eval_extras.py data/extras_test data/synthetic_test
```

### Where in the code (`scanner/quality.py`)
| Job | Function |
|---|---|
| All checks for one page | `pipeline.assess_quality` |
| Blur score | `sharpness_score` |
| Blank page | `is_blank` → `character_count` |
| Duplicate fingerprint (4 rotations) | `signatures` → `perceptual_hash` + `coarse_signature` |
| Compare fingerprints | `same_page`, `match_signatures`, `find_duplicates` |
| Find the book's fold | `find_gutter` |
| Cut the spread | `split_spread` |
| Spread orientation fix | `pipeline.correct_geometry` (judges each half with `orient.upright_evidence`) |
| Glare | `glare_fraction` |
| Warning texts | `page_warnings` |

### Concepts and maths

**1. Blur: Laplacian-to-gradient ratio** (`sharpness_score`)
- The **gradient** |∇I| (1st derivative, Sobel) measures *how much* the brightness changes; the **Laplacian** ∇²I (2nd derivative) measures *how suddenly*.
- For an edge blurred by a Gaussian of width σ, the 1st derivative falls like 1/σ and the 2nd like 1/σ², so their ratio falls like **1/σ**. A low ratio means a wide, soft edge, i.e. blur.
- Only the strongest 5% of gradients are used (text edges), inside the page (eroded so the page outline doesn't count).
- **Why not the popular "variance of Laplacian"?** It also grows with contrast, noise and amount of text. Dividing by the gradient cancels contrast. Both separated blur perfectly on our data, but the ratio is the more principled choice.
- The photo is first resized to 1600 px so the score doesn't depend on megapixels. Threshold 0.135, halfway between the sharpest blurry photo (0.114) and the blurriest sharp one (0.157).

**2. Blank page: count letter-sized blobs** (`character_count`)
- Adaptive-threshold ink mask → **connected-component labelling** → count blobs with area ≥ 4 px and height ≤ 5% of the page.
- A text page has hundreds of such blobs; a blank page has almost none.
- **First version** used "ink fraction < 0.2%" and missed 5 of 9 blank pages, all of which had a **pen lying on them**. The pen is one long blob, so the blob count ignores it: recall 44% → 100% on the tuning set.

**3. Duplicates: perceptual hash + correlation, rotation-invariant** (`signatures`, `same_page`)
- **Perceptual hash (pHash)**: shrink to 32×32 → **2-D DCT** (frequency domain, like JPEG) → keep the 8×8 lowest frequencies (the page's overall layout) → each bit = "is this coefficient above the median?". The result is a 64-bit fingerprint. Small changes (noise, lighting, JPEG) barely change low frequencies.
- **Hamming distance** = number of differing bits. ≤ 8 of 64 → candidate.
- **Coarse correlation**: 64×80 blurred copies, normalised cross-correlation ≥ 0.93 → confirmed.
- Both must hold, under **any of the 4 quarter turns** (catches a copy whose orientation was detected differently).
- Blank pages are skipped (all blank pages look alike).
- **Designed for precision:** a false duplicate would silently delete a real page, so the thresholds are strict. Result: 0 false duplicates on 2,400+ page pairs; it misses about half of hard duplicates. Fingerprints are computed **once per page** (all comparisons then take < 1 ms).
- **Tried and rejected:** ORB keypoints + RANSAC homography. Different synthetic pages share the same font and 30-word vocabulary, so they produced up to 170 consistent matches (as many as true duplicates), and it was 70× slower.

**4. Two-page split: gutter from the vertical projection profile** (`find_gutter`)
- Only pages 1.2–1.9× wider than tall are candidates (an open A4 book is about 1.41).
- **Vertical projection profile**: ink per column. The fold is a column in the middle band (38–62% of the width) with almost no ink (< 15% of a typical text column).
- **And** the paper there must be darker than its surroundings (the fold curves away from the light), measured on the background estimate from Step 4 (closing). Requiring both cues avoids cutting a single landscape page that just has a gap between columns.
- **A visible fold line** (found on a real book photo): a crisp fold is itself a dark line, so the ink detector saw it as ink and the search landed in the margin beside it. Fix: connected components at least half the page tall and on average ≤ 1% of the width thick (area ÷ height, so specks touching the line don't count) are treated as the fold. They are removed from the ink profile, and when one lies in the middle band **the cut is made at its centre**. With a 2% limit, big merged text blocks (~1.9% thick) were mistaken for folds, so 1% is used.
- **Clean cut:** `split_spread` drops 1.5% of the width on each side of the fold, so neither page keeps the dark fold strip.
- **Orientation fix for spreads:** each page of a book has its own left margin, so the up/down decision is made on each half and the evidence is added (`upright_evidence`). Before this fix one spread came out upside down; after it, 16/17 spreads are upright.

**5. Glare: compact local highlight** (`glare_fraction`)
- Glare pixels are **near-saturated** (V ≥ 250 in HSV), **colourless** (S ≤ 40) and **brighter than their surroundings** by ≥ 12 levels. Surroundings = a heavy Gaussian blur, computed on a 1/8-size copy for speed (300 ms → 110 ms).
- Kept only as **compact blobs** (0.2–10% of the page) that **don't touch the page border**: a lamp reflection is a spot, while bright light running off the edge is just uneven lighting. This raised precision from 45% to 61%.
- **Trade-off measured:** +12 → precision 61%, recall 94%; +20 → precision 70%, recall 78%. For a *warning*, missing real glare is worse than an extra warning, so +12 was kept.
- **Removal:** see Step 7b (`enhance.remove_glare`). The halo is corrected; inside a fully saturated spot the text is gone (all channels = 255), so it becomes plain paper and the warning stays: "retake the photo" is still the honest advice.

### Results (held-out: 80 photos, never used for tuning)
| Check | Cases | Precision | Recall | Accuracy |
|---|---|---|---|---|
| Blur | 18 | **100%** | **100%** | 100% |
| Two-page spread | 8 | **100%** | **100%** | 100% |
| Blank page | 7 | **100%** | 71% | 97.5% |
| Duplicate page | 13 | **100%** | 46% | 91.2% |
| Glare (warning) | 5 | 38.5% | **100%** | 90.0% |

Failure analysis:
- **Blank misses (2):** both are white pages on a light table where the page border wasn't found, so the "page" includes desk clutter, which is counted as content.
- **Duplicate misses:** copies photographed with different detection errors (different crops) correlate below 0.93. The threshold is deliberately strict.
- **Glare false alarms:** bright patches between shadows on the synthetic pages. They are harmless: the warning is extra, and glare removal leaves those pages unchanged (SSIM 0.930 → 0.930, see Step 7b).
- **"Duplicates matched to the wrong original: 2"**: both were matched to *another copy of the same page* (that copy was itself missed), so no different page was ever removed.

### If the teacher asks…
| Request | What to change |
|---|---|
| "Make blur detection stricter" | `BLUR_THRESHOLD = 0.16` |
| "Use variance of Laplacian instead" | `sharpness_score`: `return float(cv2.Laplacian(gray, cv2.CV_32F)[page].var())` and set the threshold ≈ 600 |
| "Keep blank pages in the PDF" | `python3 scan.py scan <in> --pdf x.pdf --keep-blank` |
| "Detect more duplicates" | lower `DUPLICATE_MIN_CORRELATION` (e.g. 0.88) / raise `HASH_MAX_DISTANCE`, knowing the risk of false matches |
| "Don't split books" | `--no-split` |
| "Show me the DCT" | `perceptual_hash`: `cv2.dct(small)` and the `[:8, :8]` slice |
| "Where is connected-component labelling used?" | `character_count`, `glare_fraction`, and `enhance.remove_specks` |

### Likely viva questions
1. *How do you measure blur?* Ratio of Laplacian to gradient on strong edges; it falls as 1/σ for a blurred edge and doesn't depend on contrast.
2. *What is a perceptual hash and why use the DCT?* Low DCT frequencies describe the overall layout and are stable under noise, lighting and compression, so similar images give similar bits.
3. *Why both a hash and a correlation?* The hash is a fast coarse filter; the correlation confirms. Requiring both keeps false matches at zero.
4. *How do you find the fold of a book?* A middle column with almost no ink (vertical projection profile) that is also darker (the background estimate from closing).
5. *Can you remove glare?* Yes, partly: see Step 7b. The glare bump is estimated and subtracted, which restores text in the halo; inside a fully saturated spot there is no information left, so it becomes plain paper and the warning stays.
6. *Why does blank detection count blobs instead of measuring ink?* A pen or fold adds ink but is one big blob; counting letter-sized blobs ignores it (recall 44% → 100%).

### Try it yourself
1. `python3 scan.py scan data/extras_test --mode gray --pdf book.pdf --out output/try7` and open `output/try7/report.csv`. Find the `blank`, `duplicate_of`, `part` and `sharpness` columns.
2. `python3 app.py data/extras_test` and look for the "left half/right half", "blank" and "same as N" notes.
3. Set `BLUR_THRESHOLD = 0.2` and run `python3 eval/eval_extras.py data/extras_test`. Watch the blur false positives appear. Set it back to 0.135.

---

## Step 7b: Filters, manual adjustments and glare removal

### What it does
- **8 filters** (CamScanner-style): Original, Auto Enhance, Magic Color, Clean Colour, Grayscale, Black & White, Lighten, Darken.
- **7 sliders** applied after the filter: brightness, contrast, exposure, gamma, saturation, sharpness, background whitening.
- **Glare removal**: glare spots found in Step 7 are now subtracted before enhancement.

```bash
python3 scan.py scan <in> --mode magic --pdf out.pdf
python3 scan.py scan <in> --mode color --gamma 1.4 --whiten 40 --sharpness 30
python3 scan.py scan <in> --no-glare-fix        # only warn about glare
python3 app.py                                  # filter strip, "Remove glare" tick box, "Adjust this page" panel
```

### Where in the code
| Job | Function |
|---|---|
| All filters | `enhance.enhance`, the `FILTERS` table |
| Auto Enhance | `enhance.enhance_auto` → `white_balance`, `auto_levels`, `power_law` |
| Magic Color | `enhance.enhance_magic` → `remove_shadows`, `stretch_contrast(…, 220)`, `scale_saturation` |
| Lighten / Darken | `enhance.enhance_lighten`, `enhance_darken` → `power_law` |
| Sliders | `adjust.apply_adjustments` → `tone_lut`, `whiten_background`, `scale_saturation`, `sharpen` |
| Slider ranges | `config.ADJUST_RANGES` (the CLI options and the app's sliders are both built from it) |
| Glare mask | `quality.glare_spots`, `glare_mask` |
| Glare removal | `enhance.remove_glare`, called by `pipeline.fix_glare` |
| App controls | `app.py`: `build_adjust_panel`, `widgets.Slider`, `widgets.FilterStrip`, `on_adjust`, `adjust_all`, `on_filter_pick`, `on_glare_toggle` |
| Export with sliders | `session.final_image` |

### Concepts and maths
**Point operations (Lecture 03, intensity transformations).** Brightness, contrast, exposure and gamma each map a gray level r to s = T(r) independently of the neighbours, so they are combined into **one 256-entry lookup table** (`tone_lut`) and applied in a single pass (1 ms per page).
| Slider | Formula | What it does to the histogram |
|---|---|---|
| Brightness b | s = r + b | shifts it; clips at 0/255 |
| Contrast c | s = (r − 128)·(100 + c)/100 + 128 | stretches or squeezes it around mid-gray |
| Exposure e (stops) | s = 255·[(r/255)^2.2 · 2^e]^(1/2.2) | multiplies the *light* (linear space): black stays black, highlights saturate first, like a longer shutter |
| Gamma γ | s = 255·(r/255)^γ | power law: 0 and 255 stay fixed, mid-tones move (γ < 1 brighter, γ > 1 darker) |

- **Lighten / Darken** are power laws on Clean Colour (γ = 0.7 and γ = 1.8). Because the ends are fixed, white paper stays white and black stays black; only faint grey strokes change. That's why Darken is good for faint pencil.
- **Saturation**: in HSV, S is multiplied by (1 + s/100). −100 gives grayscale. Gray and B&W pages are left alone.
- **Sharpness**: > 0 is the unsharp mask g = f + k·(f − blur(f)); < 0 blends in a Gaussian blur (smoothing).
- **Background whitening** (`whiten_background`): the paper level is the **highest peak of the histogram's bright half** (paper covers most of the page). Everything above a white point = paper level × (1 − 0.3·strength/100) becomes pure white, through a linear LUT.

**Auto Enhance vs Clean Colour: global vs local.**
- Auto Enhance first does a **white-patch white balance**: the brightest 5% of each channel is the paper, which should be neutral, so each channel is scaled to match. It then applies **auto-levels** on the L channel of Lab (1st → 0, 90th percentile → 255) and a slight gamma. These are *global* operations, so the photo keeps its natural look, including gentle shading.
- Clean Colour divides by a *local* background estimate, so the shading disappears.
- I first tried CLAHE for Auto Enhance, but it turned the paper texture into grey mottle, so it was dropped.

**Magic Color** = Clean Colour with whiter paper (white point 220 instead of 235) and +40% saturation, so stamps, highlighter and coloured pen look vivid.

**Glare removal: an additive model.**
- The photo is modelled as I = paper · light + glare, where glare is an extra, smooth, bright bump. The background estimate (closing, from Step 4) contains *light + glare*.
- We **inpaint** the background inside the glare spots (grown by 4% to include the halo) from the paper around them. Telea's method fills a hole from its border inwards. This gives the *light alone*.
- So glare = background − light, and the cleaned photo = I − glare.
- Lighting is smooth, so inpainting runs at 1/4 of the 800 px work size (600 ms → 250 ms). It only runs on pages where glare was found.
- **Limit:** inside a fully saturated spot I = 255, so the result is just the paper colour. The text there is gone and can't be invented, so the warning stays.

### Results
Filters on the held-out synthetic set (vs the clean page; OCR = printed pages):
| Filter | SSIM | PSNR | OCR similarity |
|---|---|---|---|
| Raw photo | 0.823 | 14.7 | 41.8% |
| Grayscale (ours) | 0.933 | 20.3 | **64.0%** |
| **Magic Color** | **0.940** | **21.2** | 56.0% |
| Auto Enhance | 0.787 | 12.2 | 39.3% |

- **Honest reading:** Auto Enhance is *not* a document cleaner. It keeps shadows by design (global), so on shadowed test pages it scores below the raw photo. Use it for photos, diagrams on coloured paper, or when Clean Colour looks too harsh.
- Magic Color has the best SSIM. Grayscale is still the best for OCR, because extra saturation and whitening don't help text recognition.

Glare removal (held-out: `python3 eval/eval_glare.py data/synthetic_test data/extras_test`):
| Pages | Measure (inside the glare area) | Without | With removal |
|---|---|---|---|
| 5 with real glare | SSIM (gray filter) | 0.683 | **0.706** (better on 5/5) |
| | B&W ink F1 | 0.236 | **0.301** (better on 5/5) |
| | OCR similarity, whole page (3 printed) | 27.4% | **38.7%** |
| 12 false alarms (no glare) | SSIM | 0.930 | 0.930 (unchanged, so no harm) |

### If the teacher asks…
| Request | What to change |
|---|---|
| "Make Darken stronger" | `DARKEN_GAMMA = 2.5` in `config.py` |
| "Magic Color more vivid" | `MAGIC_SATURATION = 1.8` |
| "Allow gamma up to 5" | `ADJUST_RANGES["gamma"] = (0.3, 5.0, 1.0)`: the CLI and the slider both follow |
| "Show the LUT" | `python3 -c "from scanner.adjust import tone_lut; print(tone_lut(gamma=2.0))"` |
| "Turn glare removal off" | `GLARE_FIX = False` in `config.py`, or `--no-glare-fix` |
| "Use Navier–Stokes inpainting" | in `remove_glare`: `cv2.INPAINT_TELEA` → `cv2.INPAINT_NS` |
| "Where is the histogram used?" | `adjust.paper_level` (paper peak), `enhance.auto_levels` and `stretch_contrast` (percentiles) |

### Likely viva questions
1. *Difference between brightness, exposure and gamma?* Brightness adds (shifts the histogram and clips). Exposure multiplies the light in linear space (black stays black). Gamma is a power law with fixed ends that changes only the mid-tones.
2. *Why one LUT?* All four are point operations, so their composition is also a point operation: 256 values are computed once instead of millions of pixels four times.
3. *Why does Darken not make the paper grey?* With a power law, 255 maps to 255, so only the in-between tones change.
4. *How is glare removed? Can you recover the text?* Additive model: inpaint the background under the glare to get the light alone, then subtract the difference. Text in the halo comes back; text under pure white can't, because there's no information left.
5. *Why do the sliders in the app react instantly?* They are applied to the screen-sized preview; the full-resolution page is adjusted only when exporting (`session.final_image`).

### Try it yourself
1. `python3 scan.py scan data/synthetic_test --mode darken --out output/try7b` and compare with `--mode lighten`.
2. In the app, open a page, set Gamma to 2.0, then click "Apply to all pages" and export a PDF.
3. `python3 scan.py scan data/synthetic_test/syn_001.jpg --debug --out output/try7b_glare` and compare `8_deskewed.jpg` with `8b_glare_removed.jpg`.

