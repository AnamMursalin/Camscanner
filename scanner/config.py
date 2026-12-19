IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

# Step 1: input validation
MIN_IMAGE_SIDE = 200            # smaller images cannot hold a readable page
MAX_IMAGE_PIXELS = 80_000_000   # refuse "decompression bomb" files
UNIFORM_STD_LIMIT = 3.0         # gray-level std below this = blank/flat image, nothing to scan

# Step 2: page detection
DETECT_LONG_SIDE = 900          # detection runs on a resized copy; corners are scaled back
BLUR_KSIZE = 5                  # Gaussian kernel before Canny (odd number)
CANNY_SIGMA = 0.33              # auto-Canny: thresholds = median * (1 ± sigma)
LOOSE_STRICTNESS = 0.5          # second gradient-Canny pass at half the Otsu threshold, for faint borders
CLOSE_KSIZE = 7                 # closing kernel that reconnects broken page edges
OPEN_KSIZE = 5                  # opening kernel that removes specks from the paper mask
CANDIDATES_PER_METHOD = 5       # largest contours examined by each method
APPROX_EPS_MIN = 0.01           # approxPolyDP tolerance range, as a fraction of perimeter
APPROX_EPS_MAX = 0.10
APPROX_EPS_STEP = 0.005
MIN_PAGE_AREA = 0.10            # page must cover at least 10% of the photo
MAX_PAGE_AREA = 0.995           # quads larger than this are just the image border
HOUGH_VOTES = 40                # min accumulator votes for a Hough line
HOUGH_MIN_LENGTH = 0.12         # min segment length, as a fraction of the image's short side
HOUGH_MAX_GAP = 25              # px gap allowed inside one segment (occlusions, shadows)
LINE_MERGE_DEG = 4              # segments closer than this angle and distance are one line
LINE_MERGE_PX = 15
MAX_LINES = 10                  # longest merged lines kept for quad building...
EVIDENCE_LINES = 6              # ...plus the other lines that look most like a page edge (patterned backgrounds)
SAME_LINE_DEG = 2               # an evidence line within 2 degrees and EDGE_SUPPORT_BAND px of a kept line is a duplicate
PARALLEL_DEG = 30               # opposite page sides may converge this much under perspective
EDGE_SUPPORT_BAND = 4          # px tolerance when checking a quad side lies on real edges
WEIGHT_EDGE = 0.50              # confidence = weighted sum of these three cues
WEIGHT_AREA = 0.20
WEIGHT_ANGLE = 0.30
MIN_CONFIDENCE = 0.45           # below this the page is "not found" and the full image is used
FRAME_MARGIN = 0.015            # a side within 1.5% of the photo's edge lies "on the frame": the page runs out of the photo
MAX_FRAME_SIDES = 2             # 3-4 sides on the frame = the whole photo, which is just the "not found" fallback
FRAME_REACH = 30                # px (at detection size): a side on the frame needs its neighbouring sides to be real edges over this last stretch
FRAME_MIN_EVIDENCE = 0.2        # a side on the frame scoring below this (no paper inside, or neighbours not reaching the frame) rejects the quad
FRAME_BACKGROUND = 0.5          # ...and so does one whose neighbouring sides both show the same paper again (on >50% of them),
                                # or, with two sides on the frame, either remaining side does...
BEYOND_OFFSET = 24              # ...this far (px at detection size) beyond them: farther than a printed band is tall
SEPARATION_OFFSET = 8           # px (at detection size): colours are compared this far inside and outside each side
SEPARATION_DELTA = 10           # Lab colour difference that counts as "paper on one side, background on the other"
SEPARATION_SAMPLES = 40         # sample points per side
SEPARATION_NEAR = 2             # px: the same comparison very close to the side...
EDGE_SHARPNESS = 0.4            # ...must already show 40% of the change: paper edges are steps, shadow and fold edges are slow ramps
SPREAD_AREA_RATIO = (1.75, 2.35) # open book: a candidate ~2x (two equal pages) the best page's area that contains it...
SPREAD_MIN_SCORE = 0.55         # ...scores at least this...
SPREAD_CONTAINS = 0.95          # ...covers 95% of the best page...
SPREAD_MIN_SIDE = 0.1           # ...has some evidence on each of its four sides (no invented side)...
SPREAD_PAPER = 0.80             # ...and is paper in the extra part (the facing page) replaces the single page
WHOLE_PAGE_GROWTH = 1.15        # a candidate >= 15% bigger that contains the best, runs along two of its opposite sides
                                # and is the same paper in the extra part = the whole page (the best was cut off by a printed line)
SAME_PAPER_TINT = 10            # (a*, b*) colour difference up to which the extra part of a whole page / book is the same paper

# Step 3: geometric correction
PAPER_RATIOS = {"A4": 297 / 210, "Letter": 11 / 8.5}   # long side / short side
BORDER_TRIM = 0.006             # trim 0.6% per side after warping so slivers of desk at the page edge disappear
PAPER_SNAP_TOLERANCE = 0.06    # snap to a standard size when the measured ratio is within 6%
TEXT_WORK_SIDE = 1000           # orientation and skew are measured on a copy this size
TEXT_BLOCK = 31                 # adaptive-threshold neighbourhood that isolates ink (odd)
TEXT_C = 15                     # how much darker than its neighbourhood a pixel must be to count as ink
MIN_INK_FRACTION = 0.003        # less ink than this = no text, so orientation/skew are skipped
SKEW_RANGE = 15                 # search skew angles in ±15 degrees
SKEW_COARSE_STEP = 1.0
SKEW_FINE_STEP = 0.1
MIN_SKEW_TO_FIX = 0.3           # smaller angles are left alone to avoid needless resampling
SIDEWAYS_RATIO = 1.15           # vertical profile this much sharper than horizontal = text is sideways
UPDOWN_MIN_SCORE = 0.04         # below this |ascender + alignment| score, ask Tesseract for a second opinion
OSD_MIN_CONFIDENCE = 2.0        # Tesseract orientation is trusted only above this confidence

# Step 4: enhancement and scan modes
BG_WORK_SIDE = 800              # background (illumination) is estimated on a copy this size, then upscaled
BG_KERNEL_FRACTION = 0.03       # closing kernel = 3% of the page's long side; must be wider than a letter
BG_MEDIAN = 21                  # median blur that smooths the blocky closing result (odd)
BILATERAL_D = 5                 # bilateral denoise: neighbourhood diameter in px
BILATERAL_SIGMA_COLOR = 30      # only pixels within ~30 gray levels are averaged, so edges survive
BILATERAL_SIGMA_SPACE = 5       # spatial Gaussian spread of the bilateral filter
WHITE_POINT = 235               # after shadow removal, gray levels above this become pure white paper
BLACK_PERCENTILE = 1.0          # the darkest 1% of pixels become pure black ink
SHARPEN_SIGMA = 1.0             # unsharp mask: Gaussian blur used to find the detail layer
SHARPEN_AMOUNT = 0.8            # unsharp mask: how much of the detail layer is added back
SAUVOLA_WINDOW_FRACTION = 0.02  # B&W: Sauvola window = 2% of the page's long side, so it scales with resolution
SAUVOLA_K = 0.2                 # B&W: Sauvola sensitivity; higher = thinner strokes
SPECK_AREA_FRACTION = 2e-6      # B&W: ink blobs smaller than this fraction of the page are noise
MIN_SPECK_AREA = 3              # never remove blobs bigger than this many pixels (dots of i, j, full stops)

# Step 5: export
IMAGE_JPEG_QUALITY = 95         # saved page images
PDF_JPEG_QUALITY = 90           # colour/gray pages inside the PDF; B&W pages are stored losslessly as 1-bit
PAPER_POINTS = {"A4": (595, 842), "Letter": (612, 792)}   # PDF page size in points (1/72 inch), portrait
DEFAULT_PAGE_WIDTH_PT = 595     # pages of unknown size get A4 width and keep their own aspect ratio
BATCH_WORKERS = 0               # parallel processes for folders; 0 = one per CPU core

# Step 7: quality checks and extras
BLUR_WORK_SIDE = 1600           # blur is measured on the photo resized to this, so the score doesn't depend on megapixels
BLUR_EDGE_PERCENTILE = 95       # only the strongest 5% of gradients (text and page edges) are used
BLUR_THRESHOLD = 0.135          # |Laplacian| / |gradient| below this = blurry (sharp photos score ~0.2)
BLANK_MAX_CHARACTERS = 15       # fewer letter-sized ink blobs than this = blank page
CHAR_MIN_AREA = 4               # px; smaller blobs are noise
CHAR_MAX_HEIGHT = 0.05          # blobs taller than 5% of the page are not letters (pens, folds, borders)
HASH_SIZE = 8                   # perceptual hash keeps the 8x8 lowest DCT frequencies = 64 bits
HASH_MAX_DISTANCE = 8           # hashes differing in at most this many of 64 bits...
DUPLICATE_MIN_CORRELATION = 0.93   # ...and correlating this well count as the same page (strict: a false match loses a page)
SPREAD_MIN_ASPECT = 1.2         # only pages at least this much wider than tall can be two-page spreads
SPREAD_MAX_ASPECT = 1.9
GUTTER_SEARCH = (0.38, 0.62)    # the fold is looked for in this middle band of the width
GUTTER_MAX_INK = 0.15           # ink in the gutter column must be below 15% of a typical text column
GUTTER_DARKNESS = 0.92          # ...and the paper there must be darker than 92% of the page's paper brightness
FOLD_MIN_HEIGHT = 0.5           # an ink blob at least half the page tall...
FOLD_MAX_THICKNESS = 0.01       # ...and on average at most 1% of the width thick (merged text blocks are ~2%) is the fold line, not text
FOLD_TRIM = 0.015               # when splitting a book, 1.5% of the width is cut away on each side of the fold
GLARE_MIN_VALUE = 250           # glare = nearly saturated brightness...
GLARE_MAX_SATURATION = 40       # ...that is colourless...
GLARE_MIN_EXCESS = 12           # ...at least this much brighter than its smoothed surroundings...
GLARE_CONTEXT_SIGMA = 0.08      # surroundings = Gaussian blur with sigma 8% of the page size
GLARE_MIN_AREA = 0.002          # ...in compact blobs between 0.2%...
GLARE_MAX_AREA = 0.10           # ...and 10% of the page that don't touch the page border
GLARE_WARN_FRACTION = 0.005     # warn when glare covers more than 0.5% of the page

# Step 7b: extra filters, manual adjustments and glare removal
AUTO_WHITE_PERCENTILE = 95      # Auto Enhance: the brightest 5% of each channel is taken as the paper colour (white balance)
AUTO_LEVELS = (1.0, 90.0)       # Auto Enhance: lightness percentiles stretched to 0 and 255 (paper fills > 10% of a page)
AUTO_GAMMA = 1.15               # Auto Enhance: slight power law so the stretched text stays dark (CLAHE was tried: it turned paper texture into grey mottle)
MAGIC_WHITE_POINT = 220         # Magic Color: whiter paper than the Clean Colour filter (235)
MAGIC_SATURATION = 1.4          # Magic Color: colours (stamps, highlighter, pen) made 40% more saturated
LIGHTEN_GAMMA = 0.7             # Lighten filter: power law s = r^gamma with gamma < 1 brightens mid-tones
DARKEN_GAMMA = 1.8              # Darken filter: gamma > 1 makes faint text darker; pure white and black stay fixed
ADJUST_RANGES = {               # manual adjustments: (minimum, maximum, neutral value)
    "brightness": (-100, 100, 0),     # gray levels added to every pixel
    "contrast": (-100, 100, 0),       # percent change of the slope around mid-gray 128
    "exposure": (-2.0, 2.0, 0.0),     # photographic stops: x2 light per stop, applied in linear light
    "gamma": (0.3, 3.0, 1.0),         # power law s = r^gamma (as in the lectures): < 1 brighter, > 1 darker
    "saturation": (-100, 100, 0),     # percent change of HSV saturation; -100 = grayscale
    "sharpness": (-100, 100, 0),      # > 0 unsharp mask, < 0 Gaussian smoothing
    "whiten": (0, 100, 0),            # background whitening strength
}
WHITEN_MAX_DROP = 0.30          # whiten 100 = everything brighter than 70% of the paper level becomes pure white
GLARE_FIX = True                # remove glare spots before enhancement (CLI: --no-glare-fix, app: "Remove glare")
GLARE_HALO = 0.04               # glare spots are grown by 4% of the page so the soft halo around them is included
GLARE_INPAINT_RADIUS = 5        # px radius used by inpainting when the glare-free illumination is filled in
GLARE_INPAINT_SHRINK = 4        # inpainting runs at 1/4 of the 800 px work size (lighting is smooth; 600 ms -> fast)
