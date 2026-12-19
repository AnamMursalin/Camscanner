from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from . import config
from .geometry import full_image_quad, interior_angles, order_corners, polygon_area
from .io_utils import resize_long_side


@dataclass
class Detection:
    corners: np.ndarray             # 4x2 float32 in original-image pixels, TL TR BR BL
    method: str                     # which method produced the winning quad
    confidence: float               # 0..1 score of the winning quad
    found: bool                     # False when we fell back to the full image
    debug: dict = field(default_factory=dict)   # stage name -> image, saved with --debug


def to_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def auto_canny(gray, sigma=config.CANNY_SIGMA):
    median = np.median(gray)
    low = int(max(0, (1 - sigma) * median))
    high = int(min(255, (1 + sigma) * median))
    return cv2.Canny(gray, low, high)


def gradient_canny(gray, strictness=1.0):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(gx, gy)
    scaled = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Otsu on the gradient histogram splits flat pixels from edge pixels, whatever the brightness
    otsu, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high = strictness * otsu * magnitude.max() / 255
    return cv2.Canny(gray, 0.5 * high, high, L2gradient=True)


def edge_maps(image):
    blurred = cv2.GaussianBlur(to_gray(image), (config.BLUR_KSIZE, config.BLUR_KSIZE), 0)
    return {"median": auto_canny(blurred),
            "gradient": gradient_canny(blurred),
            "gradient_loose": gradient_canny(blurred, config.LOOSE_STRICTNESS)}


def close_edges(edges):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.CLOSE_KSIZE, config.CLOSE_KSIZE))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def paper_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    # paper is bright and colourless, so brightness minus saturation separates it from most desks
    paperness = np.clip(value - saturation, 0, 255).astype(np.uint8)
    paperness = cv2.GaussianBlur(paperness, (config.BLUR_KSIZE, config.BLUR_KSIZE), 0)
    _, mask = cv2.threshold(paperness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (config.OPEN_KSIZE, config.OPEN_KSIZE))
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3 * config.CLOSE_KSIZE, 3 * config.CLOSE_KSIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)


def largest_contours(binary, count=config.CANDIDATES_PER_METHOD):
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(contours, key=cv2.contourArea, reverse=True)[:count]


def contour_to_quad(contour):
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for eps in np.arange(config.APPROX_EPS_MIN, config.APPROX_EPS_MAX, config.APPROX_EPS_STEP):
        approx = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(approx) == 4:
            return order_corners(approx)
        if len(approx) < 4:
            break
    return None


@dataclass
class Cues:
    near_edges: np.ndarray          # edge pixels grown by EDGE_SUPPORT_BAND
    lab: np.ndarray                 # smoothed Lab colour image, for the paper/background comparison
    paper: np.ndarray               # paper mask (0/255)
    area: float                     # image area in pixels
    sides: dict = field(default_factory=dict)   # evidence of sides already measured (quads share many sides)


def make_cues(small, edges, paper):
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * config.EDGE_SUPPORT_BAND + 1,) * 2)
    # the median blur removes text strokes, so only paper and background colours are compared
    lab = cv2.cvtColor(cv2.medianBlur(small, 7), cv2.COLOR_BGR2LAB).astype(np.float32)
    return Cues(cv2.dilate(edges, band), lab, paper, small.shape[0] * small.shape[1])


def on_frame(p1, p2, shape):
    h, w = shape[:2]
    m = config.FRAME_MARGIN * min(h, w)
    xs, ys = (p1[0], p2[0]), (p1[1], p2[1])
    return (max(xs) <= m or min(xs) >= w - 1 - m or max(ys) <= m or min(ys) >= h - 1 - m)


def side_support(p1, p2, near_edges):
    # one sample per pixel step along the side (the pixels a 1 px line would cover), off-photo parts ignored
    steps = int(np.ceil(np.abs(np.subtract(p2, p1)).max())) + 1
    points = np.round(p1 + np.linspace(0, 1, steps)[:, None] * np.subtract(p2, p1)).astype(int)
    points = points[inside_image(points, near_edges.shape)]
    return np.count_nonzero(near_edges[points[:, 1], points[:, 0]]) / len(points) if len(points) else 0.0


SAMPLE_T = np.linspace(0.1, 0.9, config.SEPARATION_SAMPLES)[:, None]


def side_samples(p1, p2, center, d=config.SEPARATION_OFFSET):
    points = p1 + SAMPLE_T * (p2 - p1)
    direction = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-9)
    normal = np.array([direction[1], -direction[0]])
    if np.dot((p1 + p2) / 2 - center, normal) < 0:
        normal = -normal                # make the normal point out of the page
    return points - d * normal, points + d * normal


def inside_image(points, shape):
    h, w = shape[:2]
    return (points[:, 0] >= 0) & (points[:, 0] <= w - 1) & (points[:, 1] >= 0) & (points[:, 1] <= h - 1)


def side_separation(p1, p2, center, lab):
    # a page edge has paper on one side and background on the other; a table border or text line drawn
    # on the page has paper on both sides, so it is not the page's edge however strong the line is
    # a shadow or a book's fold also changes the brightness, but gradually; a paper edge is a sharp step,
    # so most of the change must already be there very close to the side
    inner, outer = side_samples(p1, p2, center)
    near_in, near_out = side_samples(p1, p2, center, config.SEPARATION_NEAR)
    ok = inside_image(inner, lab.shape) & inside_image(outer, lab.shape)
    if not ok.any():
        return 0.0

    def colour_change(a, b):
        a, b = a[ok].astype(int), b[ok].astype(int)
        return np.linalg.norm(lab[a[:, 1], a[:, 0]] - lab[b[:, 1], b[:, 0]], axis=1)

    far, near = colour_change(inner, outer), colour_change(near_in, near_out)
    return float(np.mean((far >= config.SEPARATION_DELTA) & (near >= config.EDGE_SHARPNESS * far)))


def frame_side_paper(p1, p2, center, paper):
    # a side on the photo's edge has nothing outside it to compare with; it counts as a page side
    # only if there is paper just inside it (the page really does run out of the photo there)
    inner, _ = side_samples(p1, p2, center)
    inner = inner[inside_image(inner, paper.shape)].astype(int)
    return float(np.mean(paper[inner[:, 1], inner[:, 0]] > 0)) if len(inner) else 0.0


def reaches_frame(corner, neighbour, cues):
    # a page that really runs out of the photo has its neighbouring sides visible right up to the photo's
    # edge; a quad that merely uses the photo's edge to close off a light background has no edge there
    if on_frame(corner, neighbour, cues.lab.shape):
        return 1.0                      # this corner is a corner of the photo itself
    length = np.linalg.norm(neighbour - corner)
    end = corner + (neighbour - corner) * min(1.0, config.FRAME_REACH / (length + 1e-9))
    return side_support(corner, end, cues.near_edges)


def side_evidence(quad, cues):
    center = quad.mean(axis=0)
    quad = quad.astype(np.float64)
    evidence = []
    for i in range(4):
        p1, p2 = quad[i], quad[(i + 1) % 4]
        if on_frame(p1, p2, cues.lab.shape):
            reach = min(reaches_frame(p1, quad[i - 1], cues), reaches_frame(p2, quad[(i + 2) % 4], cues))
            evidence.append(frame_side_paper(p1, p2, center, cues.paper) * reach)
        else:
            # the test is symmetric (it does not matter which side is the page), so one entry per segment
            key = (tuple(p1), tuple(p2)) if tuple(p1) <= tuple(p2) else (tuple(p2), tuple(p1))
            if key not in cues.sides:
                cues.sides[key] = side_support(p1, p2, cues.near_edges) * side_separation(p1, p2, center, cues.lab)
            evidence.append(cues.sides[key])
    return evidence


def edge_support(sides):
    # a real page shows evidence on all four sides; one invented side drags the minimum down
    return 0.5 * np.mean(sides) + 0.5 * min(sides)


def background_beyond(p1, p2, center, lab):
    # share of the side where the colour well beyond it differs from the paper just inside it (desk, floor,
    # wall); a printed band is thin, so well beyond its edge there is the same paper again
    inner, _ = side_samples(p1, p2, center)
    _, beyond = side_samples(p1, p2, center, config.BEYOND_OFFSET)
    ok = inside_image(inner, lab.shape) & inside_image(beyond, lab.shape)
    if not ok.any():
        return 1.0                      # beyond lies off the photo: nothing there contradicts a page edge
    a, b = inner[ok].astype(int), beyond[ok].astype(int)
    change = np.linalg.norm(lab[a[:, 1], a[:, 0]] - lab[b[:, 1], b[:, 0]], axis=1)
    return float(np.mean(change >= config.SEPARATION_DELTA))


def score_quad(quad, cues):
    area_ratio = polygon_area(quad) / cues.area
    if not (config.MIN_PAGE_AREA <= area_ratio <= config.MAX_PAGE_AREA):
        return 0.0
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return 0.0
    framed = [on_frame(quad[i], quad[(i + 1) % 4], cues.lab.shape) for i in range(4)]
    if sum(framed) > config.MAX_FRAME_SIDES:
        return 0.0
    sides = side_evidence(quad, cues)
    # a side on the photo's edge is only allowed where the page really runs out of the photo
    if any(f and e < config.FRAME_MIN_EVIDENCE for f, e in zip(framed, sides)):
        return 0.0
    center = quad.mean(axis=0)
    beyond = [background_beyond(quad[i], quad[(i + 1) % 4], center, cues.lab) if any(framed) and not framed[i]
              else None for i in range(4)]
    for i in np.flatnonzero(framed):
        # a page running out of the photo leaves it between two of its sides, and at least one of them must
        # have desk beyond it (the other may be a book's fold); printed bands running across a receipt or
        # a form that fills the photo have paper beyond both, so with the photo's edge they are no page
        neighbours = [beyond[j % 4] for j in (i - 1, i + 1) if not framed[j % 4]]
        if neighbours and max(neighbours) < config.FRAME_BACKGROUND:
            return 0.0
    if sum(framed) == 2 and min(b for b in beyond if b is not None) < config.FRAME_BACKGROUND:
        return 0.0                      # only two real sides are left, so both must show the desk beyond
    area_score = min(1.0, (area_ratio - config.MIN_PAGE_AREA) / (0.35 - config.MIN_PAGE_AREA))
    angle_error = np.abs(interior_angles(quad) - 90).mean()
    angle_score = max(0.0, 1 - angle_error / 45)
    return (config.WEIGHT_EDGE * edge_support(sides)
            + config.WEIGHT_AREA * area_score
            + config.WEIGHT_ANGLE * angle_score)


def candidates_from_edges(edges):
    closed = close_edges(edges)
    quads = [contour_to_quad(c) for c in largest_contours(closed)]
    return [q for q in quads if q is not None], closed


def candidates_from_paper_mask(image):
    mask = paper_mask(image)
    quads = [contour_to_quad(c) for c in largest_contours(mask)]
    return [q for q in quads if q is not None], mask


def outline_of(binary):
    outline = np.zeros_like(binary)
    cv2.drawContours(outline, largest_contours(binary), -1, 255, 1)
    return outline


def cross(a, b):
    # cross product of two 3-vectors (np.cross is much slower for single small vectors)
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def homogeneous_line(segment):
    x1, y1, x2, y2 = segment
    return cross((x1, y1, 1.0), (x2, y2, 1.0))


def intersect(line_a, line_b):
    x, y, w = cross(line_a, line_b)
    return None if abs(w) < 1e-9 else (x / w, y / w)


def line_segments(outline, min_length):
    segments = cv2.HoughLinesP(outline, 1, np.pi / 180, config.HOUGH_VOTES,
                               minLineLength=min_length, maxLineGap=config.HOUGH_MAX_GAP)
    if segments is None:
        return []
    # contours cut off by the photo's edge run along the frame; frame_lines() adds the frame itself instead
    return [s for s in segments.reshape(-1, 4).astype(float) if not on_frame(s[:2], s[2:], outline.shape)]


def as_line(segment):
    x1, y1, x2, y2 = segment
    theta = np.arctan2(y2 - y1, x2 - x1) % np.pi
    return {"theta": theta, "rho": -np.sin(theta) * x1 + np.cos(theta) * y1, "length": np.hypot(x2 - x1, y2 - y1),
            "segment": segment, "line": homogeneous_line(segment)}


def same_line(a, b, max_deg, max_px):
    d_theta = min(abs(a["theta"] - b["theta"]), np.pi - abs(a["theta"] - b["theta"]))
    return d_theta < np.radians(max_deg) and abs(abs(a["rho"]) - abs(b["rho"])) < max_px


def merged_lines(segments):
    clusters = []
    for segment in sorted(segments, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        line = as_line(segment)
        for c in clusters:
            if same_line(line, c, config.LINE_MERGE_DEG, config.LINE_MERGE_PX):
                c["length"] += line["length"]
                break
        else:
            clusters.append(line)       # segments come longest first, so a cluster's line is its longest piece
    return sorted(clusters, key=lambda c: -c["length"])


def segment_evidence(line, cues):
    # how much of the segment looks like a page edge (the same test as a quad side), times its length
    x1, y1, x2, y2 = line["segment"]
    p1, p2 = np.array([x1, y1]), np.array([x2, y2])
    # side_separation's colour test is symmetric, so any reference point serves as the "page centre" here
    center = np.array(cues.lab.shape[1::-1], float) / 2
    return side_support(p1, p2, cues.near_edges) * side_separation(p1, p2, center, cues.lab) * line["length"]


def shortlist(segments, cues):
    # the longest lines (summed over their pieces) are kept as before; on a patterned background many of them
    # are texture whose short pieces add up, and a real page side can even be merged into a nearby texture
    # line, so the single segments that look most like a page edge are added as lines of their own too
    kept = merged_lines(segments)[:config.MAX_LINES]
    ranked = sorted(((segment_evidence(line, cues), line) for line in map(as_line, segments)),
                    key=lambda item: -item[0])
    extra = []
    for evidence, line in ranked:
        if len(extra) == config.EVIDENCE_LINES or evidence <= 0:
            break
        if not any(same_line(line, k, config.SAME_LINE_DEG, config.EDGE_SUPPORT_BAND) for k in kept + extra):
            extra.append(line)
    return kept + extra


def frame_lines(shape):
    # the photo's four borders, so a page that runs out of the photo can still be closed off
    h, w = shape[:2]
    corners = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    return [dict(as_line((x1, y1, x2, y2)), frame=True)
            for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1])]


def angle_between(a, b):
    d = abs(a["theta"] - b["theta"])
    return np.degrees(min(d, np.pi - d))


def quads_from_lines(lines, shape):
    h, w = shape[:2]
    margin = 0.05 * max(h, w)
    pairs = [(a, b) for a, b in combinations(lines, 2) if angle_between(a, b) < config.PARALLEL_DEG]
    quads = []
    for (a1, a2), (b1, b2) in combinations(pairs, 2):
        if angle_between(a1, b1) < 45:
            continue
        # the photo's border may close off a page that runs out of the photo on one side, or on two opposite
        # sides (a page wider than the photo); two borders meeting at a photo corner leave only a corner of
        # real edges, which a printed band meeting the page's edge imitates too easily
        if (a1.get("frame") or a2.get("frame")) and (b1.get("frame") or b2.get("frame")):
            continue
        corners = [intersect(a1["line"], b1["line"]), intersect(a1["line"], b2["line"]),
                   intersect(a2["line"], b2["line"]), intersect(a2["line"], b1["line"])]
        if any(c is None for c in corners):
            continue
        quad = order_corners(corners)
        if quad[:, 0].min() < -margin or quad[:, 1].min() < -margin \
                or quad[:, 0].max() > w + margin or quad[:, 1].max() > h + margin:
            continue
        quads.append(quad)
    return quads


def candidates_from_lines(binaries, shape, cues):
    outline = np.zeros(shape[:2], np.uint8)
    for binary in binaries:
        outline |= outline_of(binary)
    lines = shortlist(line_segments(outline, int(config.HOUGH_MIN_LENGTH * min(shape[:2]))), cues)
    return quads_from_lines(lines + frame_lines(shape), shape), outline


def draw_quads(image, scored):
    canvas = image.copy()
    for quad, score, method in scored:
        color = (0, 200, 0) if score >= config.MIN_CONFIDENCE else (0, 0, 255)
        cv2.polylines(canvas, [quad.astype(np.int32)], True, color, 2)
        x, y = quad[0].astype(int)
        cv2.putText(canvas, f"{method} {score:.2f}", (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return canvas


def quad_mask(quad, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)
    return mask.astype(bool)


def runs_along(p1, p2, q1, q2):
    # segment p1-p2 lies on the line through q1-q2 (same direction, both ends close to it)
    line = homogeneous_line((*q1, *q2))
    line = line / (np.hypot(line[0], line[1]) + 1e-9)
    a = as_line((*p1, *p2))
    if angle_between(a, as_line((*q1, *q2))) >= config.LINE_MERGE_DEG:
        return False
    return all(abs(np.dot(line, [x, y, 1.0])) < config.LINE_MERGE_PX for x, y in (p1, p2))


def shares_opposite_sides(inner, outer):
    for i in (0, 1):
        if all(any(runs_along(inner[j], inner[(j + 1) % 4], outer[k], outer[(k + 1) % 4]) for k in range(4))
               for j in (i, i + 2)):
            return True
    return False


def same_paper(lab, a, b):
    # compares only the colour (a*, b*) of the two regions, not their lightness: one page of a book can lie
    # in shadow, but paper stays colourless, while a table or a printed box usually differs in colour
    tint_a, tint_b = np.median(lab[a][:, 1:], axis=0), np.median(lab[b][:, 1:], axis=0)
    return np.linalg.norm(tint_a - tint_b) <= config.SAME_PAPER_TINT


def whole_page(best, scored, cues):
    # a printed band, a rule or a table border running across the page cuts it into a smaller rectangle
    # with perfectly sharp sides, which can outscore the page itself (whose sides may be on the photo's edge
    # or against a pale background); the whole page is then a weaker candidate that contains it, runs along
    # two of its opposite sides (the page sides the line crosses), and whose extra part is the same paper
    part = quad_mask(best[0], cues.paper.shape)
    part_area = part.sum()
    options = []
    for quad, score, method in scored:
        if score < config.SPREAD_MIN_SCORE or polygon_area(quad) < config.WHOLE_PAGE_GROWTH * polygon_area(best[0]):
            continue
        if not shares_opposite_sides(best[0], quad):
            continue
        page = quad_mask(quad, cues.paper.shape)
        extra = page & ~part
        if (page & part).sum() < config.SPREAD_CONTAINS * part_area or not extra.any():
            continue
        if min(side_evidence(quad, cues)) < config.SPREAD_MIN_SIDE:
            continue                    # e.g. the page's sides run on over a pale desk to the photo's edge
        if same_paper(cues.lab, part, extra) and (cues.paper[extra] > 0).mean() >= config.SPREAD_PAPER:
            options.append((page.sum(), (quad, score, f"{method}+whole_page")))
    # several cuts may lie across one page (bands on a receipt); the largest candidate is the page itself
    return max(options, key=lambda item: item[0])[1] if options else None


def facing_page(best, scored, cues):
    # in an open book the fold is a crisp, dark line, so ONE page often looks like the perfect rectangle;
    # the whole book is then a slightly weaker candidate that contains it, is about twice as big,
    # and whose extra half is paper (the facing page) rather than desk
    page = quad_mask(best[0], cues.paper.shape)
    page_area = page.sum()
    lo, hi = config.SPREAD_AREA_RATIO
    for quad, score, method in sorted(scored, key=lambda item: -item[1]):
        if score < config.SPREAD_MIN_SCORE:
            break
        if not 0.9 * lo <= polygon_area(quad) / polygon_area(best[0]) <= 1.1 * hi:
            continue                    # cheap check before drawing the masks
        book = quad_mask(quad, cues.paper.shape)
        if not config.SPREAD_AREA_RATIO[0] <= book.sum() / page_area <= config.SPREAD_AREA_RATIO[1]:
            continue
        if (book & page).sum() < config.SPREAD_CONTAINS * page_area:
            continue
        if min(side_evidence(quad, cues)) < config.SPREAD_MIN_SIDE:
            continue                    # a whole book shows its outline on every side
        extra = book & ~page
        if same_paper(cues.lab, page, extra) and (cues.paper[extra] > 0).mean() >= config.SPREAD_PAPER:
            return quad, score, f"{method}+facing_page"
    return None


def detect_page(image):
    small, scale = resize_long_side(image, config.DETECT_LONG_SIDE)
    maps = edge_maps(small)
    paper_quads, mask = candidates_from_paper_mask(small)
    cues = make_cues(small, maps["gradient"] | maps["median"], mask)
    scored, debug, closed_maps = [], {}, []
    for name, edges in maps.items():
        quads, closed = candidates_from_edges(edges)
        closed_maps.append(closed)
        scored += [(q, score_quad(q, cues), f"edges_{name}") for q in quads]
        debug[f"1_edges_{name}"] = edges
        debug[f"2_closed_{name}"] = closed
    scored += [(q, score_quad(q, cues), "paper") for q in paper_quads]
    line_quads, outline = candidates_from_lines(closed_maps + [mask], small.shape, cues)
    line_scored = sorted(((q, score_quad(q, cues), "lines") for q in line_quads), key=lambda item: -item[1])
    scored += line_scored[:config.CANDIDATES_PER_METHOD]
    debug["3_paper_mask"] = mask
    debug["4_outlines_for_hough"] = outline
    debug["5_candidates"] = draw_quads(small, scored)

    best = max(scored, key=lambda item: item[1], default=None)
    if best is None or best[1] < config.MIN_CONFIDENCE:
        return Detection(full_image_quad(image.shape), "none", best[1] if best else 0.0, False, debug)
    # the whole page or book may be a weaker line candidate than the five kept above, so all are offered
    everything = scored + line_scored[config.CANDIDATES_PER_METHOD:]
    best = whole_page(best, everything, cues) or best
    quad, score, method = facing_page(best, everything, cues) or best
    return Detection(quad / scale, method, float(score), True, debug)


def detect_page_baseline(image):
    small, scale = resize_long_side(image, config.DETECT_LONG_SIDE)
    gray = cv2.GaussianBlur(to_gray(small), (5, 5), 0)
    edges = cv2.Canny(gray, 75, 200)
    for contour in largest_contours(edges):
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4:
            return Detection(order_corners(approx) / scale, "baseline", 1.0, True, {"edges": edges})
    return Detection(full_image_quad(image.shape), "baseline", 0.0, False, {"edges": edges})
