import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WORDS = ("image processing morphology filter histogram pixel contrast edge kernel threshold "
         "document scanner perspective shadow noise matrix spatial frequency gradient binary "
         "segmentation opening closing erosion dilation report student result analysis").split()


def random_text_line(rng, n_words):
    return " ".join(rng.choice(WORDS) for _ in range(n_words)).capitalize()


def draw_text_block(page, rng, top, bottom, font, scale, ink):
    y = top
    while y < bottom:
        cv2.putText(page, random_text_line(rng, rng.integers(4, 9)), (60, y), font, scale, ink, 1, cv2.LINE_AA)
        y += int(36 * scale / 0.8)


def draw_table(page, rng, top, ink):
    h, w = page.shape[:2]
    rows, cols = rng.integers(3, 6), rng.integers(3, 5)
    cell_w, cell_h = (w - 120) // cols, 40
    for r in range(rows + 1):
        cv2.line(page, (60, top + r * cell_h), (60 + cols * cell_w, top + r * cell_h), ink, 2)
    for c in range(cols + 1):
        cv2.line(page, (60 + c * cell_w, top), (60 + c * cell_w, top + rows * cell_h), ink, 2)
    for r in range(rows):
        for c in range(cols):
            cv2.putText(page, rng.choice(WORDS)[:8], (68 + c * cell_w, top + r * cell_h + 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1, cv2.LINE_AA)
    return top + rows * cell_h


def draw_diagram(page, rng, top, ink):
    w = page.shape[1]
    cx = w // 2
    cv2.rectangle(page, (cx - 220, top), (cx - 60, top + 90), ink, 2)
    cv2.circle(page, (cx + 140, top + 45), 50, ink, 2)
    cv2.arrowedLine(page, (cx - 60, top + 45), (cx + 90, top + 45), ink, 2, tipLength=0.15)
    cv2.putText(page, "input", (cx - 190, top + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ink, 2, cv2.LINE_AA)
    return top + 120


def make_page(rng, kind):
    w, h = (850, 1100) if rng.random() < 0.5 else (840, 1188)
    paper = int(rng.integers(225, 252))
    page = np.full((h, w, 3), paper, np.uint8)
    page[:, :, 0] = max(0, paper - int(rng.integers(0, 12)))
    if kind == "blank":
        return page
    ink = tuple(int(v) for v in rng.integers(10, 60, 3)) if kind != "handwritten" else (120, 40, 20)
    cv2.putText(page, random_text_line(rng, 3).upper(), (60, 100), cv2.FONT_HERSHEY_DUPLEX, 1.2, ink, 2, cv2.LINE_AA)
    if kind == "handwritten":
        draw_text_block(page, rng, 170, h - 80, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.0, ink)
    elif kind == "form":
        y = draw_table(page, rng, 160, ink)
        draw_text_block(page, rng, y + 60, h - 80, cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink)
    elif kind == "diagram":
        draw_text_block(page, rng, 160, 400, cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink)
        y = draw_diagram(page, rng, 440, ink)
        draw_text_block(page, rng, y + 40, h - 80, cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink)
    else:
        draw_text_block(page, rng, 170, h - 80, cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink)
    return page


def make_background(rng, w, h):
    style = rng.choice(["wood", "dark", "fabric", "light"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if style == "wood":
        stripes = 0.5 + 0.5 * np.sin(xx / rng.uniform(8, 25) + 3 * np.sin(yy / 120))
        base = np.stack([40 + 40 * stripes, 80 + 50 * stripes, 120 + 60 * stripes], axis=2)
    elif style == "dark":
        base = np.full((h, w, 3), rng.uniform(25, 70), np.float32)
    elif style == "fabric":
        color = rng.uniform(60, 180, 3)
        base = np.ones((h, w, 3), np.float32) * color
    else:
        base = np.full((h, w, 3), rng.uniform(175, 215), np.float32)
    base += rng.normal(0, 12, (h, w, 1)).astype(np.float32)
    bg = np.clip(cv2.GaussianBlur(base, (0, 0), 1.2), 0, 255).astype(np.uint8)
    for _ in range(rng.integers(2, 7)):
        color = tuple(int(v) for v in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            cv2.rectangle(bg, (x, y), (x + int(rng.integers(80, 300)), y + int(rng.integers(40, 200))), color, -1)
        else:
            cv2.circle(bg, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(30, 110)), color, -1)
    return bg, style


def random_destination(rng, page_shape, bg_w, bg_h, rotate_quarter):
    ph, pw = page_shape[:2]
    for _ in range(200):
        coverage = rng.uniform(0.22, 0.6)
        s = np.sqrt(coverage * bg_w * bg_h / (pw * ph))
        half = np.array([[-pw, -ph], [pw, -ph], [pw, ph], [-pw, ph]], np.float32) * s / 2
        theta = np.radians(rng.uniform(-30, 30) + 90 * rotate_quarter)
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32)
        quad = half @ rot.T
        quad += rng.uniform(-0.09, 0.09, (4, 2)).astype(np.float32) * np.array([pw * s, ph * s], np.float32)
        center = np.array([rng.uniform(0.35, 0.65) * bg_w, rng.uniform(0.35, 0.65) * bg_h], np.float32)
        quad += center
        if (quad.min() > 15 and (quad[:, 0] < bg_w - 15).all() and (quad[:, 1] < bg_h - 15).all()
                and cv2.isContourConvex(quad.astype(np.int32))):
            return quad
    raise RuntimeError("could not place page")


def apply_shadow(img, rng):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
    axes = (int(rng.integers(w // 4, w // 2)), int(rng.integers(h // 4, h // 2)))
    cv2.ellipse(mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(25, 60))
    strength = rng.uniform(0.35, 0.65)
    return np.clip(img * (1 - strength * mask[:, :, None]), 0, 255)


def apply_light_gradient(img, rng):
    h, w = img.shape[:2]
    direction = rng.uniform(-1, 1, 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = (xx / w - 0.5) * direction[0] + (yy / h - 0.5) * direction[1]
    return np.clip(img * (1 + 0.45 * ramp[:, :, None]), 0, 255)


def apply_glare(img, rng, quad):
    h, w = img.shape[:2]
    glare = np.zeros((h, w), np.float32)
    cx, cy = quad.mean(axis=0) + rng.uniform(-80, 80, 2)
    cv2.ellipse(glare, (int(cx), int(cy)), (int(rng.integers(40, 110)), int(rng.integers(25, 70))),
                float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    glare = cv2.GaussianBlur(glare, (0, 0), 15)
    return np.clip(img + 230 * glare[:, :, None], 0, 255)


def make_spread(rng):
    kind = rng.choice(["printed", "handwritten", "form", "diagram"])
    left = make_page(rng, kind)
    right = cv2.resize(make_page(rng, kind), (left.shape[1], left.shape[0]))
    spread = np.hstack([left, right]).astype(np.float32)
    w = spread.shape[1]
    x = np.arange(w, dtype=np.float32)
    # the book's fold curves away from the light, so the gutter is darker
    shade = 1 - 0.35 * np.exp(-((x - w / 2) ** 2) / (2 * (0.02 * w) ** 2))
    return np.clip(spread * shade[None, :, None], 0, 255).astype(np.uint8), kind


def make_sample(rng, page=None, kind=None, landscape=False):
    if page is None:
        kind = rng.choice(["printed", "handwritten", "form", "diagram"])
        page = make_page(rng, kind)
    portrait = rng.random() < 0.5 and not landscape
    bg_w, bg_h = (1200, 1600) if portrait else (1600, 1200)
    bg, bg_style = make_background(rng, bg_w, bg_h)
    rotate_quarter = int(rng.choice([0, 0, 0, 0, 1, 2, 3]))
    dst = random_destination(rng, page.shape, bg_w, bg_h, rotate_quarter)
    ph, pw = page.shape[:2]
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, M, (bg_w, bg_h)).astype(np.float32)
    alpha = cv2.warpPerspective(np.ones((ph, pw), np.float32), M, (bg_w, bg_h))[:, :, None]
    img = bg.astype(np.float32) * (1 - alpha) + warped * alpha
    tags = [kind, f"bg_{bg_style}", f"rot{rotate_quarter * 90}"]

    if rng.random() < 0.35:
        p1 = dst[rng.integers(0, 4)] + rng.uniform(-150, 150, 2)
        p2 = dst.mean(axis=0) + rng.uniform(-200, 200, 2)
        cv2.line(img, tuple(int(v) for v in p1), tuple(int(v) for v in p2), (30, 30, 160), int(rng.integers(8, 16)))
        tags.append("occlusion")
    if rng.random() < 0.6:
        img = apply_shadow(img, rng)
        tags.append("shadow")
    if rng.random() < 0.5:
        img = apply_light_gradient(img, rng)
        tags.append("uneven_light")
    if rng.random() < 0.15:
        img = apply_glare(img, rng, dst)
        tags.append("glare")
    sigma = rng.uniform(0, 10)
    img = img + rng.normal(0, sigma, img.shape)
    if sigma > 6:
        tags.append("noise")
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5, 7]))
        img = cv2.GaussianBlur(img, (k, k), 0)
        tags.append("blur")
    return img, page, dst, tags


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic document photos with known page corners")
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--blank-fraction", type=float, default=0.0, help="share of empty pages")
    parser.add_argument("--duplicate-fraction", type=float, default=0.0, help="share of re-photographed earlier pages")
    parser.add_argument("--spread-fraction", type=float, default=0.0, help="share of open-book two-page spreads")
    args = parser.parse_args()

    out = Path(args.out)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    labels = []
    specials = args.blank_fraction + args.duplicate_fraction + args.spread_fraction
    originals = []
    for i in range(1, args.count + 1):
        name = f"syn_{i:03d}.jpg"
        extra = {}
        draw = rng.random() if specials > 0 else 1.0
        if draw < args.blank_fraction:
            img, page, dst, tags = make_sample(rng, make_page(rng, "blank"), "blank")
        elif draw < args.blank_fraction + args.duplicate_fraction and originals:
            source_name, source_page, source_kind = originals[int(rng.integers(0, len(originals)))]
            img, page, dst, tags = make_sample(rng, source_page, source_kind)
            tags.append("duplicate")
            extra["duplicate_of"] = source_name
        elif draw < specials:
            spread, kind = make_spread(rng)
            img, page, dst, tags = make_sample(rng, spread, kind, landscape=True)
            tags.append("spread")
        else:
            img, page, dst, tags = make_sample(rng)
            originals.append((name, page, tags[0]))
        quality = int(rng.integers(60, 95))
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        cv2.imwrite(str(out / "clean" / f"syn_{i:03d}.png"), page)
        labels.append({"file": name, "corners": dst.round(1).tolist(), "tags": tags, **extra})
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"wrote {args.count} images and labels.json to {out}")


if __name__ == "__main__":
    main()
