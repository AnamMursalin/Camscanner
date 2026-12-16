import cv2
import numpy as np

from . import config


def order_corners(points):
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # y points down in images, so increasing angle walks clockwise: TL, TR, BR, BL
    pts = pts[np.argsort(angles)]
    top_left = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -top_left, axis=0)


def interior_angles(quad):
    angles = []
    for i in range(4):
        prev_pt, pt, next_pt = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = prev_pt - pt, next_pt - pt
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.array(angles)


def polygon_area(quad):
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def full_image_quad(shape):
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)


def side_lengths(quad):
    tl, tr, br, bl = quad
    return (np.linalg.norm(tr - tl), np.linalg.norm(br - tr),
            np.linalg.norm(br - bl), np.linalg.norm(bl - tl))


def snap_to_paper(width, height):
    long_side, short_side = max(width, height), min(width, height)
    ratio = long_side / short_side
    for name, standard in config.PAPER_RATIOS.items():
        if abs(ratio - standard) / standard <= config.PAPER_SNAP_TOLERANCE:
            long_side = short_side * standard
            snapped = (short_side, long_side) if height >= width else (long_side, short_side)
            return round(snapped[0]), round(snapped[1]), name
    return round(width), round(height), None


def output_size(quad, snap=True):
    top, right, bottom, left = side_lengths(quad)
    # perspective shrinks the far side, so the longer of each opposite pair is closer to the truth
    width, height = max(top, bottom), max(left, right)
    if snap:
        return snap_to_paper(width, height)
    return round(width), round(height), None


def warp_page(image, corners, snap=True):
    quad = order_corners(corners)
    width, height, paper = output_size(quad, snap)
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    homography = cv2.getPerspectiveTransform(quad, target)
    warped = cv2.warpPerspective(image, homography, (width, height),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, homography, paper


def trim_border(image, fraction=config.BORDER_TRIM):
    h, w = image.shape[:2]
    dy, dx = round(fraction * h), round(fraction * w)
    return image[dy:h - dy, dx:w - dx]


def rotate_quarter(image, quarter_turns):
    codes = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return image if quarter_turns % 4 == 0 else cv2.rotate(image, codes[quarter_turns % 4])


def rotate_small(image, angle_deg):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
