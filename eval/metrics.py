import cv2
import numpy as np


def corner_error(pred, truth):
    pred, truth = np.asarray(pred, np.float32), np.asarray(truth, np.float32)
    # the detector cannot know which corner is the page's real top-left, so try all 4 starting corners
    best = min(np.linalg.norm(np.roll(pred, k, axis=0) - truth, axis=1).mean() for k in range(4))
    diagonal = (np.linalg.norm(truth[0] - truth[2]) + np.linalg.norm(truth[1] - truth[3])) / 2
    return best / diagonal


def quad_iou(pred, truth, shape, scale=0.25):
    h, w = int(shape[0] * scale), int(shape[1] * scale)
    a, b = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    cv2.fillPoly(a, [(np.asarray(pred) * scale).astype(np.int32)], 1)
    cv2.fillPoly(b, [(np.asarray(truth) * scale).astype(np.int32)], 1)
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0
