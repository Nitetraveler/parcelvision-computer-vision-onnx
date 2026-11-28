"""Task 3 - geometric and colour rules."""
import cv2
import numpy as np


def box_iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b

    iw = max(0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    ih = max(0, min(ay1 + ah, by1 + bh) - max(ay1, by1))

    inter = iw * ih
    union = aw * ah + bw * bh - inter

    return float(inter / union) if union > 0 else 0.0


def classify_shape(contour):
    area = cv2.contourArea(contour)
    _, (rw, rh), _ = cv2.minAreaRect(contour)

    if rw * rh <= 0:
        return 'triangle'

    fill = area / (rw * rh)

    if fill > 0.87:
        return 'square'
    if fill >= 0.68:
        return 'circle'

    return 'triangle'


def classify_colour(hsv, contour):
    m = np.zeros(hsv.shape[:2], np.uint8)
    cv2.drawContours(m, [contour], -1, 255, -1)

    h = hsv[:, :, 0][(m > 0) & (hsv[:, :, 1] > 80)]

    votes = {
        'red': int(np.count_nonzero((h < 10) | (h >= 165))),
        'green': int(np.count_nonzero((h >= 35) & (h <= 85))),
        'blue': int(np.count_nonzero((h >= 95) & (h <= 130)))
    }

    return max(votes, key=votes.get)
