"""Task 2 - denoising and saturation-based parcel segmentation."""
import cv2
import numpy as np

_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def denoise(img_bgr):
    return cv2.medianBlur(img_bgr, 5)


def segment(img_bgr):
    s = cv2.cvtColor(
        denoise(img_bgr), cv2.COLOR_BGR2HSV
    )[:, :, 1]

    otsu_t, mask = cv2.threshold(
        s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL)

    return mask, otsu_t


def mask_iou(pred, gt):
    p, g = pred > 0, gt > 0
    union = np.logical_or(p, g).sum()

    if union == 0:
        return 1.0

    return float(np.logical_and(p, g).sum() / union)
