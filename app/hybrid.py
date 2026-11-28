"""Hybrid classical localisation and neural shape classification."""
import cv2
import numpy as np
from PIL import Image

from segmentation import denoise, segment
from shape_rules import classify_colour

MIN_AREA = 150
MARGIN = 6


def extract_crop(img, bbox):
    x, y, w, h = bbox
    ih, iw = img.shape[:2]

    x1 = max(0, x-MARGIN)
    y1 = max(0, y-MARGIN)
    x2 = min(iw, x+w+MARGIN)
    y2 = min(ih, y+h+MARGIN)

    crop = img[y1:y2, x1:x2]

    ch, cw = crop.shape[:2]
    side = max(ch, cw)

    top = (side-ch)//2
    bottom = side-ch-top
    left = (side-cw)//2
    right = side-cw-left

    crop = cv2.copyMakeBorder(
        crop,
        top, bottom, left, right,
        cv2.BORDER_CONSTANT,
        value=(85, 85, 85)
    )

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    return Image.fromarray(rgb)


def detect_parcels(img, classifier):
    bgr = cv2.cvtColor(
        np.asarray(img.convert('RGB')),
        cv2.COLOR_RGB2BGR
    )

    mask, _ = segment(bgr)
    clean = denoise(bgr)
    hsv = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detections = []

    for contour in contours:
        if cv2.contourArea(contour) < MIN_AREA:
            continue

        bbox = [
            int(v) for v in cv2.boundingRect(contour)
        ]

        colour = classify_colour(hsv, contour)

        crop = extract_crop(clean, bbox)

        shape, probs = classifier(crop)

        detections.append({
            'bbox': bbox,
            'colour': colour,
            'shape': shape,
            'shape_confidence': round(
                float(probs.max()), 4
            )
        })

    return detections
