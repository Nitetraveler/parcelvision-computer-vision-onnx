#!/usr/bin/env python3
import json
import cv2
import numpy as np

ann = json.load(open('data/scenes/annotations.json'))[0]
img = cv2.imread('data/scenes/clean/' + ann['file'])

print('file:', ann['file'])
print('shape (H, W, C):', img.shape, 'dtype:', img.dtype)
print('value range:', int(img.min()), '-', int(img.max()))
print('per-channel mean (B, G, R):',
      np.round(img.reshape(-1, 3).mean(0), 1).tolist())

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

for obj in ann['objects']:
    x, y, w, h = obj['bbox']
    cx, cy = x + w // 2, y + h // 2
    print(
        f"{obj['shape']:8s} {obj['colour']:5s} bbox={obj['bbox']} "
        f'BGR={img[cy, cx].tolist()} '
        f'RGB={img[cy, cx, ::-1].tolist()} '
        f'HSV={hsv[cy, cx].tolist()} '
        f'GRAY={int(gray[cy, cx])}'
    )

hist = cv2.calcHist(
    [gray], [0], None, [8], [0, 256]
).ravel().astype(int)

print('gray histogram (8 bins of 32 levels):', hist.tolist())
