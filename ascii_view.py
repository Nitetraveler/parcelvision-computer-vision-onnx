#!/usr/bin/env python3
"""Terminal-only ASCII image viewer."""
import sys
import cv2
import numpy as np

CHARS = np.array(list(' .:-=+*#%@'))


def to_ascii(img, width=80):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = img.shape
    height = max(1, int(h / w * width * 0.5))
    small = cv2.resize(
        img, (width, height),
        interpolation=cv2.INTER_AREA
    )
    idx = (small.astype(np.float32) / 256 * len(CHARS)).astype(int)
    return '\n'.join(''.join(CHARS[row]) for row in idx)


if __name__ == '__main__':
    image = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)
    if image is None:
        sys.exit(f'cannot read {sys.argv[1]}')
    print(to_ascii(image, int(sys.argv[2]) if len(sys.argv) > 2 else 80))
