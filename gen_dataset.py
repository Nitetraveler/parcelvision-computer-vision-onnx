#!/usr/bin/env python3
"""ParcelVision synthetic dataset generator (deterministic, seed 42)."""
import json
import math
import os

import cv2
import numpy as np

RNG = np.random.default_rng(42)
CLASSES = ['circle', 'square', 'triangle']
COLOURS = {
    'red': (40, 40, 210),
    'green': (50, 190, 50),
    'blue': (210, 80, 30)
}


def jitter_colour(bgr):
    c = np.array(bgr, dtype=int) + RNG.integers(-20, 21, size=3)
    return tuple(int(v) for v in np.clip(c, 0, 255))


def add_gaussian(img, sigma):
    out = img.astype(np.float32) + RNG.normal(0, sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount):
    out = img.copy()
    r = RNG.random(img.shape[:2])
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


def belt_background(h, w):
    bg = np.full((h, w, 3), int(RNG.integers(70, 95)), np.int16)
    for y in range(0, h, 24):
        bg[y:y + 2] -= 15
    return np.clip(bg, 0, 255).astype(np.uint8)


def polygon_points(shape, cx, cy, r, angle):
    if shape == 'square':
        side = r * math.sqrt(2)
        return np.round(cv2.boxPoints(
            ((float(cx), float(cy)), (side, side), angle)
        )).astype(np.int32)

    pts = []
    for k in range(3):
        a = math.radians(angle + 90 + 120 * k)
        pts.append([cx + r * math.cos(a), cy - r * math.sin(a)])
    return np.round(np.array(pts)).astype(np.int32)


def draw_shape(img, mask, shape, cx, cy, r, angle, colour):
    if shape == 'circle':
        cv2.circle(img, (cx, cy), r, colour, -1)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        return [cx - r, cy - r, 2 * r + 1, 2 * r + 1]

    pts = polygon_points(shape, cx, cy, r, angle)
    cv2.fillPoly(img, [pts], colour)
    cv2.fillPoly(mask, [pts], 255)
    x, y, bw, bh = cv2.boundingRect(pts)
    return [int(x), int(y), int(bw), int(bh)]


def make_scene(h=480, w=640):
    img = belt_background(h, w)
    mask = np.zeros((h, w), np.uint8)
    objects, placed = [], []
    target = int(RNG.integers(3, 7))
    tries = 0

    while len(objects) < target and tries < 1000:
        tries += 1
        r = int(RNG.integers(20, 45))
        cx = int(RNG.integers(r + 10, w - r - 10))
        cy = int(RNG.integers(r + 10, h - r - 10))

        if any(math.hypot(cx - px, cy - py) < r + pr + 15
               for px, py, pr in placed):
            continue

        shape = CLASSES[int(RNG.integers(0, 3))]
        cname = list(COLOURS)[int(RNG.integers(0, 3))]
        angle = float(RNG.uniform(0, 360))

        bbox = draw_shape(
            img, mask, shape, cx, cy, r, angle,
            jitter_colour(COLOURS[cname])
        )

        placed.append((cx, cy, r))
        objects.append({
            'shape': shape,
            'colour': cname,
            'bbox': bbox
        })

    return add_gaussian(img, 3), mask, objects


def make_crop(shape, size=64):
    img = np.full(
        (size, size, 3),
        int(RNG.integers(60, 110)),
        np.uint8
    )
    mask = np.zeros((size, size), np.uint8)

    r = int(RNG.integers(12, 25))
    cx = size // 2 + int(RNG.integers(-5, 6))
    cy = size // 2 + int(RNG.integers(-5, 6))
    cname = list(COLOURS)[int(RNG.integers(0, 3))]

    draw_shape(
        img, mask, shape, cx, cy, r,
        float(RNG.uniform(0, 360)),
        jitter_colour(COLOURS[cname])
    )

    return add_gaussian(img, 5)


def main():
    for split, n in (('train', 600), ('val', 150)):
        for shape in CLASSES:
            d = os.path.join('data', 'cls', split, shape)
            os.makedirs(d, exist_ok=True)

            for i in range(n):
                cv2.imwrite(
                    os.path.join(d, f'{shape}_{i:04d}.png'),
                    make_crop(shape)
                )

    os.makedirs('data/samples', exist_ok=True)

    for shape in CLASSES:
        for i in range(3):
            cv2.imwrite(
                f'data/samples/{shape}_{i}.png',
                make_crop(shape)
            )

    for sub in ('clean', 'noisy', 'masks'):
        os.makedirs(
            os.path.join('data', 'scenes', sub),
            exist_ok=True
        )

    annotations, total = [], 0

    for i in range(40):
        clean, mask, objects = make_scene()
        noisy = add_salt_pepper(add_gaussian(clean, 10), 0.05)
        name = f'scene_{i:03d}.png'

        cv2.imwrite(f'data/scenes/clean/{name}', clean)
        cv2.imwrite(f'data/scenes/noisy/{name}', noisy)
        cv2.imwrite(f'data/scenes/masks/{name}', mask)

        annotations.append({'file': name, 'objects': objects})
        total += len(objects)

    with open('data/scenes/annotations.json', 'w') as f:
        json.dump(annotations, f, indent=2)

    print('classification crops: train=1800 val=450 samples=9')
    print(f'scenes: 40 (clean/noisy/masks), annotated objects: {total}')


if __name__ == '__main__':
    main()
