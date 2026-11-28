#!/usr/bin/env python3
import json
import cv2
import numpy as np

RNG = np.random.default_rng(3)

W, H, FPS, N_FRAMES = 320, 240, 20, 240
LINE_X = 160

PARCELS = [
    (20, 50, 4, 36, 28, (40, 40, 210)),
    (35, 120, 3, 30, 30, (50, 190, 50)),
    (50, 190, 5, 40, 26, (210, 80, 30)),
    (65, 50, 4, 28, 28, (50, 190, 50)),
    (80, 120, 3, 34, 24, (40, 40, 210))
]

bg = np.full((H, W, 3), 85, np.uint8)

for y in range(0, H, 24):
    bg[y:y+2] = 70

writer = cv2.VideoWriter(
    'data/belt.avi',
    cv2.VideoWriter_fourcc(*'MJPG'),
    FPS, (W, H)
)

assert writer.isOpened(), 'Video writer failed'

for f in range(N_FRAMES):
    frame = bg.copy()

    for f0, y, v, w, h, colour in PARCELS:
        if f < f0:
            continue

        x = -w + v * (f-f0)

        if x <= W:
            cv2.rectangle(
                frame, (x, y-h//2),
                (x+w, y+h//2), colour, -1
            )

    frame = np.clip(
        frame.astype(np.float32) + RNG.normal(0, 3, frame.shape),
        0, 255
    ).astype(np.uint8)

    writer.write(frame)

writer.release()

gt = {
    'line_x': LINE_X,
    'parcels': len(PARCELS),
    'frames': N_FRAMES
}

with open('data/belt_gt.json', 'w') as f:
    json.dump(gt, f, indent=2)

print(json.dumps(gt, indent=2))
print('PASS: Generated data/belt.avi')
