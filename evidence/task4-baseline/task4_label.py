#!/usr/bin/env python3
import json
import cv2
import numpy as np

from matching import match_and_estimate

RNG = np.random.default_rng(7)


def make_label():
    h, w = 200, 300
    img = np.full((h, w), 255, np.uint8)

    cv2.rectangle(img, (2, 2), (w-3, h-3), 0, 3)

    code = RNG.integers(0, 2, size=(12, 12)).astype(np.uint8) * 255
    img[16:112, 16:112] = cv2.resize(
        code, (96, 96), interpolation=cv2.INTER_NEAREST
    )

    x = 130
    while x < 285:
        bw = int(RNG.integers(1, 5))
        if RNG.random() < 0.5:
            img[20:100, x:x+bw] = 0
        x += bw

    cv2.putText(img, 'PARCEL 7731-A', (16, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)

    cv2.putText(img, 'DEST: HUB-04  ZONE C', (16, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)

    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


template = make_label()

src = np.float32([
    [0, 0], [299, 0], [299, 199], [0, 199]
])

dst = np.float32([
    [230, 110], [505, 150], [480, 365], [205, 320]
])

scene = np.full((480, 640, 3), 82, np.uint8)

for y in range(0, 480, 24):
    scene[y:y+2] = 67

cv2.circle(scene, (90, 400), 35, (40, 40, 210), -1)
cv2.circle(scene, (580, 60), 25, (50, 190, 50), -1)

true_H = cv2.getPerspectiveTransform(src, dst)

warped = cv2.warpPerspective(template, true_H, (640, 480))

mask = cv2.warpPerspective(
    np.full((200, 300), 255, np.uint8),
    true_H, (640, 480)
)

scene[mask > 0] = warped[mask > 0]

scene = np.clip(
    scene.astype(np.float32) + RNG.normal(0, 4, scene.shape),
    0, 255
).astype(np.uint8)

cv2.imwrite('out/task4_template.png', template)
cv2.imwrite('out/task4_scene.png', scene)

H, stats = match_and_estimate(template, scene)

pred = cv2.perspectiveTransform(
    src.reshape(-1, 1, 2), H
).reshape(-1, 2)

error = np.linalg.norm(pred - dst, axis=1)

vis = scene.copy()

cv2.polylines(
    vis, [np.round(pred).astype(np.int32)],
    True, (0, 255, 255), 3
)

cv2.imwrite('out/task4_located.png', vis)

rectified = cv2.warpPerspective(
    scene, np.linalg.inv(H), (300, 200)
)

cv2.imwrite('out/task4_rectified.png', rectified)

psnr = cv2.PSNR(
    cv2.cvtColor(template, cv2.COLOR_BGR2GRAY),
    cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
)

rotated = cv2.rotate(scene, cv2.ROTATE_90_CLOCKWISE)

dst_rot = np.column_stack([479-dst[:, 1], dst[:, 0]])

Hr, sr = match_and_estimate(template, rotated)

pred_rot = cv2.perspectiveTransform(
    src.reshape(-1, 1, 2), Hr
).reshape(-1, 2)

error_rot = np.linalg.norm(pred_rot-dst_rot, axis=1)

metrics = {
    **stats,
    'mean_corner_error_px': round(float(error.mean()), 3),
    'rotated_inliers': sr['inliers'],
    'rotated_mean_corner_error_px': round(float(error_rot.mean()), 3),
    'rectified_psnr_db': round(float(psnr), 2)
}

with open('out/task4_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))

experiments = []

for ratio in (0.50, 0.75, 0.95):
    try:
        He, se = match_and_estimate(template, scene, ratio=ratio)

        pe = cv2.perspectiveTransform(
            src.reshape(-1, 1, 2), He
        ).reshape(-1, 2)

        experiments.append({
            'ratio': ratio,
            **se,
            'mean_corner_error_px': round(
                float(np.linalg.norm(pe-dst, axis=1).mean()), 3
            )
        })
    except RuntimeError as e:
        experiments.append({'ratio': ratio, 'error': str(e)})

with open('out/task4_ratio_experiments.json', 'w') as f:
    json.dump(experiments, f, indent=2)

print('Ratio-test experiments:')
print(json.dumps(experiments, indent=2))
