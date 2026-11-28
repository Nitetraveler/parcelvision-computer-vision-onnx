#!/usr/bin/env python3
import glob
import json
import os
import cv2
import numpy as np

from segmentation import denoise, mask_iou, segment


def edge_recall(edges, gt_mask):
    boundary = cv2.morphologyEx(
        gt_mask, cv2.MORPH_GRADIENT,
        np.ones((3, 3), np.uint8)
    ) > 0

    near = cv2.dilate(
        edges, np.ones((5, 5), np.uint8)
    ) > 0

    return float(
        np.logical_and(boundary, near).sum()
        / max(int(boundary.sum()), 1)
    )


rows = []

for f in sorted(glob.glob('data/scenes/clean/*.png')):
    name = os.path.basename(f)
    clean = cv2.imread(f)
    noisy = cv2.imread(f'data/scenes/noisy/{name}')
    gt = cv2.imread(f'data/scenes/masks/{name}', cv2.IMREAD_GRAYSCALE)

    den = denoise(noisy)
    mask, t = segment(noisy)

    assert mask.dtype == np.uint8
    assert mask.shape == gt.shape
    assert set(np.unique(mask)).issubset({0, 255})

    e_gray = cv2.Canny(
        cv2.cvtColor(den, cv2.COLOR_BGR2GRAY), 50, 150
    )

    e_sat = cv2.Canny(
        cv2.cvtColor(den, cv2.COLOR_BGR2HSV)[:, :, 1], 50, 150
    )

    rows.append({
        'psnr_noisy': cv2.PSNR(clean, noisy),
        'psnr_gauss': cv2.PSNR(clean, cv2.GaussianBlur(noisy, (5, 5), 0)),
        'psnr_median': cv2.PSNR(clean, den),
        'otsu': float(t),
        'iou': mask_iou(mask, gt),
        'edge_recall_gray': edge_recall(e_gray, gt),
        'edge_recall_sat': edge_recall(e_sat, gt)
    })

    if name == 'scene_000.png':
        cv2.imwrite('out/task2_mask.png', mask)
        cv2.imwrite('out/task2_edges_gray.png', e_gray)
        cv2.imwrite('out/task2_edges_sat.png', e_sat)

m = {
    k: round(float(np.mean([r[k] for r in rows])), 4)
    for k in rows[0]
}

metrics = {
    'scenes': len(rows),
    'psnr_noisy': m['psnr_noisy'],
    'psnr_gauss': m['psnr_gauss'],
    'psnr_median': m['psnr_median'],
    'mean_otsu': m['otsu'],
    'mean_iou': m['iou'],
    'min_iou': round(min(r['iou'] for r in rows), 4),
    'edge_recall_gray': m['edge_recall_gray'],
    'edge_recall_sat': m['edge_recall_sat']
}

with open('out/task2_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

with open('out/task2_per_scene.json', 'w') as f:
    json.dump(rows, f, indent=2)

for k, v in metrics.items():
    print(f'{k:18s}: {v}')
