#!/usr/bin/env python3
"""Evaluate the hybrid detector against annotated noisy scenes."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from shape_rules import box_iou

URL = 'http://127.0.0.1:8000/detect'

ann = json.load(open('data/scenes/annotations.json'))

session = requests.Session()
session.trust_env = False

n_gt = n_pred = tp = shape_ok = colour_ok = 0
latencies = []
all_predictions = []
errors = []

for a in ann:
    path = Path('data/scenes/noisy')/a['file']

    t0 = time.perf_counter()

    with path.open('rb') as f:
        response = session.post(
            URL,
            files={'file': (path.name, f, 'image/png')},
            timeout=30
        )

    response.raise_for_status()

    predictions = response.json()

    latencies.append(
        (time.perf_counter()-t0)*1000
    )

    ground_truth = a['objects']

    n_gt += len(ground_truth)
    n_pred += len(predictions)

    used = set()

    for p in sorted(
        predictions,
        key=lambda d: -d['bbox'][2]*d['bbox'][3]
    ):
        candidates = [
            (box_iou(p['bbox'], g['bbox']), j)
            for j, g in enumerate(ground_truth)
            if j not in used
        ]

        best, index = max(
            candidates, default=(0.0, -1)
        )

        if best < .5:
            continue

        used.add(index)
        tp += 1

        g = ground_truth[index]

        shape_ok += int(p['shape'] == g['shape'])
        colour_ok += int(p['colour'] == g['colour'])

        if p['shape'] != g['shape']:
            errors.append({
                'file': a['file'],
                'bbox': p['bbox'],
                'expected': g['shape'],
                'predicted': p['shape'],
                'confidence': p['shape_confidence']
            })

    all_predictions.append({
        'file': a['file'],
        'detections': predictions
    })

    if a['file'] == 'scene_000.png':
        vis = cv2.imread(str(path))

        for p in predictions:
            x, y, w, h = p['bbox']

            cv2.rectangle(
                vis, (x, y), (x+w, y+h),
                (255, 255, 255), 2
            )

            label = (
                f"{p['colour']} {p['shape']} "
                f"{p['shape_confidence']:.2f}"
            )

            cv2.putText(
                vis, label,
                (x, max(12, y-4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                .4, (255, 255, 255), 1
            )

        cv2.imwrite('out/challenge_scene000.png', vis)

    print(
        f"{a['file']}: gt={len(ground_truth)} "
        f"pred={len(predictions)}"
    )

session.close()

metrics = {
    'scenes': len(ann),
    'gt': n_gt,
    'pred': n_pred,
    'tp': tp,
    'precision': round(tp/max(n_pred, 1), 4),
    'recall': round(tp/max(n_gt, 1), 4),
    'shape_acc': round(shape_ok/max(tp, 1), 4),
    'colour_acc': round(colour_ok/max(tp, 1), 4),
    'p50_ms': round(float(np.percentile(latencies, 50)), 2),
    'p95_ms': round(float(np.percentile(latencies, 95)), 2)
}

with open('out/challenge_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

with open('out/challenge_predictions.json', 'w') as f:
    json.dump(all_predictions, f, indent=2)

with open('out/challenge_shape_errors.json', 'w') as f:
    json.dump(errors, f, indent=2)

print(json.dumps(metrics, indent=2))

baseline = json.load(open('out/task3_noisy_metrics.json'))

print('Classical shape accuracy:', baseline['shape_acc'])
print('Hybrid shape accuracy:', metrics['shape_acc'])
