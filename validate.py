#!/usr/bin/env python3
"""ParcelVision main lab acceptance validator."""
import json
import sys
from pathlib import Path

import requests

results = []


def load(name):
    return json.loads(
        Path('out', name).read_text()
    )


def check(name, condition):
    passed = bool(condition)
    results.append(passed)

    print(
        f"{'PASS' if passed else 'FAIL'}: {name}"
    )


a = load('task1_stats.json')

check(
    'Task 1: Dataset generation',
    len(list(Path('data/cls/train').glob('*/*.png'))) == 1800
    and len(list(Path('data/cls/val').glob('*/*.png'))) == 450
    and len(list(Path('data/scenes/clean').glob('*.png'))) == 40
    and a['scenes'] == 40
    and sum(a['by_shape'].values()) == a['objects']
    and sum(a['by_colour'].values()) == a['objects']
)

a = load('task2_metrics.json')

check(
    'Task 2: Segmentation and denoising',
    a['mean_iou'] >= .85
    and a['psnr_median'] > a['psnr_gauss']
    and a['psnr_median'] > a['psnr_noisy']
)

keys = (
    'precision', 'recall',
    'shape_acc', 'colour_acc'
)

a = load('task3_clean_metrics.json')

check(
    'Task 3: Clean detection',
    all(a[k] >= .95 for k in keys)
)

a = load('task3_noisy_metrics.json')

check(
    'Task 3: Noisy detection',
    all(a[k] >= .90 for k in keys)
)

a = load('task4_metrics.json')

check(
    'Task 4: Feature matching and homography',
    a['inliers'] >= 20
    and a['mean_corner_error_px'] < 3
    and a['rotated_mean_corner_error_px'] < 3
)

a = load('task5_metrics.json')

check(
    'Task 5: Parcel tracking',
    a['counted'] == a['ground_truth'] == 5
    and a['frames'] == 240
)

a = load('task6_metrics.json')
offline = a['val_acc']

check(
    'Task 6: CNN classification',
    a['n_params'] == 548387
    and offline >= .95
)

a = load('task7_metrics.json')

check(
    'Task 7: Pretrained detector and NMS',
    a['nms_match']
    and any(
        d['label'] == 'person' and d['score'] >= .5
        for d in a['images']['astronaut']
    )
    and any(
        d['label'] == 'cat' and d['score'] >= .5
        for d in a['images']['chelsea']
    )
)

a = load('task8_metrics.json')

check(
    'Task 8: ONNX numerical parity',
    a['max_abs_diff'] < 1e-4
    and a['argmax_agreement'] == 1.0
)

session = requests.Session()
session.trust_env = False

try:
    health = session.get(
        'http://127.0.0.1:8000/health',
        timeout=10
    )

    with open('data/samples/square_0.png', 'rb') as f:
        pred = session.post(
            'http://127.0.0.1:8000/predict',
            files={'file': f},
            timeout=10
        )

    api_ok = (
        health.status_code == 200
        and health.json()['status'] == 'ok'
        and pred.status_code == 200
        and pred.json()['class'] == 'square'
    )

except (requests.RequestException, ValueError, KeyError):
    api_ok = False

check('Task 8: Live API smoke test', api_ok)

a = load('task8_api_metrics.json')

check(
    'Task 8: Full API accuracy',
    a['requests'] == 450
    and a['api_accuracy'] >= offline-.01
)

session.close()

print()
print(f'{sum(results)}/{len(results)} checks passed')

sys.exit(0 if all(results) else 1)
