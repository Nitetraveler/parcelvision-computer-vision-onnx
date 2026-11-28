#!/usr/bin/env python3
import glob
import json
import time
from pathlib import Path

import numpy as np
import requests

URL = 'http://127.0.0.1:8000/predict'

files = sorted(glob.glob('data/cls/val/*/*.png'))

assert len(files) == 450

session = requests.Session()
session.trust_env = False

correct = 0
latencies = []
errors = []

for i, path in enumerate(files, 1):
    expected = Path(path).parent.name

    t0 = time.perf_counter()

    with open(path, 'rb') as f:
        response = session.post(
            URL,
            files={
                'file': (
                    Path(path).name, f, 'image/png'
                )
            },
            timeout=10
        )

    response.raise_for_status()

    result = response.json()

    latencies.append(
        (time.perf_counter()-t0)*1000
    )

    predicted = result['class']

    correct += int(predicted == expected)

    if predicted != expected:
        errors.append({
            'file': path,
            'expected': expected,
            'predicted': predicted,
            'confidence': result['confidence']
        })

    if i % 50 == 0:
        print(
            f'Processed {i}/{len(files)} '
            f'accuracy={correct/i:.4f}',
            flush=True
        )

session.close()

metrics = {
    'requests': len(files),
    'api_accuracy': round(correct/len(files), 4),
    'p50_ms': round(float(np.percentile(latencies, 50)), 2),
    'p95_ms': round(float(np.percentile(latencies, 95)), 2)
}

with open('out/task8_api_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

with open('out/task8_api_errors.json', 'w') as f:
    json.dump(errors, f, indent=2)

print(json.dumps(metrics, indent=2))
