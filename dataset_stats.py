#!/usr/bin/env python3
import glob
import json
import cv2
import numpy as np

ann = json.load(open('data/scenes/annotations.json'))

stats = {
    'scenes': len(ann),
    'objects': 0,
    'by_shape': {},
    'by_colour': {}
}

widths, heights = [], []

for scene in ann:
    for obj in scene['objects']:
        stats['objects'] += 1

        shape, colour = obj['shape'], obj['colour']

        stats['by_shape'][shape] = stats['by_shape'].get(shape, 0) + 1
        stats['by_colour'][colour] = stats['by_colour'].get(colour, 0) + 1

        widths.append(obj['bbox'][2])
        heights.append(obj['bbox'][3])

stats['mean_bbox_wh'] = [
    round(float(np.mean(widths)), 1),
    round(float(np.mean(heights)), 1)
]

ratios = [
    float((cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0).mean())
    for p in sorted(glob.glob('data/scenes/masks/*.png'))
]

stats['foreground_ratio'] = round(float(np.mean(ratios)), 4)

with open('out/task1_stats.json', 'w') as f:
    json.dump(stats, f, indent=2)

print(json.dumps(stats, indent=2))
