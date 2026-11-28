#!/usr/bin/env python3
import json
import time

import cv2
import numpy as np
import torch

from skimage import data
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights
)
from torchvision.ops import batched_nms

from nms import nms_numpy

IOU_T = 0.5
SCORE_T = 0.5


def own_batched_nms(boxes, scores, labels, threshold):
    keep = []

    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)

        local = nms_numpy(
            boxes[idx], scores[idx], threshold
        )

        keep.extend(idx[local].tolist())

    return sorted(keep, key=lambda i: -scores[i])


def main():
    torch.set_num_threads(2)

    test_boxes = np.array([
        [0, 0, 10, 10],
        [1, 1, 11, 11],
        [20, 20, 30, 30]
    ])

    assert nms_numpy(
        test_boxes, np.array([.9, .8, .7]), .5
    ) == [0, 2]

    print('PASS: NumPy NMS self-test')

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT

    categories = weights.meta['categories']
    preprocess = weights.transforms()

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        box_score_thresh=0.05,
        box_nms_thresh=1.0
    ).eval()

    images = {
        'astronaut': data.astronaut(),
        'chelsea': data.chelsea(),
        'coffee': data.coffee()
    }

    metrics = {
        'images': {},
        'latency_ms': {},
        'nms_match': True
    }

    experiments = {}

    for name, img in images.items():
        tensor = preprocess(
            torch.from_numpy(img.copy()).permute(2, 0, 1)
        )

        t0 = time.perf_counter()

        with torch.no_grad():
            result = model([tensor])[0]

        latency = (time.perf_counter()-t0)*1000

        boxes = result['boxes'].cpu().numpy()
        scores = result['scores'].cpu().numpy()
        labels = result['labels'].cpu().numpy()

        keep = own_batched_nms(
            boxes, scores, labels, IOU_T
        )

        tv_keep = batched_nms(
            result['boxes'],
            result['scores'],
            result['labels'],
            IOU_T
        ).cpu().tolist()

        matches = set(keep) == set(tv_keep)

        metrics['nms_match'] &= matches

        final = [
            i for i in keep if scores[i] >= SCORE_T
        ]

        detections = []

        vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        for i in final:
            label = categories[int(labels[i])]
            score = float(scores[i])

            detections.append({
                'label': label,
                'score': round(score, 3),
                'box': [
                    round(float(v), 1) for v in boxes[i]
                ]
            })

            x1, y1, x2, y2 = boxes[i].astype(int)

            cv2.rectangle(
                vis, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                vis, f'{label} {score:.2f}',
                (x1, max(15, y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                .5, (0, 255, 0), 1
            )

        metrics['images'][name] = detections
        metrics['latency_ms'][name] = round(latency, 1)

        cv2.imwrite(f'out/task7_{name}_detections.png', vis)

        experiments[name] = []

        for iou, score in (
            (.2, .5), (.5, .5), (.9, .5), (.5, .2)
        ):
            k = own_batched_nms(
                boxes, scores, labels, iou
            )

            experiments[name].append({
                'iou_threshold': iou,
                'score_threshold': score,
                'retained': sum(
                    scores[i] >= score for i in k
                )
            })

        print(
            f'{name}: latency={latency:.1f}ms '
            f'detections={len(final)} '
            f'nms_match={matches}'
        )

        for d in detections:
            print(d)

    with open('out/task7_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    with open('out/task7_nms_experiments.json', 'w') as f:
        json.dump(experiments, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
