#!/usr/bin/env python3
import argparse
import json
import time
import cv2
import numpy as np

from segmentation import denoise, segment
from shape_rules import box_iou, classify_colour, classify_shape

MIN_AREA = 150
MM_PER_PX = 0.8


def detect(img):
    mask, _ = segment(img)
    hsv = cv2.cvtColor(denoise(img), cv2.COLOR_BGR2HSV)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    dets = []

    for c in contours:
        area = cv2.contourArea(c)

        if area < MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(c)

        dets.append({
            'bbox': [int(x), int(y), int(w), int(h)],
            'shape': classify_shape(c),
            'colour': classify_colour(hsv, c),
            'area_px': float(area),
            'area_mm2': round(float(area) * MM_PER_PX ** 2, 1)
        })

    return dets


def match(preds, gts, thr=0.5):
    used = set()
    tp = shape_ok = colour_ok = 0

    for p in sorted(preds, key=lambda d: -d['area_px']):
        best, best_j = 0.0, -1

        for j, g in enumerate(gts):
            if j not in used:
                iou = box_iou(p['bbox'], g['bbox'])
                if iou > best:
                    best, best_j = iou, j

        if best >= thr:
            used.add(best_j)
            tp += 1
            shape_ok += int(p['shape'] == gts[best_j]['shape'])
            colour_ok += int(p['colour'] == gts[best_j]['colour'])

    return tp, shape_ok, colour_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=['clean', 'noisy'], default='clean')
    args = ap.parse_args()

    t = box_iou([0, 0, 10, 10], [5, 5, 10, 10])

    assert abs(t - 25 / 175) < 1e-6
    assert box_iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0

    print(f'box_iou self-test passed ({t:.4f})')

    ann = json.load(open('data/scenes/annotations.json'))

    n_gt = n_pred = tp = s_ok = c_ok = 0
    times, all_preds = [], []

    for a in ann:
        img = cv2.imread(f"data/scenes/{args.set}/{a['file']}")

        t0 = time.perf_counter()
        dets = detect(img)
        times.append((time.perf_counter() - t0) * 1000)

        r = match(dets, a['objects'])

        n_gt += len(a['objects'])
        n_pred += len(dets)

        tp += r[0]
        s_ok += r[1]
        c_ok += r[2]

        all_preds.append({
            'file': a['file'],
            'detections': dets
        })

        if a['file'] == 'scene_000.png':
            vis = img.copy()

            for d in dets:
                x, y, w, h = d['bbox']

                cv2.rectangle(
                    vis, (x, y), (x + w, y + h),
                    (255, 255, 255), 2
                )

                cv2.putText(
                    vis, f"{d['colour']} {d['shape']}",
                    (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1
                )

            cv2.imwrite(f'out/task3_{args.set}_scene000.png', vis)

    metrics = {
        'set': args.set,
        'scenes': len(ann),
        'gt': n_gt,
        'pred': n_pred,
        'tp': tp,
        'precision': round(tp / n_pred, 4) if n_pred else 0.0,
        'recall': round(tp / n_gt, 4) if n_gt else 0.0,
        'shape_acc': round(s_ok / tp, 4) if tp else 0.0,
        'colour_acc': round(c_ok / tp, 4) if tp else 0.0,
        'ms_per_image': round(float(np.mean(times)), 2)
    }

    with open(f'out/task3_{args.set}_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    with open(f'out/task3_{args.set}_predictions.json', 'w') as f:
        json.dump(all_preds, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
