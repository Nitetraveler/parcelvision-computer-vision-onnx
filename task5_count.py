#!/usr/bin/env python3
import argparse
import json
import time
import cv2

from tracker import CentroidTracker

WARMUP = 15
MIN_AREA = 200


def evaluate(warmup=WARMUP, save_preview=True):
    gt = json.load(open('data/belt_gt.json'))

    tracker = CentroidTracker(line_x=gt['line_x'])

    mog = cv2.createBackgroundSubtractorMOG2(
        history=200,
        varThreshold=32,
        detectShadows=False
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    cap = cv2.VideoCapture('data/belt.avi')
    assert cap.isOpened()

    frames = 0
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        fg = mog.apply(frame)
        index = frames
        frames += 1

        if index < warmup:
            continue

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        centroids = []

        for c in contours:
            if cv2.contourArea(c) < MIN_AREA:
                continue

            m = cv2.moments(c)

            if m['m00'] > 0:
                centroids.append((
                    int(m['m10']/m['m00']),
                    int(m['m01']/m['m00'])
                ))

        previous = tracker.count
        tracker.update(centroids)

        if tracker.count != previous:
            print(f'frame={index} counted={tracker.count}')

        if index == 100 and save_preview:
            cv2.imwrite('out/task5_fgmask_f100.png', fg)

    cap.release()

    elapsed = time.perf_counter()-t0

    return {
        'frames': frames,
        'counted': tracker.count,
        'ground_truth': gt['parcels'],
        'tracks_created': tracker.next_id,
        'processing_fps': round(frames/elapsed, 1)
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--warmup', type=int, default=WARMUP)
    args = ap.parse_args()

    test = CentroidTracker(line_x=100)

    for x in range(80, 126, 5):
        test.update([(x, 50)])

    assert test.count == 1
    assert test.next_id == 1

    print('PASS: Centroid tracker self-test')

    metrics = evaluate(
        args.warmup,
        save_preview=args.warmup == WARMUP
    )

    path = (
        'out/task5_metrics.json'
        if args.warmup == WARMUP
        else f'out/task5_warmup{args.warmup}_experiment.json'
    )

    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
