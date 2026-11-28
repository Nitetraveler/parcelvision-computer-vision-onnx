"""Evaluate crop scale consistency for hybrid classification."""
import json
from collections import Counter

import cv2
import numpy as np
import onnxruntime as ort

from PIL import Image
from segmentation import segment, denoise
from shape_rules import box_iou
from app.preprocessing import preprocess

classes = json.load(open('models/classes.json'))
annotations = json.load(
    open('data/scenes/annotations.json')
)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1

session = ort.InferenceSession(
    'models/shape_cnn.onnx',
    sess_options=opts,
    providers=['CPUExecutionProvider']
)

sizes = (28, 32, 36, 40, 44, 48, 52)

correct = Counter()
confusions = {size: Counter() for size in sizes}
total = 0

for scene in annotations:
    img = cv2.imread(
        'data/scenes/noisy/' + scene['file']
    )

    mask, _ = segment(img)
    clean = denoise(img)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    used = set()

    for c in sorted(
        contours, key=cv2.contourArea, reverse=True
    ):
        if cv2.contourArea(c) < 150:
            continue

        x, y, w, h = cv2.boundingRect(c)

        candidates = [
            (box_iou([x, y, w, h], g['bbox']), j)
            for j, g in enumerate(scene['objects'])
            if j not in used
        ]

        iou, j = max(candidates, default=(0, -1))

        if iou < .5:
            continue

        used.add(j)

        expected = scene['objects'][j]['shape']
        total += 1

        crop = clean[y:y+h, x:x+w]

        for size in sizes:
            scale = size/max(w, h)

            nw = max(1, round(w*scale))
            nh = max(1, round(h*scale))

            resized = cv2.resize(
                crop, (nw, nh),
                interpolation=cv2.INTER_AREA
                if scale < 1 else cv2.INTER_LINEAR
            )

            canvas = np.full(
                (64, 64, 3), 85, dtype=np.uint8
            )

            ox = (64-nw)//2
            oy = (64-nh)//2

            canvas[oy:oy+nh, ox:ox+nw] = resized

            rgb = cv2.cvtColor(
                canvas, cv2.COLOR_BGR2RGB
            )

            inp = preprocess(Image.fromarray(rgb))

            logits = session.run(
                ['logits'], {'input': inp}
            )[0]

            predicted = classes[int(logits.argmax())]

            correct[size] += int(predicted == expected)

            confusions[size][
                f'{expected}->{predicted}'
            ] += 1

results = []

for size in sizes:
    row = {
        'object_size_px': size,
        'samples': total,
        'correct': correct[size],
        'shape_acc': round(correct[size]/total, 4),
        'confusions': dict(confusions[size])
    }

    results.append(row)

    print(
        f'Object size={size:2d}px '
        f'correct={correct[size]:3d}/{total} '
        f'accuracy={correct[size]/total:.2%}'
    )

with open('out/challenge_scale_experiments.json', 'w') as f:
    json.dump(results, f, indent=2)

print('PASS: Scale experiment completed')
