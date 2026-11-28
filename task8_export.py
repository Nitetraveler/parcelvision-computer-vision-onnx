#!/usr/bin/env python3
import glob
import json
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from PIL import Image
from model import ShapeCNN


def preprocess(path):
    with Image.open(path) as img:
        img = img.convert('RGB').resize(
            (64, 64), Image.Resampling.BILINEAR
        )

        x = np.asarray(img, dtype=np.float32)/255.0

    x = (x-.5)/.5

    return x.transpose(2, 0, 1).astype(np.float32)


def benchmark(fn, warmup=10, repeats=200):
    for _ in range(warmup):
        fn()

    t0 = time.perf_counter()

    for _ in range(repeats):
        fn()

    return (time.perf_counter()-t0)*1000/repeats


def main():
    torch.set_num_threads(2)

    classes = json.load(open('models/classes.json'))

    model = ShapeCNN(len(classes))

    model.load_state_dict(
        torch.load(
            'models/shape_cnn.pt',
            map_location='cpu',
            weights_only=True
        )
    )

    model.eval()

    path = 'models/shape_cnn.onnx'

    torch.onnx.export(
        model,
        torch.randn(1, 3, 64, 64),
        path,
        input_names=['input'],
        output_names=['logits'],
        dynamic_axes={
            'input': {0: 'batch'},
            'logits': {0: 'batch'}
        },
        opset_version=17
    )

    onnx.checker.check_model(onnx.load(path))

    print('PASS: ONNX model checker')

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        path,
        sess_options=opts,
        providers=['CPUExecutionProvider']
    )

    files = sorted(glob.glob(
        'data/cls/val/*/*.png'
    ))[::7]

    batch = np.stack([
        preprocess(p) for p in files
    ])

    with torch.no_grad():
        pt = model(torch.from_numpy(batch)).numpy()

    ox = session.run(
        ['logits'], {'input': batch}
    )[0]

    diff = float(np.max(np.abs(pt-ox)))

    agree = float(np.mean(
        pt.argmax(1) == ox.argmax(1)
    ))

    x = batch[:1]
    tx = torch.from_numpy(x)

    with torch.no_grad():
        torch_ms = benchmark(lambda: model(tx))

    ort_ms = benchmark(
        lambda: session.run(
            ['logits'], {'input': x}
        )
    )

    metrics = {
        'max_abs_diff': diff,
        'argmax_agreement': agree,
        'torch_ms': round(torch_ms, 3),
        'ort_ms': round(ort_ms, 3)
    }

    with open('out/task8_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print('Compared validation samples:', len(files))
    print('Execution providers:', session.get_providers())
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
