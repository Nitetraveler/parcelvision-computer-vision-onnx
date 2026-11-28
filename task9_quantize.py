#!/usr/bin/env python3
"""Optional dynamic INT8 quantisation benchmark."""
import glob
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from PIL import Image
from onnxruntime.quantization import (
    quantize_dynamic,
    QuantType
)

SOURCE = 'models/shape_cnn.onnx'
TARGET = 'models/shape_cnn_int8.onnx'

quantize_dynamic(
    model_input=SOURCE,
    model_output=TARGET,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=['MatMul', 'Gemm']
)

onnx.checker.check_model(onnx.load(TARGET))

print('PASS: Quantised ONNX model checker')

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1

fp32 = ort.InferenceSession(
    SOURCE,
    sess_options=opts,
    providers=['CPUExecutionProvider']
)

int8 = ort.InferenceSession(
    TARGET,
    sess_options=opts,
    providers=['CPUExecutionProvider']
)

classes = json.load(open('models/classes.json'))

files = sorted(glob.glob('data/cls/val/*/*.png'))

assert len(files) == 450

correct_fp32 = correct_int8 = agreement = 0

sample = None

for path in files:
    with Image.open(path) as img:
        img = img.convert('RGB').resize(
            (64, 64), Image.Resampling.BILINEAR
        )

        x = np.asarray(img, dtype=np.float32)/255.0

    x = ((x-.5)/.5).transpose(2, 0, 1)[None]
    x = x.astype(np.float32)

    expected = classes.index(Path(path).parent.name)

    p = int(fp32.run(
        ['logits'], {'input': x}
    )[0].argmax())

    q = int(int8.run(
        ['logits'], {'input': x}
    )[0].argmax())

    correct_fp32 += int(p == expected)
    correct_int8 += int(q == expected)
    agreement += int(p == q)

    if sample is None:
        sample = x


def benchmark(session, repeats=200):
    for _ in range(10):
        session.run(['logits'], {'input': sample})

    t0 = time.perf_counter()

    for _ in range(repeats):
        session.run(['logits'], {'input': sample})

    return (time.perf_counter()-t0)*1000/repeats


size_fp32 = Path(SOURCE).stat().st_size
size_int8 = Path(TARGET).stat().st_size

ms_fp32 = benchmark(fp32)
ms_int8 = benchmark(int8)

metrics = {
    'method': 'dynamic INT8 MatMul/Gemm',
    'samples': len(files),
    'fp32_bytes': size_fp32,
    'int8_bytes': size_int8,
    'size_reduction_pct': round(
        100*(1-size_int8/size_fp32), 2
    ),
    'fp32_accuracy': round(
        correct_fp32/len(files), 4
    ),
    'int8_accuracy': round(
        correct_int8/len(files), 4
    ),
    'prediction_agreement': round(
        agreement/len(files), 4
    ),
    'accuracy_drop_pp': round(
        100*(correct_fp32-correct_int8)/len(files), 4
    ),
    'fp32_ms': round(ms_fp32, 3),
    'int8_ms': round(ms_int8, 3),
    'speedup': round(ms_fp32/ms_int8, 3)
}

with open('out/task9_quantization_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
