"""ParcelVision shape classification REST API."""
import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError

from preprocessing import preprocess

MODEL_DIR = Path(__file__).resolve().parent/'model'

CLASSES = json.loads(
    (MODEL_DIR/'classes.json').read_text()
)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1

SESSION = ort.InferenceSession(
    str(MODEL_DIR/'shape_cnn.onnx'),
    sess_options=opts,
    providers=['CPUExecutionProvider']
)

app = FastAPI(
    title='ParcelVision shape classifier',
    version='1.0'
)


def softmax(x):
    exp = np.exp(x-np.max(x))
    return exp/exp.sum()


def classify_image(img):
    logits = SESSION.run(
        ['logits'], {'input': preprocess(img)}
    )[0][0]

    probs = softmax(logits)
    index = int(probs.argmax())

    return CLASSES[index], probs


async def read_image(file):
    try:
        raw = await file.read()

        img = Image.open(io.BytesIO(raw))
        img.load()

        return img.convert('RGB')

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail='Invalid image file'
        )


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'model': 'shape_cnn.onnx',
        'classes': CLASSES
    }


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    t0 = time.perf_counter()

    img = await read_image(file)

    label, probs = classify_image(img)

    return {
        'filename': file.filename,
        'class': label,
        'confidence': round(float(probs.max()), 4),
        'probabilities': {
            name: round(float(p), 4)
            for name, p in zip(CLASSES, probs)
        },
        'latency_ms': round(
            (time.perf_counter()-t0)*1000, 3
        )
    }


from hybrid import detect_parcels


@app.post('/detect')
async def detect(file: UploadFile = File(...)):
    img = await read_image(file)

    return detect_parcels(img, classify_image)
