"""Shared image preprocessing for ONNX inference."""
import numpy as np
from PIL import Image


def preprocess(img):
    img = img.convert('RGB').resize(
        (64, 64), Image.Resampling.BILINEAR
    )

    x = np.asarray(img, dtype=np.float32)/255.0
    x = (x-.5)/.5

    return x.transpose(2, 0, 1)[None].astype(np.float32)
