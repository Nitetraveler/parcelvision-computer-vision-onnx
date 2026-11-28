# ParcelVision — Challenge and Model Optimisation

Author: Tariq Hussain

## Hybrid detection challenge

The /detect endpoint combines classical localisation with
CNN-based shape classification.

Pipeline:
1. Decode the uploaded RGB image.
2. Apply median denoising.
3. Segment parcels using HSV saturation and Otsu thresholding.
4. Apply morphological opening and closing.
5. Extract external contours.
6. Reject contours below the minimum area.
7. Estimate colour using hue voting.
8. Extract padded square parcel crops.
9. Classify shape using the ONNX CNN.
10. Return bounding boxes, colours, shapes and confidence.

The hybrid detector is evaluated on all 40 noisy scenes.
One-to-one matching uses a bounding-box IoU threshold of 0.5.

Scene crops differ from the original classification dataset.
This domain shift can affect neural classification accuracy.

## Optional dynamic INT8 quantisation

Dynamic weight quantisation is applied to MatMul/Gemm operators.
Convolution operators remain in floating-point precision.

This is partial INT8 quantisation rather than full INT8 conversion.

The original FP32 ONNX model remains unchanged and deployed.
Both models are evaluated on all 450 validation images.

Measured model size, accuracy, prediction agreement and latency
are recorded in out/task9_quantization_metrics.json.

## Deployment

Original baseline image: shape-api:1.0
Hybrid challenge image: shape-api:1.1

Both deployments use a non-root application account.
The API is bound to localhost port 8000.

## Known limitations

The synthetic dataset does not represent all real-world conditions.
The pretrained COCO detector can produce false positives.
The Chelsea image produced an additional carrot detection.
Quantisation may not improve latency on every CPU.
The API is intended for controlled local laboratory use.
