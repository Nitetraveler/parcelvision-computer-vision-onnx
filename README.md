# ParcelVision — Computer Vision, Deep Learning and ONNX

**Author: Tariq Hussain**

An end-to-end CPU-based computer vision engineering project
combining classical image processing, motion tracking, deep
learning, pretrained object detection, ONNX inference,
model quantisation and containerised REST API deployment.

![Architecture](portfolio/architecture/01-system-architecture.png)

## Completion status

- Eight main tasks completed.
- Local main validation: 11/11 checks passed.
- Mandatory hybrid detection challenge passed.
- Optional partial INT8 quantisation completed.
- API regression, security and model integrity checks passed.
- 28 measured portfolio graphics generated.

## Measured performance

| Metric | Actual result |
|---|---:|
| Training images | 1,800 |
| Validation images | 450 |
| Annotated scenes | 40 |
| Annotated parcels | 189 |
| Segmentation mean IoU | 98.93% |
| Median denoising PSNR | 33.61 dB |
| Noisy detection precision | 100.00% |
| Noisy detection recall | 100.00% |
| Homography corner error | 0.018 px |
| Rotated homography error | 0.018 px |
| Parcels counted | 5/5 |
| Tracking throughput | 249.5 FPS |
| CNN parameters | 548,387 |
| CNN validation accuracy | 100.00% |
| NMS agreement | True |
| ONNX prediction agreement | 100.00% |
| PyTorch inference | 2.131 ms |
| ONNX inference | 0.845 ms |
| API validation accuracy | 100.00% |
| API P50 latency | 6.54 ms |
| API P95 latency | 13.35 ms |
| Hybrid precision | 100.00% |
| Hybrid recall | 100.00% |
| Hybrid colour accuracy | 100.00% |
| Hybrid shape accuracy | 67.72% |
| INT8 storage reduction | 71.52% |
| INT8 validation accuracy | 100.00% |
| Quantisation accuracy loss | 0.0 pp |

## Classical computer vision

![Segmentation](portfolio/visuals/01-segmentation-pipeline.png)

![Classical detection](portfolio/visuals/02-classical-detection.png)

## Feature matching and perspective rectification

![Homography](portfolio/visuals/03-homography-rectification.png)

![Homography benchmark](portfolio/charts/06-homography-improvement.png)

## Video motion tracking

![Tracking throughput](portfolio/charts/07-tracking-throughput.png)

![Foreground mask](portfolio/visuals/07-motion-foreground.png)

## CNN training

![CNN architecture](portfolio/architecture/02-cnn-architecture.png)

![Learning curves](portfolio/charts/08-cnn-learning-curves.png)

![Training loss](portfolio/charts/09-cnn-training-loss.png)

![Confusion matrix](portfolio/charts/12-confusion-final.png)

## Pretrained object detection

![Pretrained detections](portfolio/visuals/04-pretrained-detections.png)

The Faster R-CNN detector uses pretrained COCO weights.
The Chelsea image produced a likely false positive.

## ONNX inference and REST API

![ONNX performance](portfolio/charts/14-onnx-speedup.png)

![API latency](portfolio/charts/15-api-latency.png)

The FastAPI application runs in Docker as a non-root user
and is bound to localhost port 8000.

## Hybrid detection challenge

![Hybrid architecture](portfolio/architecture/03-hybrid-detection.png)

![Detector comparison](portfolio/charts/05-detector-comparison.png)

![Hybrid detection](portfolio/visuals/05-hybrid-comparison.png)

The deployed hybrid detector achieved 100% localisation
precision and recall. Shape classification is affected
by crop-domain shift.

### Exploratory scale experiment

The best observed crop size was 28 pixels,
with 100.00% shape accuracy on the existing
evaluation scenes.

This is exploratory evaluation, not independent test accuracy.
The validated deployed preprocessing remains unchanged.

![Scale experiment](portfolio/charts/18-hybrid-scale-experiment.png)

## Optional model quantisation

![Model storage](portfolio/charts/16-quantization-storage.png)

![Quantisation latency](portfolio/charts/17-quantization-latency.png)

Dynamic INT8 weight quantisation targets MatMul/Gemm operators.
Convolutions remain floating point.

## Technology stack

- Ubuntu 24.04 LTS and Python 3.12
- PyTorch and Torchvision CPU
- OpenCV, NumPy, scikit-image and scikit-learn
- ONNX and ONNX Runtime
- FastAPI and Docker
- Matplotlib

## Repository structure

    data/           Synthetic datasets and conveyor video
    models/         PyTorch, ONNX and partial INT8 models
    app/            Containerised REST API
    out/            Metrics, predictions and detection images
    docs/           Technical reports and reproduction guide
    evidence/       Execution logs and original baselines
    portfolio/      Charts, galleries and architecture diagrams

## Reproduction and validation

See [Reproduction guide](docs/reproduction-guide.md).

With the API running:

    python validate.py

Expected local result: 11/11 checks passed.

## Integrity verification

    sha256sum -c evidence/SHA256SUMS

## Engineering decisions and limitations

- The six-epoch CNN baseline achieved 76.22% accuracy.
- Training was extended to 24 epochs to meet the accuracy target.
- ECC refinement improved the original ORB/RANSAC homography.
- Original baselines are preserved under evidence.
- Hybrid shape accuracy remains below classical shape accuracy.
- Quantisation is partial INT8, not full-network conversion.
- Synthetic validation does not establish real-world generalisation.
- Historical dependency pins require review before production use.
- Third-party sample images and pretrained weights retain their
  respective ownership and applicable terms.
- Local validation does not establish an external auto-grader score.

## Author

Tariq Hussain
