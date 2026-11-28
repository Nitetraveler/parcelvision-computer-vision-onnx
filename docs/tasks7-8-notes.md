# ParcelVision — Pretrained Detection and Deployment

Author: Tariq Hussain

## Task 7: Pretrained object detection

- Faster R-CNN uses region proposals and classification.
- MobileNetV3 provides a lightweight feature backbone.
- The pretrained detector uses the COCO category vocabulary.
- COCO classes do not include our synthetic parcel shape taxonomy.
- NMS suppresses overlapping lower-confidence boxes.
- Lower IoU thresholds produce more aggressive suppression.
- Lower confidence thresholds retain more candidate detections.
- NumPy NMS is compared against Torchvision batched NMS.
- Setting box_nms_thresh to 1.0 disables final box suppression,
  but region proposal NMS and detection limits still apply.

## Task 8: Model deployment

- ONNX provides a portable model representation.
- Opset 17 is used for export.
- Dynamic batch axes support multiple inference samples.
- ONNX Runtime uses CPUExecutionProvider.
- Numerical parity is measured against the PyTorch model.
- The API uses identical RGB preprocessing and normalisation.
- FastAPI provides health and multipart prediction endpoints.
- Invalid image uploads return HTTP 400.
- Incorrect multipart fields return HTTP 422.
- Docker runs the application under non-root UID 10001.
- The container includes an HTTP health check.
- Host port 8000 is bound to localhost for lab safety.
- Full API accuracy is measured using 450 validation requests.
- P50 and P95 latency describe end-to-end request performance.

The pinned API dependencies are retained for lab reproducibility.
A public production deployment would require a separate security
review, dependency updates, upload limits and access controls.
