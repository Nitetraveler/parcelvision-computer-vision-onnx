# ParcelVision Reproduction Guide

Author: Tariq Hussain

## 1. Environment

Tested on Ubuntu 24.04.5 LTS with Python 3.12.3,
two CPU cores, approximately 8 GB RAM and Docker.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install pip==24.0 wheel
    python -m pip install -r requirements.txt
    python -m pip check

    export OMP_NUM_THREADS=2
    export MKL_NUM_THREADS=2
    export OPENBLAS_NUM_THREADS=2

## 2. Dataset generation

    python gen_dataset.py
    python inspect_image.py
    python dataset_stats.py

## 3. Classical computer vision

    python task2_preprocess.py
    python task3_detect.py --set clean
    python task3_detect.py --set noisy

## 4. Feature matching and homography

    python task4_label.py

The final implementation includes ECC refinement.

## 5. Motion tracking

    python task5_make_video.py
    python task5_count.py

## 6. CNN training

    python task6_train.py

The final training schedule is 24 epochs.
The original six-epoch baseline is preserved under evidence.

## 7. Pretrained object detection

    python task7_pretrained.py

Internet access is required for the initial weight download.

## 8. ONNX export

    python task8_export.py
    mkdir -p app/model
    cp models/shape_cnn.onnx models/classes.json app/model/

## 9. Container deployment

    sudo docker build -t shape-api:1.1 app/
    sudo docker run -d --name shape-api \
        -p 127.0.0.1:8000:8000 shape-api:1.1

## 10. API examples

    curl --noproxy '*' http://127.0.0.1:8000/health

    curl --noproxy '*' \
        -F file=@data/samples/square_0.png \
        http://127.0.0.1:8000/predict

    curl --noproxy '*' \
        -F file=@data/scenes/noisy/scene_000.png \
        http://127.0.0.1:8000/detect

## 11. Evaluation

    python task8_api_eval.py
    python challenge_eval.py
    python challenge_scale_experiment.py
    python task9_quantize.py
    python validate.py

## 12. Portfolio generation

    python -m pip install -r requirements-portfolio.txt
    python generate_portfolio.py

## 13. Integrity verification

Verify submitted artifacts before regenerating results:

    sha256sum -c evidence/SHA256SUMS

Regeneration may change model files, metrics and timing results.

## 14. Cleanup

After submission and grading:

    sudo docker stop shape-api
    sudo docker rm shape-api

Preserve the project, models and evidence until grading is complete.
