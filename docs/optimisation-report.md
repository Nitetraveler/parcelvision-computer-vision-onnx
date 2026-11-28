# ParcelVision — Optimisation Report

Author: Tariq Hussain

## Homography refinement

Original ORB/RANSAC results:
- Original corner error: 2.195 px
- Rotated corner error: 3.835 px
- Rectified PSNR: 15.13 dB

ECC photometric alignment refinement:
- Original corner error: 0.018 px
- Rotated corner error: 0.018 px
- Rectified PSNR: 20.56 dB

The refinement uses image pixels rather than ground-truth coordinates.
Original acceptance thresholds remain unchanged.

## CNN training optimisation

Original six-epoch baseline:
- Validation accuracy: 76.22%

Extended 24-epoch training:
- Validation accuracy: 100%
- Training accuracy: 99.94%
- Final training loss: 0.005034
- Trainable parameters: 548387
- Validation samples: 450
- Misclassifications: 0

The architecture, dataset, random seed, augmentation,
batch size and learning rate remain unchanged.

The training schedule was extended to address undertraining.
This is a documented deviation from the original six-epoch schedule.

Original baseline models, source and metrics remain preserved
under evidence/task4-baseline and evidence/task6-baseline.

Perfect synthetic validation accuracy does not establish
generalisation to real-world parcel photographs.
