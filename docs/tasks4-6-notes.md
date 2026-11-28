# ParcelVision — Matching, Tracking and Deep Learning

Author: Tariq Hussain

## Task 4: Feature matching

- ORB combines oriented FAST keypoints and rotated BRIEF descriptors.
- Binary descriptors are compared using Hamming distance.
- Lowe's ratio test rejects ambiguous nearest-neighbour matches.
- A strict ratio can reduce the number of valid correspondences.
- A loose ratio can admit more incorrect correspondences.
- RANSAC estimates a homography while rejecting outliers.
- Inverse perspective warping rectifies a distorted planar label.
- The rotated-scene experiment evaluates orientation robustness.

## Task 5: Motion tracking

- MOG2 models the background and identifies moving foreground objects.
- Warmup allows the background model to stabilise.
- Morphological operations remove small foreground artefacts.
- Image moments provide object centroids.
- Nearest-centroid association maintains track identities.
- Each track contributes at most one count when crossing the line.
- Missed-frame tolerance supports temporary detection failures.
- Greedy centroid association can struggle with overlapping objects.

## Task 6: CNN classification

- Convolutions learn spatial image features.
- Pooling progressively reduces spatial resolution.
- ReLU introduces nonlinearity.
- Data augmentation improves robustness to orientation and brightness.
- Dropout regularises the fully connected classifier.
- Cross-entropy trains the model from class logits.
- Adam optimises the trainable parameters.
- The validation confusion matrix reveals class-specific errors.
- The model contains exactly 548387 trainable parameters.
- Training uses CPU only, six epochs and a fixed random seed.

Measured results and experiments are preserved in out/ and evidence/.
