# Hybrid Crop Scale Optimisation

Author: Tariq Hussain

## Objective

Investigate the effect of object scale on CNN shape
classification within the hybrid detection pipeline.

## Measured results

| Object size | Correct | Total | Accuracy |
|---|---:|---:|---:|
| 28 px | 189 | 189 | 100.00% |
| 32 px | 189 | 189 | 100.00% |
| 36 px | 189 | 189 | 100.00% |
| 40 px | 187 | 189 | 98.94% |
| 44 px | 168 | 189 | 88.89% |
| 48 px | 150 | 189 | 79.37% |
| 52 px | 124 | 189 | 65.61% |

## Findings

The deployed hybrid classifier achieved 67.72% shape
accuracy. Scale-normalised experimental crops achieved
100% accuracy at 28, 32 and 36 pixels.

The best observed improvement was 32.28 percentage points.

The results support the hypothesis that object scale
and crop-domain shift affect CNN classification.

## Deployment decision

The validated API remains unchanged to preserve the
successful acceptance-tested configuration.

The experiment uses existing evaluation scenes and
does not establish independent generalisation accuracy.

A future deployment should validate scale normalisation
on newly generated scenes before promotion.

## Evidence

- out/challenge_scale_experiments.json
- evidence/challenge-scale-experiment.log
- portfolio/charts/18-hybrid-scale-experiment.png
- challenge_scale_experiment.py
