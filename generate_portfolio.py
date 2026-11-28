#!/usr/bin/env python3
"""Generate ParcelVision portfolio from measured lab results.

Author: Tariq Hussain
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'out'
PORT = ROOT/'portfolio'

AUTHOR = 'Tariq Hussain'
BLUE = '#2563eb'
GREEN = '#059669'
NAVY = '#14243b'
ORANGE = '#d97706'
GRAY = '#64748b'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.labelcolor': NAVY,
    'text.color': NAVY
})


def load(name):
    return json.loads((OUT/name).read_text())


def save(fig, name):
    path = PORT/name
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.text(
        .02, .015,
        f'ParcelVision | Author: {AUTHOR} | Measured lab results',
        fontsize=9, color=GRAY
    )

    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    print('CREATED:', path.relative_to(ROOT))


def bars(name, title, labels, values, ylabel,
         suffix='', colors=None, limit=None):

    fig, ax = plt.subplots(figsize=(10, 5.5))

    b = ax.bar(
        labels, values,
        color=colors or [BLUE]*len(values),
        width=.58
    )

    ax.bar_label(
        b,
        labels=[f'{v:.2f}{suffix}' for v in values],
        padding=5
    )

    ax.set_title(title, pad=20)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)

    ax.set_ylim(
        0, limit if limit else max(values)*1.23
    )

    fig.tight_layout(rect=[0, .05, 1, 1])
    save(fig, 'charts/'+name+'.png')


t1 = load('task1_stats.json')
t2 = load('task2_metrics.json')
t3c = load('task3_clean_metrics.json')
t3n = load('task3_noisy_metrics.json')
t4 = load('task4_metrics.json')
t5 = load('task5_metrics.json')
t6 = load('task6_metrics.json')
t7 = load('task7_metrics.json')
t8 = load('task8_metrics.json')
api = load('task8_api_metrics.json')
ch = load('challenge_metrics.json')
q = load('task9_quantization_metrics.json')

base4 = json.loads(
    (ROOT/'evidence/task4-baseline/task4_metrics.json')
    .read_text()
)

base6 = json.loads(
    (ROOT/'evidence/task6-baseline/task6_metrics.json')
    .read_text()
)

classes = json.loads(
    (ROOT/'models/classes.json').read_text()
)

# 01 — Dataset distribution
bars(
    '01-dataset-shapes',
    'Synthetic Scene Object Distribution',
    list(t1['by_shape']),
    list(t1['by_shape'].values()),
    'Object count',
    colors=[BLUE, GREEN, ORANGE]
)

bars(
    '02-dataset-colours',
    'Synthetic Parcel Colour Distribution',
    list(t1['by_colour']),
    list(t1['by_colour'].values()),
    'Object count',
    colors=[
        {'red':'#dc2626','green':GREEN,'blue':BLUE}[c]
        for c in t1['by_colour']
    ]
)

# 03 — Denoising
bars(
    '03-denoising-psnr',
    'Denoising Quality Comparison',
    ['Noisy input', 'Gaussian', 'Median'],
    [t2['psnr_noisy'], t2['psnr_gauss'], t2['psnr_median']],
    'PSNR (dB)',
    colors=[GRAY, BLUE, GREEN]
)

bars(
    '04-edge-recall',
    'Grayscale vs HSV Saturation Edge Recall',
    ['Grayscale', 'HSV saturation'],
    [100*t2['edge_recall_gray'], 100*t2['edge_recall_sat']],
    'Recall (%)', '%',
    [GRAY, GREEN], 115
)

# 05 — Classical and hybrid detector comparison
keys = ['precision','recall','shape_acc','colour_acc']

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(4)
width = .25

for offset, name, metrics, color in [
    (-width, 'Classical clean', t3c, BLUE),
    (0, 'Classical noisy', t3n, GRAY),
    (width, 'Hybrid noisy', ch, GREEN)
]:
    b = ax.bar(
        x+offset,
        [100*metrics[k] for k in keys],
        width, label=name, color=color
    )
    ax.bar_label(b, fmt='%.1f', fontsize=9, padding=3)

ax.set_xticks(
    x, ['Precision','Recall','Shape accuracy','Colour accuracy']
)
ax.set_ylim(0, 120)
ax.set_ylabel('Performance (%)')
ax.set_title('Classical and Hybrid Detection Comparison')
ax.legend(loc='lower left')
ax.grid(axis='y', alpha=.15)

fig.tight_layout(rect=[0,.05,1,1])
save(fig, 'charts/05-detector-comparison.png')

# 06 — Homography improvement
fig, ax = plt.subplots(figsize=(10, 5.5))

x = np.arange(2)

for offset, name, metrics, color in [
    (-.18, 'ORB/RANSAC baseline', base4, GRAY),
    (.18, 'ECC refinement', t4, GREEN)
]:
    values = [
        metrics['mean_corner_error_px'],
        metrics['rotated_mean_corner_error_px']
    ]

    b = ax.bar(x+offset, values, .36, label=name, color=color)
    ax.bar_label(b, fmt='%.3f', padding=4)

ax.axhline(
    3, linestyle='--', color=ORANGE,
    label='Acceptance threshold'
)
ax.set_xticks(x, ['Original scene', 'Rotated scene'])
ax.set_ylabel('Mean corner error (px)')
ax.set_ylim(0, 4.6)
ax.set_title('Homography Accuracy Before and After Refinement')
ax.legend()

fig.tight_layout(rect=[0,.05,1,1])
save(fig, 'charts/06-homography-improvement.png')

# 07 — Tracking
bars(
    '07-tracking-throughput',
    'Video Processing Throughput',
    ['Source video', 'Tracking pipeline'],
    [20, t5['processing_fps']],
    'Frames per second',
    colors=[GRAY, GREEN]
)

# 08 — CNN learning curve
history = t6['history']

fig, ax = plt.subplots(figsize=(11, 6))

epochs = [r['epoch'] for r in history]

ax.plot(
    epochs,
    [100*r['train_acc'] for r in history],
    label='Training accuracy',
    color=BLUE, linewidth=2
)

ax.plot(
    epochs,
    [100*r['val_acc'] for r in history],
    label='Validation accuracy',
    color=GREEN, linewidth=2.5
)

ax.axhline(
    95, color=ORANGE, linestyle='--',
    label='Acceptance target'
)

ax.axvline(
    6, color=GRAY, linestyle=':',
    label='Original training schedule'
)

ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 105)
ax.set_title('CNN Training and Validation Learning Curves')
ax.legend(loc='lower right')
ax.grid(alpha=.15)

fig.tight_layout(rect=[0,.05,1,1])
save(fig, 'charts/08-cnn-learning-curves.png')

# 09 — CNN loss
fig, ax = plt.subplots(figsize=(10, 5.5))

ax.plot(
    epochs,
    [r['loss'] for r in history],
    color=BLUE, linewidth=2.5
)

ax.set_title('CNN Cross-Entropy Training Loss')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.grid(alpha=.15)

fig.tight_layout(rect=[0,.05,1,1])
save(fig, 'charts/09-cnn-training-loss.png')

# 10 — Accuracy improvement
bars(
    '10-cnn-accuracy-improvement',
    'CNN Accuracy: Baseline vs Extended Training',
    ['Six epochs', 'Required', '24 epochs'],
    [100*base6['val_acc'],95,100*t6['val_acc']],
    'Validation accuracy (%)',
    '%', [GRAY, ORANGE, GREEN], 115
)

# 11 and 12 — Confusion matrices
for name, metrics, title in [
    ('11-confusion-baseline',base6,'Baseline Confusion Matrix'),
    ('12-confusion-final',t6,'Final CNN Confusion Matrix')
]:
    cm = np.array(metrics['confusion_matrix'])

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.imshow(cm, cmap='Blues', vmin=0, vmax=150)

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j, i, str(cm[i,j]),
                ha='center', va='center',
                fontsize=20,
                color='white' if cm[i,j]>75 else NAVY
            )

    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('Actual class')
    ax.set_title(title)

    fig.tight_layout(rect=[0,.05,1,1])
    save(fig, 'charts/'+name+'.png')

# 13 — Pretrained detector latency
bars(
    '13-pretrained-detector-latency',
    'Faster R-CNN CPU Inference Latency',
    list(t7['latency_ms']),
    list(t7['latency_ms'].values()),
    'Latency (ms)',
    colors=[BLUE, GREEN, ORANGE]
)

# 14 — ONNX inference
bars(
    '14-onnx-speedup',
    'PyTorch vs ONNX Runtime Inference',
    ['PyTorch','ONNX Runtime'],
    [t8['torch_ms'],t8['ort_ms']],
    'Mean inference latency (ms)',
    colors=[GRAY,GREEN]
)

# 15 — API latency
bars(
    '15-api-latency',
    'REST API End-to-End Latency',
    ['Predict P50','Predict P95','Detect P50','Detect P95'],
    [api['p50_ms'],api['p95_ms'],ch['p50_ms'],ch['p95_ms']],
    'Latency (ms)',
    colors=[BLUE,BLUE,GREEN,GREEN]
)

# 16 — Quantised model storage
bars(
    '16-quantization-storage',
    'FP32 vs Partial INT8 Model Storage',
    ['FP32','Partial INT8'],
    [q['fp32_bytes']/1024**2,q['int8_bytes']/1024**2],
    'Model size (MiB)',
    colors=[GRAY,GREEN]
)

# 17 — Quantised model latency
bars(
    '17-quantization-latency',
    'FP32 vs Partial INT8 Inference Latency',
    ['FP32','Partial INT8'],
    [q['fp32_ms'],q['int8_ms']],
    'Latency (ms)',
    colors=[GRAY,GREEN]
)

# 18 — Crop-scale experiment
scale = load('challenge_scale_experiments.json')

bars(
    '18-hybrid-scale-experiment',
    'Exploratory Hybrid Crop Scale Experiment',
    [str(r['object_size_px'])+' px' for r in scale],
    [100*r['shape_acc'] for r in scale],
    'Shape accuracy (%)',
    '%', [BLUE]*len(scale), 115
)

# Actual image galleries
def gallery(name, title, items, columns=2):
    rows = (len(items)+columns-1)//columns

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(columns*5.5, rows*4.2),
        squeeze=False
    )

    for ax in axes.flat:
        ax.axis('off')

    for ax, (caption, filename) in zip(axes.flat, items):
        with Image.open(ROOT/filename) as img:
            ax.imshow(img.copy())

        ax.set_title(caption, fontsize=11)
        ax.axis('off')

    fig.suptitle(title, fontsize=17, fontweight='bold')
    fig.tight_layout(rect=[0,.05,1,.94])

    save(fig, 'visuals/'+name+'.png')


gallery(
    '01-segmentation-pipeline',
    'Image Segmentation and Edge Detection',
    [
        ('Clean scene','data/scenes/clean/scene_000.png'),
        ('Noisy scene','data/scenes/noisy/scene_000.png'),
        ('Ground truth mask','data/scenes/masks/scene_000.png'),
        ('Predicted mask','out/task2_mask.png'),
        ('Grayscale edges','out/task2_edges_gray.png'),
        ('Saturation edges','out/task2_edges_sat.png')
    ]
)

gallery(
    '02-classical-detection',
    'Classical Parcel Detection',
    [
        ('Clean detection','out/task3_clean_scene000.png'),
        ('Noisy detection','out/task3_noisy_scene000.png')
    ]
)

gallery(
    '03-homography-rectification',
    'Feature Matching and Perspective Rectification',
    [
        ('Label template','out/task4_template.png'),
        ('Distorted scene','out/task4_scene.png'),
        ('Located label','out/task4_located.png'),
        ('Rectified label','out/task4_rectified.png')
    ]
)

gallery(
    '04-pretrained-detections',
    'Pretrained COCO Object Detection',
    [
        ('Astronaut','out/task7_astronaut_detections.png'),
        ('Chelsea','out/task7_chelsea_detections.png'),
        ('Coffee','out/task7_coffee_detections.png')
    ],
    columns=3
)

gallery(
    '05-hybrid-comparison',
    'Classical vs Hybrid Scene Detection',
    [
        ('Classical detector','out/task3_noisy_scene000.png'),
        ('Hybrid detector','out/challenge_scene000.png')
    ]
)

gallery(
    '06-classification-samples',
    'Synthetic CNN Classification Samples',
    [
        (f'{c.title()} sample {i}',
         f'data/samples/{c}_{i}.png')
        for c in classes for i in range(3)
    ],
    columns=3
)

gallery(
    '07-motion-foreground',
    'Motion Segmentation: Frame 100',
    [
        ('Foreground mask','out/task5_fgmask_f100.png')
    ],
    columns=1
)

# Architecture diagrams
def diagram(name, title, nodes):
    fig, ax = plt.subplots(figsize=(10, len(nodes)*1.2+1.5))

    ax.set_xlim(0,10)
    ax.set_ylim(0,len(nodes)*1.3+1)
    ax.axis('off')

    for i, (label, detail) in enumerate(nodes):
        y = (len(nodes)-i-1)*1.3+.45

        patch = FancyBboxPatch(
            (1.3,y),7.4,.92,
            boxstyle='round,pad=0.04',
            facecolor='#eff6ff',
            edgecolor=BLUE,
            linewidth=1.5
        )

        ax.add_patch(patch)

        ax.text(
            5,y+.62,label,
            ha='center',va='center',
            fontweight='bold',fontsize=13
        )

        ax.text(
            5,y+.25,detail,
            ha='center',va='center',
            fontsize=10,color=GRAY
        )

        if i < len(nodes)-1:
            ax.annotate(
                '',
                xy=(5,y-.33),
                xytext=(5,y),
                arrowprops={
                    'arrowstyle':'->',
                    'color':NAVY,
                    'lw':1.6
                }
            )

    ax.set_title(title, fontsize=18, pad=15)

    save(fig, 'architecture/'+name+'.png')


diagram(
    '01-system-architecture',
    'ParcelVision System Architecture',
    [
        ('Synthetic Data Generator','Classification crops, scenes and video'),
        ('Classical Computer Vision','Denoising, segmentation and geometry'),
        ('Neural Network Training','ShapeCNN | 548,387 parameters'),
        ('Model Export','PyTorch to ONNX opset 17'),
        ('Inference Runtime','ONNX Runtime CPUExecutionProvider'),
        ('REST API','FastAPI: health, predict and detect'),
        ('Docker Deployment','Non-root UID 10001 | localhost:8000'),
        ('Validation','Main, challenge and optional checks')
    ]
)

diagram(
    '02-cnn-architecture',
    'ShapeCNN Neural Network Architecture',
    [
        ('Input','RGB image | 3 x 64 x 64'),
        ('Convolution Block 1','16 channels | ReLU | MaxPool'),
        ('Convolution Block 2','32 channels | ReLU | MaxPool'),
        ('Convolution Block 3','64 channels | ReLU | MaxPool'),
        ('Flatten','4096 features'),
        ('Fully Connected','128 units | ReLU | Dropout 0.3'),
        ('Output','3 shape logits')
    ]
)

diagram(
    '03-hybrid-detection',
    'Hybrid Parcel Detection Pipeline',
    [
        ('Image Upload','Full conveyor scene'),
        ('Classical Segmentation','Median filtering | HSV | Otsu'),
        ('Contour Localisation','Morphology | bounding boxes'),
        ('Colour Estimation','HSV hue voting'),
        ('Crop Preparation','Margin, square padding and resize'),
        ('CNN Classification','ONNX Runtime shape prediction'),
        ('JSON Response','Bounding box, colour, shape and confidence')
    ]
)

# Portfolio metric report
summary = {
    'author': AUTHOR,
    'project': 'ParcelVision',
    'dataset': t1,
    'segmentation': t2,
    'classical_clean': t3c,
    'classical_noisy': t3n,
    'homography': t4,
    'tracking': t5,
    'cnn': t6,
    'pretrained_detection': t7,
    'onnx': t8,
    'api': api,
    'challenge': ch,
    'quantization': q
}

(PORT/'reports/metrics-summary.json').write_text(
    json.dumps(summary, indent=2)+'\n'
)

print('PASS: Portfolio graphics generation complete')
