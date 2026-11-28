#!/usr/bin/env python3
"""CPU training and validation of ShapeCNN."""
import json
import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report

from model import ShapeCNN

EPOCHS = 24
BATCH = 64
LR = 1e-3


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    y_true, y_pred = [], []

    for x, y in loader:
        pred = model(x).argmax(dim=1)
        y_true.extend(y.tolist())
        y_pred.extend(pred.tolist())

    return y_true, y_pred


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)

    norm = transforms.Normalize([0.5]*3, [0.5]*3)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        norm
    ])

    val_tf = transforms.Compose([
        transforms.ToTensor(),
        norm
    ])

    train_ds = datasets.ImageFolder(
        'data/cls/train', transform=train_tf
    )

    val_ds = datasets.ImageFolder(
        'data/cls/val', transform=val_tf
    )

    assert train_ds.classes == val_ds.classes
    assert len(train_ds) == 1800
    assert len(val_ds) == 450

    classes = train_ds.classes

    train_loader = DataLoader(
        train_ds, batch_size=BATCH,
        shuffle=True, num_workers=2
    )

    val_loader = DataLoader(
        val_ds, batch_size=128,
        shuffle=False, num_workers=2
    )

    model = ShapeCNN(len(classes))

    n_params = sum(p.numel() for p in model.parameters())

    assert n_params == 548387

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    print('Classes:', classes)
    print('Training samples:', len(train_ds))
    print('Validation samples:', len(val_ds))
    print('Trainable parameters:', n_params)
    print('CPU threads:', torch.get_num_threads())

    history = []
    start = time.perf_counter()

    for epoch in range(1, EPOCHS+1):
        model.train()

        loss_sum = 0.0
        correct = total = 0

        t0 = time.perf_counter()

        for x, y in train_loader:
            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            loss_sum += loss.item()*len(y)
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)

        y_true, y_pred = predict_all(model, val_loader)

        val_acc = sum(
            a == b for a, b in zip(y_true, y_pred)
        ) / len(y_true)

        row = {
            'epoch': epoch,
            'loss': round(loss_sum/total, 6),
            'train_acc': round(correct/total, 4),
            'val_acc': round(val_acc, 4)
        }

        history.append(row)

        print(
            f"Epoch {epoch}/{EPOCHS} "
            f"loss={row['loss']:.4f} "
            f"train_acc={row['train_acc']:.4f} "
            f"val_acc={row['val_acc']:.4f} "
            f"time={time.perf_counter()-t0:.1f}s",
            flush=True
        )

    y_true, y_pred = predict_all(model, val_loader)

    cm = confusion_matrix(
        y_true, y_pred, labels=list(range(len(classes)))
    )

    report = classification_report(
        y_true, y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    print('Confusion matrix:')
    print(cm)

    print(classification_report(
        y_true, y_pred,
        target_names=classes,
        zero_division=0
    ))

    torch.save(model.state_dict(), 'models/shape_cnn.pt')

    with open('models/classes.json', 'w') as f:
        json.dump(classes, f, indent=2)

    metrics = {
        'n_params': n_params,
        'val_acc': round(float(report['accuracy']), 4),
        'confusion_matrix': cm.tolist(),
        'history': history
    }

    with open('out/task6_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    with open('out/task6_classification_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    print(json.dumps(metrics, indent=2))

    print(f'Total training time: {time.perf_counter()-start:.1f}s')


if __name__ == '__main__':
    main()
