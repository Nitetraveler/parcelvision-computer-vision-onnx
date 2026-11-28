"""NumPy implementation of non-maximum suppression."""
import numpy as np


def iou_one_to_many(box, boxes):
    box = np.asarray(box, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)

    xy1 = np.maximum(box[:2], boxes[:, :2])
    xy2 = np.minimum(box[2:], boxes[:, 2:])

    wh = np.maximum(xy2-xy1, 0)
    inter = wh[:, 0]*wh[:, 1]

    area1 = np.prod(np.maximum(box[2:]-box[:2], 0))
    area2 = np.prod(
        np.maximum(boxes[:, 2:]-boxes[:, :2], 0),
        axis=1
    )

    union = area1+area2-inter

    return inter/np.maximum(union, 1e-9)


def nms_numpy(boxes, scores, iou_threshold=0.5):
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)

    order = np.argsort(-scores, kind='stable')
    keep = []

    while len(order):
        i = int(order[0])
        keep.append(i)

        remaining = order[1:]

        if not len(remaining):
            break

        ious = iou_one_to_many(boxes[i], boxes[remaining])

        order = remaining[ious <= iou_threshold]

    return keep
