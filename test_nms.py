import torch
from utils.nms import nms, class_wise_nms

boxes = torch.tensor([
    [0, 0, 100, 100],
    [10, 10, 110, 110],
    [200, 200, 300, 300],
    [205, 205, 305, 305],
], dtype=torch.float32)

scores = torch.tensor([0.95, 0.90, 0.80, 0.70])
labels = torch.tensor([0, 0, 1, 1])

keep = nms(boxes, scores, iou_threshold=0.5)
print("NMS keep:", keep)
print("Kept boxes:")
print(boxes[keep])

keep_cls = class_wise_nms(
    boxes,
    scores,
    labels,
    iou_threshold=0.5,
    max_detections=100,
)

print("Class-wise NMS keep:", keep_cls)
print("Kept boxes class-wise:")
print(boxes[keep_cls])
print("Kept scores class-wise:")
print(scores[keep_cls])
print("Kept labels class-wise:")
print(labels[keep_cls])