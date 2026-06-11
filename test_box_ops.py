import torch
from utils.box_ops import (
    box_iou,
    encode_boxes,
    decode_boxes,
    clip_boxes_to_image,
    scale_boxes,
)

boxes1 = torch.tensor([
    [0, 0, 100, 100],
    [50, 50, 150, 150],
], dtype=torch.float32)

boxes2 = torch.tensor([
    [0, 0, 100, 100],
    [100, 100, 200, 200],
], dtype=torch.float32)

ious = box_iou(boxes1, boxes2)
print("IoU:")
print(ious)

anchors = torch.tensor([
    [0, 0, 100, 100],
    [100, 100, 200, 200],
], dtype=torch.float32)

gt_boxes = torch.tensor([
    [10, 10, 110, 110],
    [90, 90, 210, 210],
], dtype=torch.float32)

offsets = encode_boxes(gt_boxes, anchors)
decoded = decode_boxes(offsets, anchors)

print("Offsets:")
print(offsets)

print("Decoded:")
print(decoded)

print("Decoded close to gt:", torch.allclose(decoded, gt_boxes, atol=1e-4))

bad_boxes = torch.tensor([
    [-10, -5, 430, 500],
    [100, 100, 200, 200],
], dtype=torch.float32)

clipped = clip_boxes_to_image(bad_boxes, height=416, width=416)
print("Clipped:")
print(clipped)

resized_boxes = torch.tensor([
    [0, 0, 416, 416],
], dtype=torch.float32)

original_boxes = scale_boxes(
    resized_boxes,
    from_size=(416, 416),
    to_size=(375, 500),
)

print("Scaled to original:")
print(original_boxes)