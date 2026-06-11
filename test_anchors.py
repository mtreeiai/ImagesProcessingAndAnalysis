import torch
from utils.anchors import generate_anchors, match_anchors_to_targets

anchors = generate_anchors(image_size=(416, 416))
print("Anchors shape:", anchors.shape)
print("First anchors:")
print(anchors[:5])
print("Last anchors:")
print(anchors[-5:])

gt_boxes = torch.tensor([
    [50, 60, 180, 220],
    [250, 250, 380, 390],
], dtype=torch.float32)

gt_labels = torch.tensor([0, 2], dtype=torch.long)  # person, dog

matched = match_anchors_to_targets(
    anchors=anchors,
    gt_boxes=gt_boxes,
    gt_labels=gt_labels,
)

print("Positive anchors:", matched["positive_mask"].sum().item())
print("Negative anchors:", matched["negative_mask"].sum().item())
print("Ignore anchors:", matched["ignore_mask"].sum().item())

pos_idx = torch.where(matched["positive_mask"])[0][:10]
print("First positive indices:", pos_idx)
print("Matched labels of first positives:", matched["matched_labels"][pos_idx])
print("Box targets of first positives:", matched["box_targets"][pos_idx])

empty_boxes = torch.zeros((0, 4), dtype=torch.float32)
empty_labels = torch.zeros((0,), dtype=torch.long)

matched_empty = match_anchors_to_targets(
    anchors=anchors,
    gt_boxes=empty_boxes,
    gt_labels=empty_labels,
)

print("Empty image positives:", matched_empty["positive_mask"].sum().item())
print("Empty image negatives:", matched_empty["negative_mask"].sum().item())