import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from utils.anchors import generate_anchors
from utils.box_ops import box_iou


def parse_args():
    parser = argparse.ArgumentParser(description="Report anchor coverage by class")
    parser.add_argument("--annotations", type=str, default="./public/annotations/train.json")
    parser.add_argument("--image_size", type=int, default=416)
    parser.add_argument("--chunk_size", type=int, default=256)
    return parser.parse_args()


def percentile(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    index = min(len(values) - 1, int(q * (len(values) - 1)))
    return values[index]


def main():
    args = parse_args()
    annotation_path = Path(args.annotations)
    with annotation_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = {item["id"]: item for item in data["images"]}
    boxes = []
    labels = []
    sizes_by_class = defaultdict(list)

    for ann in data["annotations"]:
        image = images[ann["image_id"]]
        scale_x = args.image_size / image["width"]
        scale_y = args.image_size / image["height"]
        xmin, ymin, xmax, ymax = [float(value) for value in ann["bbox"]]
        box = [xmin * scale_x, ymin * scale_y, xmax * scale_x, ymax * scale_y]
        width = max(box[2] - box[0], 0.0)
        height = max(box[3] - box[1], 0.0)
        if width <= 0 or height <= 0:
            continue
        boxes.append(box)
        labels.append(ann["class"])
        sizes_by_class[ann["class"]].append((width * height) ** 0.5)

    anchors = generate_anchors((args.image_size, args.image_size), device="cpu")
    gt_boxes = torch.tensor(boxes, dtype=torch.float32)

    best_ious = []
    for start in range(0, gt_boxes.shape[0], args.chunk_size):
        ious = box_iou(gt_boxes[start : start + args.chunk_size], anchors)
        best_ious.extend(ious.max(dim=1).values.tolist())

    print(f"Images: {len(data['images'])}")
    print(f"Valid boxes: {len(best_ious)}")
    print(f"Anchors: {anchors.shape[0]}")

    for class_name in data["classes"]:
        class_ious = [
            iou for iou, label in zip(best_ious, labels) if label == class_name
        ]
        class_sizes = sizes_by_class[class_name]
        if not class_ious:
            continue
        covered = sum(1 for iou in class_ious if iou >= 0.5) / len(class_ious)
        print(
            f"{class_name:<6} "
            f"n={len(class_ious)} "
            f"best_iou_p10={percentile(class_ious, 0.10):.3f} "
            f"best_iou_p50={percentile(class_ious, 0.50):.3f} "
            f"best_iou_p90={percentile(class_ious, 0.90):.3f} "
            f"covered@0.5={covered:.3f} "
            f"sqrt_area_p50={percentile(class_sizes, 0.50):.1f}"
        )


if __name__ == "__main__":
    main()
