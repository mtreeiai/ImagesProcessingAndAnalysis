import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.anchors import generate_anchors
from utils.box_ops import box_iou


CLASS_NAMES = ["person", "car", "dog", "cat", "chair"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze dataset and anchor coverage")
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--output", type=str, default="analysis_report.json")
    parser.add_argument("--image_size", type=int, default=416)
    parser.add_argument("--chunk_size", type=int, default=512)
    return parser.parse_args()


def quantiles(values: List[float], qs: Tuple[float, ...] = (0.1, 0.5, 0.9)) -> Dict[str, float]:
    if not values:
        return {f"p{int(q * 100)}": 0.0 for q in qs}
    sorted_values = sorted(values)
    result = {}
    for q in qs:
        idx = min(len(sorted_values) - 1, int(q * (len(sorted_values) - 1)))
        result[f"p{int(q * 100)}"] = float(sorted_values[idx])
    return result


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            **quantiles([]),
        }
    return {
        "count": int(len(values)),
        "mean": float(sum(values) / len(values)),
        "min": float(min(values)),
        "max": float(max(values)),
        **quantiles(values),
    }


def load_json(path: str) -> Dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def size_bucket(area: float) -> str:
    # COCO-style thresholds in resized-image pixel space.
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def collect_box_rows(annotation_data: Dict, image_size: int) -> Tuple[List[Dict], Dict[str, int], List[int]]:
    images = annotation_data["images"]
    anns = annotation_data["annotations"]

    image_by_id = {item["id"]: item for item in images}
    objects_per_image = Counter()
    for ann in anns:
        objects_per_image[ann["image_id"]] += 1

    for image_info in images:
        if image_info["id"] not in objects_per_image:
            objects_per_image[image_info["id"]] = 0

    rows: List[Dict] = []
    class_counts = Counter()

    for ann in anns:
        cls = ann["class"]
        if cls not in CLASS_NAMES:
            continue

        image_info = image_by_id[ann["image_id"]]
        orig_w = float(image_info["width"])
        orig_h = float(image_info["height"])
        scale_x = float(image_size) / max(orig_w, 1.0)
        scale_y = float(image_size) / max(orig_h, 1.0)

        xmin, ymin, xmax, ymax = [float(v) for v in ann["bbox"]]
        w = xmax - xmin
        h = ymax - ymin
        if w <= 0 or h <= 0:
            continue

        rw = w * scale_x
        rh = h * scale_y
        area = rw * rh
        aspect_ratio = rw / max(rh, 1e-6)
        area_ratio = area / float(image_size * image_size)

        rows.append(
            {
                "class": cls,
                "image_id": ann["image_id"],
                "resized_box": [xmin * scale_x, ymin * scale_y, xmax * scale_x, ymax * scale_y],
                "orig_wh": [w, h],
                "resized_wh": [rw, rh],
                "resized_area": area,
                "resized_sqrt_area": math.sqrt(area),
                "aspect_ratio": aspect_ratio,
                "area_ratio": area_ratio,
                "size_bucket": size_bucket(area),
            }
        )
        class_counts[cls] += 1

    obj_per_img_values = [int(objects_per_image[img["id"]]) for img in images]
    return rows, {name: int(class_counts.get(name, 0)) for name in CLASS_NAMES}, obj_per_img_values


def anchor_coverage(rows: List[Dict], image_size: int, chunk_size: int) -> Dict:
    anchors = generate_anchors(image_size=(image_size, image_size), device="cpu")
    if not rows:
        return {
            "num_anchors": int(anchors.shape[0]),
            "overall": {"count": 0},
            "per_class": {name: {"count": 0} for name in CLASS_NAMES},
            "per_size_bucket": {"small": {"count": 0}, "medium": {"count": 0}, "large": {"count": 0}},
            "person_small": {"count": 0},
            "chair_small": {"count": 0},
        }

    gt_boxes = torch.tensor([row["resized_box"] for row in rows], dtype=torch.float32)
    best_ious: List[float] = []

    for start in range(0, gt_boxes.shape[0], chunk_size):
        chunk = gt_boxes[start : start + chunk_size]
        ious = box_iou(chunk, anchors)
        best_ious.extend(ious.max(dim=1).values.tolist())

    for row, best_iou in zip(rows, best_ious):
        row["best_iou"] = float(best_iou)

    def bucket_summary(filtered_rows: List[Dict]) -> Dict:
        values = [float(item["best_iou"]) for item in filtered_rows]
        return {
            **summarize(values),
            "covered_at_03": float(sum(v >= 0.3 for v in values) / max(len(values), 1)),
            "covered_at_05": float(sum(v >= 0.5 for v in values) / max(len(values), 1)),
            "covered_at_07": float(sum(v >= 0.7 for v in values) / max(len(values), 1)),
        }

    per_class = {}
    for class_name in CLASS_NAMES:
        class_rows = [row for row in rows if row["class"] == class_name]
        per_class[class_name] = bucket_summary(class_rows)

    per_size_bucket = {}
    for bucket in ["small", "medium", "large"]:
        bucket_rows = [row for row in rows if row["size_bucket"] == bucket]
        per_size_bucket[bucket] = bucket_summary(bucket_rows)

    person_small_rows = [
        row
        for row in rows
        if row["class"] == "person" and row["size_bucket"] == "small"
    ]
    chair_small_rows = [
        row
        for row in rows
        if row["class"] == "chair" and row["size_bucket"] == "small"
    ]

    return {
        "num_anchors": int(anchors.shape[0]),
        "overall": bucket_summary(rows),
        "per_class": per_class,
        "per_size_bucket": per_size_bucket,
        "person_small": bucket_summary(person_small_rows),
        "chair_small": bucket_summary(chair_small_rows),
    }


def per_class_distribution(rows: List[Dict]) -> Dict:
    per_class = {}
    for class_name in CLASS_NAMES:
        class_rows = [row for row in rows if row["class"] == class_name]
        widths = [row["resized_wh"][0] for row in class_rows]
        heights = [row["resized_wh"][1] for row in class_rows]
        areas = [row["resized_area"] for row in class_rows]
        sqrt_areas = [row["resized_sqrt_area"] for row in class_rows]
        ratios = [row["aspect_ratio"] for row in class_rows]
        area_ratios = [row["area_ratio"] for row in class_rows]

        size_counter = Counter(row["size_bucket"] for row in class_rows)
        per_class[class_name] = {
            "count": int(len(class_rows)),
            "width": summarize(widths),
            "height": summarize(heights),
            "resized_area": summarize(areas),
            "resized_sqrt_area": summarize(sqrt_areas),
            "aspect_ratio_w_over_h": summarize(ratios),
            "area_ratio_of_image": summarize(area_ratios),
            "size_bucket_counts": {
                "small": int(size_counter.get("small", 0)),
                "medium": int(size_counter.get("medium", 0)),
                "large": int(size_counter.get("large", 0)),
            },
        }

    return per_class


def summarize_split(annotation_path: str, image_size: int, chunk_size: int) -> Dict:
    data = load_json(annotation_path)
    rows, class_counts, objects_per_image_values = collect_box_rows(data, image_size)

    aspect_all = [row["aspect_ratio"] for row in rows]
    area_all = [row["resized_area"] for row in rows]
    sqrt_area_all = [row["resized_sqrt_area"] for row in rows]

    split_summary = {
        "annotation_path": str(annotation_path),
        "num_images": int(len(data["images"])),
        "num_annotations": int(len(data["annotations"])),
        "num_valid_boxes": int(len(rows)),
        "class_distribution": class_counts,
        "objects_per_image": summarize([float(v) for v in objects_per_image_values]),
        "global_box_area": summarize(area_all),
        "global_box_sqrt_area": summarize(sqrt_area_all),
        "global_aspect_ratio_w_over_h": summarize(aspect_all),
        "per_class": per_class_distribution(rows),
        "anchor_coverage": anchor_coverage(rows, image_size=image_size, chunk_size=chunk_size),
    }

    return split_summary


def combined_summary(train_summary: Dict, val_summary: Dict) -> Dict:
    combined = {}
    for class_name in CLASS_NAMES:
        train_count = int(train_summary["class_distribution"].get(class_name, 0))
        val_count = int(val_summary["class_distribution"].get(class_name, 0))
        combined[class_name] = {
            "train_count": train_count,
            "val_count": val_count,
            "train_val_ratio": float(train_count / max(val_count, 1)),
        }
    return combined


def main() -> None:
    args = parse_args()

    train_summary = summarize_split(args.train_data, args.image_size, args.chunk_size)
    val_summary = summarize_split(args.val_data, args.image_size, args.chunk_size)

    report = {
        "settings": {
            "image_size": int(args.image_size),
            "chunk_size": int(args.chunk_size),
            "size_bucket_definition": {
                "small": "area < 32^2",
                "medium": "32^2 <= area < 96^2",
                "large": "area >= 96^2",
            },
        },
        "train": train_summary,
        "val": val_summary,
        "class_balance_train_vs_val": combined_summary(train_summary, val_summary),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Wrote analysis report to {output_path}")


if __name__ == "__main__":
    main()
