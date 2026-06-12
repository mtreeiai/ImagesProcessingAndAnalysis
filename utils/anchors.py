import math
from typing import Dict, List, Tuple

import torch

from utils.box_ops import box_iou, encode_boxes, clip_boxes_to_image


def generate_anchors_for_feature_map(
    image_size: Tuple[int, int],
    stride: int,
    sizes: List[float],
    ratios: List[float],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Sinh anchors cho một feature map.

    Args:
        image_size: (height, width), ví dụ (416, 416)
        stride: 8, 16, 32
        sizes: danh sách kích thước anchor cơ bản, ví dụ [32, 48, 64]
        ratios: danh sách aspect ratios w/h, ví dụ [0.5, 1.0, 2.0]

    Returns:
        anchors: Tensor [A, 4], format [xmin, ymin, xmax, ymax]
    """
    image_h, image_w = image_size

    feat_h = math.ceil(image_h / stride)
    feat_w = math.ceil(image_w / stride)

    anchors = []

    for y in range(feat_h):
        for x in range(feat_w):
            # Tâm anchor nằm ở giữa cell
            cx = (x + 0.5) * stride
            cy = (y + 0.5) * stride

            for size in sizes:
                area = size * size

                for ratio in ratios:
                    # ratio = w / h
                    w = math.sqrt(area * ratio)
                    h = area / w

                    xmin = cx - 0.5 * w
                    ymin = cy - 0.5 * h
                    xmax = cx + 0.5 * w
                    ymax = cy + 0.5 * h

                    anchors.append([xmin, ymin, xmax, ymax])

    anchors = torch.tensor(anchors, dtype=torch.float32, device=device)
    anchors = clip_boxes_to_image(anchors, height=image_h, width=image_w)

    return anchors


def generate_anchors(
    image_size: Tuple[int, int] = (416, 416),
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Sinh toàn bộ anchors cho detector.

    Với input 416x416:
        stride 8:  52x52
        stride 16: 26x26
        stride 32: 13x13

    Mỗi cell có len(sizes) * len(ratios) anchors.

    Returns:
        anchors: Tensor [A, 4]
    """
    configs = [
        {
            "stride": 8,
            "sizes": [24, 32, 48],
            "ratios": [0.5, 1.0, 2.0],
        },
        {
            "stride": 16,
            "sizes": [64, 96, 128],
            "ratios": [0.5, 1.0, 2.0],
        },
        {
            "stride": 32,
            "sizes": [160, 224, 320],
            "ratios": [0.5, 1.0, 2.0],
        },
    ]

    all_anchors = []

    for cfg in configs:
        anchors = generate_anchors_for_feature_map(
            image_size=image_size,
            stride=cfg["stride"],
            sizes=cfg["sizes"],
            ratios=cfg["ratios"],
            device=device,
        )
        all_anchors.append(anchors)

    return torch.cat(all_anchors, dim=0)


def match_anchors_to_targets(
    anchors: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    positive_iou_threshold: float = 0.5,
    negative_iou_threshold: float = 0.4,
    topk_anchors_per_gt: int = 1,
) -> Dict[str, torch.Tensor]:
    """
    Match anchors với ground-truth boxes.

    Args:
        anchors: Tensor [A, 4]
        gt_boxes: Tensor [N, 4]
        gt_labels: Tensor [N]
        positive_iou_threshold:
            IoU >= threshold -> positive
        negative_iou_threshold:
            IoU < threshold -> negative
            threshold <= IoU < positive_threshold -> ignore

    Returns:
        dict:
            matched_labels: Tensor [A]
                -1 = ignore
                 0 = background
                 1..num_classes = foreground class index + 1

            matched_boxes: Tensor [A, 4]
                GT box matched với mỗi anchor

            box_targets: Tensor [A, 4]
                encoded offsets cho bbox regression

            positive_mask: Tensor [A] bool
            negative_mask: Tensor [A] bool
            ignore_mask: Tensor [A] bool
    """
    device = anchors.device
    num_anchors = anchors.shape[0]

    matched_labels = torch.zeros((num_anchors,), dtype=torch.long, device=device)
    matched_boxes = torch.zeros((num_anchors, 4), dtype=torch.float32, device=device)
    box_targets = torch.zeros((num_anchors, 4), dtype=torch.float32, device=device)

    # Nếu ảnh không có object: tất cả anchors là background
    if gt_boxes.numel() == 0:
        positive_mask = torch.zeros((num_anchors,), dtype=torch.bool, device=device)
        negative_mask = torch.ones((num_anchors,), dtype=torch.bool, device=device)
        ignore_mask = torch.zeros((num_anchors,), dtype=torch.bool, device=device)

        return {
            "matched_labels": matched_labels,
            "matched_boxes": matched_boxes,
            "box_targets": box_targets,
            "positive_mask": positive_mask,
            "negative_mask": negative_mask,
            "ignore_mask": ignore_mask,
        }

    gt_boxes = gt_boxes.to(device)
    gt_labels = gt_labels.to(device)

    ious = box_iou(anchors, gt_boxes)  # [A, N]

    best_iou_per_anchor, best_gt_idx_per_anchor = ious.max(dim=1)

    # Mặc định:
    # background nếu IoU < negative threshold
    # ignore nếu nằm giữa
    # positive nếu >= positive threshold
    negative_mask = best_iou_per_anchor < negative_iou_threshold
    ignore_mask = (best_iou_per_anchor >= negative_iou_threshold) & (
        best_iou_per_anchor < positive_iou_threshold
    )
    positive_mask = best_iou_per_anchor >= positive_iou_threshold

    # Bảo đảm mỗi GT có ít nhất top-k anchors positive để giảm missed positives.
    k = max(1, int(topk_anchors_per_gt))
    k = min(k, int(ious.shape[0]))
    best_anchors_per_gt = torch.topk(ious, k=k, dim=0).indices  # [k, N]
    forced_positive = best_anchors_per_gt.reshape(-1)

    positive_mask[forced_positive] = True
    negative_mask[forced_positive] = False
    ignore_mask[forced_positive] = False

    matched_gt_boxes = gt_boxes[best_gt_idx_per_anchor]
    matched_gt_labels = gt_labels[best_gt_idx_per_anchor]

    matched_boxes[positive_mask] = matched_gt_boxes[positive_mask]

    # +1 vì 0 dành cho background
    matched_labels[positive_mask] = matched_gt_labels[positive_mask] + 1

    # ignore = -1
    matched_labels[ignore_mask] = -1

    box_targets[positive_mask] = encode_boxes(
        matched_boxes[positive_mask],
        anchors[positive_mask],
    )

    return {
        "matched_labels": matched_labels,
        "matched_boxes": matched_boxes,
        "box_targets": box_targets,
        "positive_mask": positive_mask,
        "negative_mask": negative_mask,
        "ignore_mask": ignore_mask,
    }


def count_anchors(image_size: Tuple[int, int] = (416, 416)) -> int:
    anchors = generate_anchors(image_size=image_size)
    return anchors.shape[0]