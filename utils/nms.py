import torch

from utils.box_ops import box_iou


def nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.5,
) -> torch.Tensor:
    """
    Non-Maximum Suppression.

    Args:
        boxes: Tensor [N, 4], format [xmin, ymin, xmax, ymax]
        scores: Tensor [N]
        iou_threshold: ngưỡng IoU để loại box trùng

    Returns:
        keep: Tensor index các box được giữ lại
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    keep = []

    order = scores.argsort(descending=True)

    while order.numel() > 0:
        current = order[0]
        keep.append(current)

        if order.numel() == 1:
            break

        current_box = boxes[current].unsqueeze(0)
        remaining_boxes = boxes[order[1:]]

        ious = box_iou(current_box, remaining_boxes).squeeze(0)

        order = order[1:][ious <= iou_threshold]

    return torch.stack(keep).long()


def class_wise_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.5,
    max_detections: int = 100,
) -> torch.Tensor:
    """
    NMS theo từng class.

    Args:
        boxes: Tensor [N, 4]
        scores: Tensor [N]
        labels: Tensor [N]
        iou_threshold: ngưỡng IoU
        max_detections: giữ tối đa bao nhiêu detection / ảnh

    Returns:
        keep: Tensor index các box được giữ lại
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    all_keep = []

    unique_labels = labels.unique()

    for cls in unique_labels:
        cls_mask = labels == cls
        cls_indices = torch.where(cls_mask)[0]

        cls_boxes = boxes[cls_indices]
        cls_scores = scores[cls_indices]

        cls_keep_local = nms(cls_boxes, cls_scores, iou_threshold)
        cls_keep_global = cls_indices[cls_keep_local]

        all_keep.append(cls_keep_global)

    if len(all_keep) == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    keep = torch.cat(all_keep, dim=0)

    # Sort lại theo confidence toàn cục
    keep = keep[scores[keep].argsort(descending=True)]

    if keep.numel() > max_detections:
        keep = keep[:max_detections]

    return keep.long()