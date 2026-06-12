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
    max_detections_per_class: int | None = None,
    nms_type: str = "hard",
    soft_nms_sigma: float = 0.5,
    soft_nms_min_score: float = 1e-3,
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

        if nms_type == "hard":
            cls_keep_local = nms(cls_boxes, cls_scores, iou_threshold)
        elif nms_type == "soft":
            cls_keep_local = soft_nms(
                boxes=cls_boxes,
                scores=cls_scores,
                iou_threshold=iou_threshold,
                sigma=soft_nms_sigma,
                min_score=soft_nms_min_score,
            )
        else:
            raise ValueError(f"Unsupported nms_type: {nms_type}")

        if max_detections_per_class is not None and max_detections_per_class > 0:
            cls_keep_local = cls_keep_local[:max_detections_per_class]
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


def soft_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.5,
    sigma: float = 0.5,
    min_score: float = 1e-3,
) -> torch.Tensor:
    """
    Soft-NMS Gaussian decay.
    Returns indices in descending soft-score selection order.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    idxs = torch.arange(boxes.shape[0], device=boxes.device)
    scores_work = scores.clone()
    keep = []

    while idxs.numel() > 0:
        max_pos = torch.argmax(scores_work[idxs])
        current = idxs[max_pos]
        current_score = scores_work[current]

        if current_score < min_score:
            break

        keep.append(current)

        if idxs.numel() == 1:
            break

        remaining_mask = torch.ones_like(idxs, dtype=torch.bool)
        remaining_mask[max_pos] = False
        remaining = idxs[remaining_mask]

        ious = box_iou(boxes[current].unsqueeze(0), boxes[remaining]).squeeze(0)
        decay = torch.exp(-(ious * ious) / max(sigma, 1e-6))

        # Keep stronger decay for very-overlapping boxes.
        if iou_threshold > 0:
            strong_overlap = ious > iou_threshold
            decay = torch.where(strong_overlap, decay, torch.ones_like(decay))

        scores_work[remaining] = scores_work[remaining] * decay

        idxs = remaining[scores_work[remaining] >= min_score]

    if not keep:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    return torch.stack(keep).long()
