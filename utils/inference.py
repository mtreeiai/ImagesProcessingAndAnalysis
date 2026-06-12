from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import torch

from utils.box_ops import (
    clip_boxes_to_image,
    decode_boxes,
    remove_small_boxes,
    scale_boxes,
)
from utils.nms import class_wise_nms


DEFAULT_CLASS_NAMES = ["person", "car", "dog", "cat", "chair"]


def _size_tuple(value) -> tuple[int, int]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    return int(value[0]), int(value[1])


def _thresholds_to_tensor(
    class_conf_thresholds,
    class_names: Sequence[str],
    device: torch.device,
    default_threshold: float = 0.0,
) -> torch.Tensor | None:
    if class_conf_thresholds is None:
        return None

    if isinstance(class_conf_thresholds, torch.Tensor):
        return class_conf_thresholds.to(device=device, dtype=torch.float32)

    if isinstance(class_conf_thresholds, dict):
        values = [
            float(class_conf_thresholds.get(name, default_threshold))
            for name in class_names
        ]
        return torch.tensor(values, dtype=torch.float32, device=device)

    values = [float(value) for value in class_conf_thresholds]
    if len(values) != len(class_names):
        raise ValueError(
            f"Expected {len(class_names)} class thresholds, got {len(values)}"
        )
    return torch.tensor(values, dtype=torch.float32, device=device)


def min_confidence_threshold(
    conf_threshold: float,
    class_conf_thresholds,
    class_names: Sequence[str],
) -> float:
    if class_conf_thresholds is None:
        return float(conf_threshold)
    if isinstance(class_conf_thresholds, dict):
        values = [
            float(class_conf_thresholds.get(name, conf_threshold))
            for name in class_names
        ]
        return min(values)
    if isinstance(class_conf_thresholds, torch.Tensor):
        return float(class_conf_thresholds.detach().cpu().min().item())
    return min(float(value) for value in class_conf_thresholds)


@torch.no_grad()
def candidates_from_outputs(
    outputs: Dict[str, torch.Tensor],
    image_infos: List[Dict],
    image_size: int | tuple[int, int],
    min_conf_threshold: float = 0.05,
    candidate_topk: int = 1000,
    min_box_size: float = 2.0,
) -> List[Dict]:
    """
    Decode model outputs into per-image candidate tensors.

    Candidates are already scaled back to original image coordinates. Final
    confidence thresholding and class-wise NMS are intentionally separate so
    validation can sweep thresholds without running the model repeatedly.
    """
    if isinstance(image_size, int):
        resized_h, resized_w = image_size, image_size
    else:
        resized_h, resized_w = image_size

    obj_logits = outputs["obj_logits"]
    cls_logits = outputs["cls_logits"]
    box_reg = outputs["box_reg"]
    anchors = outputs["anchors"]

    obj_probs = torch.sigmoid(obj_logits.squeeze(-1))
    cls_probs = torch.softmax(cls_logits, dim=-1)

    all_candidates: List[Dict] = []

    for b, info in enumerate(image_infos):
        image_id = info["image_id"]
        orig_h, orig_w = _size_tuple(info["orig_size"])

        boxes = decode_boxes(box_reg[b], anchors)
        boxes = clip_boxes_to_image(boxes, height=resized_h, width=resized_w)

        class_scores, labels = cls_probs[b].max(dim=-1)
        scores = obj_probs[b] * class_scores

        keep = scores >= float(min_conf_threshold)
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        small_keep = remove_small_boxes(boxes, min_size=min_box_size)
        boxes = boxes[small_keep]
        scores = scores[small_keep]
        labels = labels[small_keep]

        if boxes.numel() > 0 and candidate_topk > 0 and boxes.shape[0] > candidate_topk:
            scores, topk_idx = torch.topk(scores, k=candidate_topk)
            boxes = boxes[topk_idx]
            labels = labels[topk_idx]

        boxes = scale_boxes(
            boxes,
            from_size=(resized_h, resized_w),
            to_size=(orig_h, orig_w),
        )
        boxes = clip_boxes_to_image(boxes, height=orig_h, width=orig_w)

        all_candidates.append(
            {
                "image_id": image_id,
                "orig_size": (orig_h, orig_w),
                "boxes": boxes.detach().cpu(),
                "scores": scores.detach().cpu(),
                "labels": labels.detach().cpu(),
            }
        )

    return all_candidates


@torch.no_grad()
def predictions_from_candidates(
    candidates: Iterable[Dict],
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.5,
    nms_type: str = "hard",
    max_detections: int = 100,
    max_detections_per_class: int = 0,
    soft_nms_sigma: float = 0.5,
    soft_nms_min_score: float = 1e-3,
    class_conf_thresholds=None,
) -> List[Dict]:
    predictions: List[Dict] = []

    for item in candidates:
        image_id = item["image_id"]
        orig_h, orig_w = _size_tuple(item["orig_size"])

        boxes = item["boxes"]
        scores = item["scores"]
        labels = item["labels"]

        class_threshold_tensor = _thresholds_to_tensor(
            class_conf_thresholds,
            class_names,
            boxes.device,
            default_threshold=float(conf_threshold),
        )
        if class_threshold_tensor is None:
            keep = scores >= float(conf_threshold)
        else:
            keep = scores >= class_threshold_tensor[labels]

        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        if boxes.numel() == 0:
            predictions.append({"image_id": image_id, "boxes": []})
            continue

        keep_indices = class_wise_nms(
            boxes=boxes,
            scores=scores,
            labels=labels,
            iou_threshold=float(nms_threshold),
            nms_type=nms_type,
            max_detections=int(max_detections),
            max_detections_per_class=int(max_detections_per_class),
            soft_nms_sigma=float(soft_nms_sigma),
            soft_nms_min_score=float(soft_nms_min_score),
        )

        boxes = clip_boxes_to_image(
            boxes[keep_indices],
            height=orig_h,
            width=orig_w,
        )
        scores = scores[keep_indices]
        labels = labels[keep_indices]

        image_boxes = []
        for box, score, label in zip(boxes, scores, labels):
            xmin, ymin, xmax, ymax = box.tolist()
            if xmax <= xmin or ymax <= ymin:
                continue

            image_boxes.append(
                {
                    "class": class_names[int(label.item())],
                    "confidence": round(float(score.item()), 6),
                    "bbox": [
                        round(float(xmin), 2),
                        round(float(ymin), 2),
                        round(float(xmax), 2),
                        round(float(ymax), 2),
                    ],
                }
            )

        predictions.append({"image_id": image_id, "boxes": image_boxes})

    return predictions


@torch.no_grad()
def predictions_from_outputs(
    outputs: Dict[str, torch.Tensor],
    image_infos: List[Dict],
    image_size: int | tuple[int, int],
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.5,
    nms_type: str = "hard",
    max_detections: int = 100,
    max_detections_per_class: int = 0,
    soft_nms_sigma: float = 0.5,
    soft_nms_min_score: float = 1e-3,
    class_conf_thresholds=None,
    candidate_topk: int = 1000,
) -> List[Dict]:
    candidates = candidates_from_outputs(
        outputs=outputs,
        image_infos=image_infos,
        image_size=image_size,
        min_conf_threshold=min_confidence_threshold(
            conf_threshold,
            class_conf_thresholds,
            class_names,
        ),
        candidate_topk=candidate_topk,
    )
    return predictions_from_candidates(
        candidates=candidates,
        class_names=class_names,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        nms_type=nms_type,
        max_detections=max_detections,
        max_detections_per_class=max_detections_per_class,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_min_score=soft_nms_min_score,
        class_conf_thresholds=class_conf_thresholds,
    )
