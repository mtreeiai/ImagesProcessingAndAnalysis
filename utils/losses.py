from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.anchors import match_anchors_to_targets


class DetectionLoss(nn.Module):
    """
    Loss cho TinyAnchorDetector.

    Thành phần:
        1. Objectness loss:
            BCEWithLogitsLoss
            positive anchor -> 1
            negative anchor -> 0
            ignore anchor   -> bỏ qua

        2. Classification loss:
            CrossEntropyLoss chỉ trên positive anchors

        3. Box regression loss:
            SmoothL1Loss chỉ trên positive anchors

    Tổng:
        total_loss = obj_loss + cls_loss + box_loss_weight * box_loss
    """

    def __init__(
        self,
        num_classes: int = 5,
        positive_iou_threshold: float = 0.5,
        negative_iou_threshold: float = 0.4,
        neg_pos_ratio: int = 3,
        min_negatives_per_image: int = 100,
        box_loss_weight: float = 5.0,
        cls_loss_weight: float = 1.0,
        obj_loss_weight: float = 1.0,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.positive_iou_threshold = positive_iou_threshold
        self.negative_iou_threshold = negative_iou_threshold
        self.neg_pos_ratio = neg_pos_ratio
        self.min_negatives_per_image = min_negatives_per_image

        self.box_loss_weight = box_loss_weight
        self.cls_loss_weight = cls_loss_weight
        self.obj_loss_weight = obj_loss_weight

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            outputs:
                obj_logits: Tensor [B, A, 1]
                cls_logits: Tensor [B, A, num_classes]
                box_reg:    Tensor [B, A, 4]
                anchors:    Tensor [A, 4]

            targets:
                list length B, mỗi phần tử:
                    boxes: Tensor [N, 4]
                    labels: Tensor [N]
                    image_id: str
                    ...

        Returns:
            total_loss: Tensor scalar
            loss_dict: dict để log
        """
        obj_logits = outputs["obj_logits"]      # [B, A, 1]
        cls_logits = outputs["cls_logits"]      # [B, A, C]
        box_reg = outputs["box_reg"]            # [B, A, 4]
        anchors = outputs["anchors"]            # [A, 4]

        device = obj_logits.device
        batch_size = obj_logits.shape[0]

        total_obj_loss = torch.tensor(0.0, device=device)
        total_cls_loss = torch.tensor(0.0, device=device)
        total_box_loss = torch.tensor(0.0, device=device)

        total_pos = 0
        total_selected_obj = 0

        for b in range(batch_size):
            target = targets[b]

            gt_boxes = target["boxes"].to(device)
            gt_labels = target["labels"].to(device)

            matched = match_anchors_to_targets(
                anchors=anchors,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                positive_iou_threshold=self.positive_iou_threshold,
                negative_iou_threshold=self.negative_iou_threshold,
            )

            positive_mask = matched["positive_mask"]  # [A]
            negative_mask = matched["negative_mask"]  # [A]
            ignore_mask = matched["ignore_mask"]      # [A]

            box_targets = matched["box_targets"]      # [A, 4]
            matched_labels = matched["matched_labels"]  # -1 ignore, 0 bg, 1..C fg

            num_pos = int(positive_mask.sum().item())
            total_pos += num_pos

            # -------------------------
            # 1. Objectness loss
            # -------------------------
            # target objectness:
            # positive = 1
            # negative = 0
            # ignore bỏ qua
            obj_target = torch.zeros_like(obj_logits[b, :, 0])
            obj_target[positive_mask] = 1.0

            obj_loss_all = F.binary_cross_entropy_with_logits(
                obj_logits[b, :, 0],
                obj_target,
                reduction="none",
            )  # [A]

            valid_obj_mask = ~ignore_mask

            # Hard negative mining:
            # giữ tất cả positive và chỉ chọn một số negative khó nhất
            pos_indices = torch.where(positive_mask)[0]
            neg_indices = torch.where(negative_mask)[0]

            if num_pos > 0:
                num_neg = min(
                    int(self.neg_pos_ratio * num_pos),
                    int(neg_indices.numel()),
                )
            else:
                # Với ảnh không có object, vẫn cần học background
                num_neg = min(
                    int(self.min_negatives_per_image),
                    int(neg_indices.numel()),
                )

            if num_neg > 0:
                neg_losses = obj_loss_all[neg_indices]
                _, topk_idx = torch.topk(neg_losses, k=num_neg)
                selected_neg_indices = neg_indices[topk_idx]
            else:
                selected_neg_indices = torch.empty(
                    (0,),
                    dtype=torch.long,
                    device=device,
                )

            selected_obj_indices = torch.cat([pos_indices, selected_neg_indices], dim=0)

            if selected_obj_indices.numel() > 0:
                obj_loss = obj_loss_all[selected_obj_indices].mean()
                total_obj_loss = total_obj_loss + obj_loss
                total_selected_obj += int(selected_obj_indices.numel())

            # -------------------------
            # 2. Classification loss
            # -------------------------
            if num_pos > 0:
                # matched_labels positive đang là 1..C
                # CrossEntropy cần 0..C-1
                cls_target = matched_labels[positive_mask] - 1

                cls_loss = F.cross_entropy(
                    cls_logits[b, positive_mask, :],
                    cls_target,
                    reduction="mean",
                )

                total_cls_loss = total_cls_loss + cls_loss

            # -------------------------
            # 3. Box regression loss
            # -------------------------
            if num_pos > 0:
                box_loss = F.smooth_l1_loss(
                    box_reg[b, positive_mask, :],
                    box_targets[positive_mask],
                    reduction="mean",
                    beta=1.0,
                )

                total_box_loss = total_box_loss + box_loss

        # Average theo batch để loss ổn định
        total_obj_loss = total_obj_loss / max(batch_size, 1)
        total_cls_loss = total_cls_loss / max(batch_size, 1)
        total_box_loss = total_box_loss / max(batch_size, 1)

        total_loss = (
            self.obj_loss_weight * total_obj_loss
            + self.cls_loss_weight * total_cls_loss
            + self.box_loss_weight * total_box_loss
        )

        loss_dict = {
            "loss_total": total_loss.detach(),
            "loss_obj": total_obj_loss.detach(),
            "loss_cls": total_cls_loss.detach(),
            "loss_box": total_box_loss.detach(),
            "num_pos": torch.tensor(float(total_pos), device=device),
            "num_selected_obj": torch.tensor(float(total_selected_obj), device=device),
        }

        return total_loss, loss_dict


def build_loss(
    num_classes: int = 5,
    box_loss_weight: float = 5.0,
) -> DetectionLoss:
    return DetectionLoss(
        num_classes=num_classes,
        box_loss_weight=box_loss_weight,
    )