import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.detector import build_model
from utils.box_ops import (
    clip_boxes_to_image,
    decode_boxes,
    remove_small_boxes,
    scale_boxes,
)
from utils.dataset import DetectionDataset, detection_collate_fn
from utils.losses import build_loss
from utils.nms import class_wise_nms


CLASS_NAMES = ["person", "car", "dog", "cat", "chair"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train custom object detector")

    # Required by assignment
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--val_image_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, required=True)

    # Extra options
    parser.add_argument("--image_size", type=int, default=416)
    parser.add_argument("--num_classes", type=int, default=5)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--conf_threshold", type=float, default=0.25)
    parser.add_argument("--nms_threshold", type=float, default=0.5)
    parser.add_argument("--max_detections", type=int, default=100)

    parser.add_argument(
        "--pretrained_backbone",
        action="store_true",
        help="Use ImageNet pretrained ResNet18 backbone",
    )

    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use automatic mixed precision on CUDA",
    )

    parser.add_argument(
        "--eval_every",
        type=int,
        default=1,
        help="Run validation every N epochs",
    )

    parser.add_argument(
        "--save_val_predictions",
        type=str,
        default="val_predictions.json",
    )

    parser.add_argument(
        "--save_val_score",
        type=str,
        default="val_score.json",
    )

    return parser.parse_args()


def set_seed(seed: int = 42):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_backbone(model: torch.nn.Module):
    if hasattr(model, "backbone"):
        for param in model.backbone.parameters():
            param.requires_grad = False


def unfreeze_backbone(model: torch.nn.Module):
    if hasattr(model, "backbone"):
        for param in model.backbone.parameters():
            param.requires_grad = True


@torch.no_grad()
def predictions_from_outputs(
    outputs: Dict[str, torch.Tensor],
    targets: List[Dict[str, torch.Tensor]],
    image_size: int,
    conf_threshold: float,
    nms_threshold: float,
    max_detections: int,
) -> List[Dict]:
    """
    Chuyển output model trên batch val thành list prediction JSON.

    Output format:
    [
      {
        "image_id": "...jpg",
        "boxes": [
          {
            "class": "person",
            "confidence": 0.91,
            "bbox": [xmin, ymin, xmax, ymax]
          }
        ]
      }
    ]
    """
    obj_logits = outputs["obj_logits"]  # [B, A, 1]
    cls_logits = outputs["cls_logits"]  # [B, A, C]
    box_reg = outputs["box_reg"]        # [B, A, 4]
    anchors = outputs["anchors"]        # [A, 4]

    batch_size = obj_logits.shape[0]

    obj_probs = torch.sigmoid(obj_logits.squeeze(-1))   # [B, A]
    cls_probs = torch.softmax(cls_logits, dim=-1)        # [B, A, C]

    batch_predictions = []

    for b in range(batch_size):
        image_id = targets[b]["image_id"]

        orig_h = int(targets[b]["orig_size"][0].item())
        orig_w = int(targets[b]["orig_size"][1].item())

        # Decode box từ offsets về bbox 416x416
        boxes = decode_boxes(box_reg[b], anchors)
        boxes = clip_boxes_to_image(boxes, height=image_size, width=image_size)

        # Tính confidence = objectness * class_probability
        per_anchor_cls_scores, labels = cls_probs[b].max(dim=-1)  # [A], [A]
        scores = obj_probs[b] * per_anchor_cls_scores             # [A]

        # Confidence threshold
        keep = scores >= conf_threshold

        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        # Loại box lỗi/quá nhỏ
        small_keep = remove_small_boxes(boxes, min_size=2.0)
        boxes = boxes[small_keep]
        scores = scores[small_keep]
        labels = labels[small_keep]

        if boxes.numel() == 0:
            batch_predictions.append(
                {
                    "image_id": image_id,
                    "boxes": [],
                }
            )
            continue

        # NMS theo từng class
        keep_indices = class_wise_nms(
            boxes=boxes,
            scores=scores,
            labels=labels,
            iou_threshold=nms_threshold,
            max_detections=max_detections,
        )

        boxes = boxes[keep_indices]
        scores = scores[keep_indices]
        labels = labels[keep_indices]

        # Scale bbox từ 416x416 về ảnh gốc
        boxes = scale_boxes(
            boxes,
            from_size=(image_size, image_size),
            to_size=(orig_h, orig_w),
        )

        # Clip lần nữa để chắc chắn không vượt ảnh gốc
        boxes = clip_boxes_to_image(boxes, height=orig_h, width=orig_w)

        image_boxes = []

        for box, score, label in zip(boxes, scores, labels):
            xmin, ymin, xmax, ymax = box.tolist()

            # Evaluator yêu cầu xmax > xmin, ymax > ymin
            if xmax <= xmin or ymax <= ymin:
                continue

            cls_name = CLASS_NAMES[int(label.item())]

            image_boxes.append(
                {
                    "class": cls_name,
                    "confidence": round(float(score.item()), 6),
                    "bbox": [
                        round(float(xmin), 2),
                        round(float(ymin), 2),
                        round(float(xmax), 2),
                        round(float(ymax), 2),
                    ],
                }
            )

        batch_predictions.append(
            {
                "image_id": image_id,
                "boxes": image_boxes,
            }
        )

    return batch_predictions


@torch.no_grad()
def validate_and_predict(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    image_size: int,
    conf_threshold: float,
    nms_threshold: float,
    max_detections: int,
) -> List[Dict]:
    model.eval()

    all_predictions = []

    pbar = tqdm(val_loader, desc="Validating", leave=False)

    for images, targets in pbar:
        images = images.to(device)

        outputs = model(images)

        batch_predictions = predictions_from_outputs(
            outputs=outputs,
            targets=targets,
            image_size=image_size,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
        )

        all_predictions.extend(batch_predictions)

    return all_predictions


def run_evaluator(
    ground_truth_path: str,
    predictions_path: str,
    score_path: str,
) -> Dict:
    """
    Gọi public/tools/evaluate_predictions.py để tính mAP@0.5.
    """
    gt_path = Path(ground_truth_path)
    public_dir = gt_path.parent.parent
    evaluator_path = public_dir / "tools" / "evaluate_predictions.py"

    if not evaluator_path.exists():
        raise FileNotFoundError(
            f"Cannot find evaluator script: {evaluator_path}. "
            f"Expected public/tools/evaluate_predictions.py"
        )

    cmd = [
        sys.executable,
        str(evaluator_path),
        "--ground_truth",
        str(ground_truth_path),
        "--predictions",
        str(predictions_path),
        "--output",
        str(score_path),
    ]

    subprocess.run(cmd, check=True)

    with open(score_path, "r", encoding="utf-8") as f:
        score = json.load(f)

    return score


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    scaler=None,
    use_amp: bool = False,
):
    model.train()

    total_loss = 0.0
    total_obj = 0.0
    total_cls = 0.0
    total_box = 0.0
    total_pos = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [train]")

    for step, (images, targets) in enumerate(pbar, start=1):
        images = images.to(device)

        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss, loss_dict = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss, loss_dict = criterion(outputs, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

        loss_value = float(loss.item())

        total_loss += loss_value
        total_obj += float(loss_dict["loss_obj"].item())
        total_cls += float(loss_dict["loss_cls"].item())
        total_box += float(loss_dict["loss_box"].item())
        total_pos += float(loss_dict["num_pos"].item())

        avg_loss = total_loss / step
        avg_obj = total_obj / step
        avg_cls = total_cls / step
        avg_box = total_box / step
        avg_pos = total_pos / step

        pbar.set_postfix(
            {
                "loss": f"{avg_loss:.4f}",
                "obj": f"{avg_obj:.4f}",
                "cls": f"{avg_cls:.4f}",
                "box": f"{avg_box:.4f}",
                "pos": f"{avg_pos:.1f}",
            }
        )

    num_steps = max(len(train_loader), 1)

    return {
        "loss": total_loss / num_steps,
        "loss_obj": total_obj / num_steps,
        "loss_cls": total_cls / num_steps,
        "loss_box": total_box / num_steps,
        "num_pos": total_pos / num_steps,
    }


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_map: float,
    args,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_map": best_map,
        "args": vars(args),
        "class_names": CLASS_NAMES,
    }

    torch.save(checkpoint, path)


def main():
    args = parse_args()
    set_seed(42)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("Training TinyAnchorDetector")
    print("=" * 80)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Train data: {args.train_data}")
    print(f"Val data: {args.val_data}")
    print(f"Train image dir: {args.image_dir}")
    print(f"Val image dir: {args.val_image_dir}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print("=" * 80)

    train_dataset = DetectionDataset(
        annotation_path=args.train_data,
        image_dir=args.image_dir,
        image_size=args.image_size,
        train=True,
        hflip_prob=0.5,
        color_jitter=True,
        normalize=True,
    )

    val_dataset = DetectionDataset(
        annotation_path=args.val_data,
        image_dir=args.val_image_dir,
        image_size=args.image_size,
        train=False,
        hflip_prob=0.0,
        color_jitter=False,
        normalize=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    print(f"Train images: {len(train_dataset)}")
    print(f"Val images: {len(val_dataset)}")
    print(f"Classes: {train_dataset.classes}")

    model = build_model(
        num_classes=args.num_classes,
        image_size=args.image_size,
        pretrained_backbone=args.pretrained_backbone,
    ).to(device)

    criterion = build_loss(
        num_classes=args.num_classes,
        box_loss_weight=5.0,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    use_amp = args.amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_map = -1.0
    best_path = checkpoint_dir / "best.pth"
    last_path = checkpoint_dir / "last.pth"

    for epoch in range(1, args.epochs + 1):
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 80)

        train_metrics = train_one_epoch(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            device=device,
            epoch=epoch,
            scaler=scaler,
            use_amp=use_amp,
        )

        scheduler.step()

        print(
            f"Train | "
            f"loss={train_metrics['loss']:.4f} "
            f"obj={train_metrics['loss_obj']:.4f} "
            f"cls={train_metrics['loss_cls']:.4f} "
            f"box={train_metrics['loss_box']:.4f} "
            f"pos={train_metrics['num_pos']:.1f}"
        )

        # Always save last checkpoint
        save_checkpoint(
            path=last_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_map=best_map,
            args=args,
        )

        if epoch % args.eval_every != 0:
            continue

        # Predict validation set
        predictions = validate_and_predict(
            model=model,
            val_loader=val_loader,
            device=device,
            image_size=args.image_size,
            conf_threshold=args.conf_threshold,
            nms_threshold=args.nms_threshold,
            max_detections=args.max_detections,
        )

        pred_path = Path(args.save_val_predictions)
        score_path = Path(args.save_val_score)

        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(predictions, f, ensure_ascii=False, indent=2)

        # Evaluate validation mAP using official evaluator
        try:
            score = run_evaluator(
                ground_truth_path=args.val_data,
                predictions_path=str(pred_path),
                score_path=str(score_path),
            )

            map_50 = float(score.get("mAP@0.5", 0.0))
            precision = float(score.get("micro_precision", 0.0))
            recall = float(score.get("micro_recall", 0.0))
            points = score.get("performance_points", 0)

            print(
                f"Val | "
                f"mAP@0.5={map_50:.6f} "
                f"precision={precision:.6f} "
                f"recall={recall:.6f} "
                f"points={points}"
            )

            if map_50 > best_map:
                best_map = map_50
                save_checkpoint(
                    path=best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_map=best_map,
                    args=args,
                )

                print(f"Saved new best checkpoint to: {best_path}")
                print(f"Best mAP@0.5: {best_map:.6f}")

        except Exception as exc:
            print(f"Validation evaluator failed: {exc}")
            print("Training continues, but best.pth may not be updated this epoch.")

    print("\n" + "=" * 80)
    print("Training finished")
    print(f"Best checkpoint: {best_path}")
    print(f"Best mAP@0.5: {best_map:.6f}")
    print("=" * 80)


if __name__ == "__main__":
    main()