import argparse
import copy
import importlib.util
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.detector import build_model
from utils.dataset import DetectionDataset, detection_collate_fn
from utils.inference import (
    candidates_from_outputs,
    predictions_from_candidates,
    predictions_from_outputs as postprocess_outputs,
)
from utils.losses import build_loss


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
    parser.add_argument(
        "--model_variant",
        type=str,
        default="baseline",
        choices=["baseline", "tiny_resnet18", "fpn_resnet18", "fpn_resnet34"],
        help="Detector variant; default keeps the original baseline model",
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--conf_threshold", type=float, default=0.25)
    parser.add_argument("--nms_threshold", type=float, default=0.5)
    parser.add_argument(
        "--nms_type",
        type=str,
        default="hard",
        choices=["hard", "soft"],
        help="Use hard class-wise NMS (default) or optional soft NMS",
    )
    parser.add_argument("--soft_nms_sigma", type=float, default=0.5)
    parser.add_argument("--soft_nms_min_score", type=float, default=1e-3)
    parser.add_argument("--max_detections", type=int, default=100)
    parser.add_argument("--candidate_topk", type=int, default=1000)
    parser.add_argument(
        "--max_detections_per_class",
        type=int,
        default=0,
        help="Optional cap after per-class NMS; 0 disables this cap",
    )

    parser.add_argument("--box_loss_weight", type=float, default=5.0)
    parser.add_argument("--cls_loss_weight", type=float, default=1.0)
    parser.add_argument("--obj_loss_weight", type=float, default=1.0)
    parser.add_argument("--positive_iou_threshold", type=float, default=0.5)
    parser.add_argument("--negative_iou_threshold", type=float, default=0.4)
    parser.add_argument(
        "--topk_anchors_per_gt",
        type=int,
        default=1,
        help="Force top-k anchors per GT as positives (>=1)",
    )
    parser.add_argument(
        "--box_loss",
        type=str,
        default="smooth_l1",
        choices=["smooth_l1", "giou", "diou"],
        help="Box regression loss type",
    )
    parser.add_argument("--neg_pos_ratio", type=int, default=3)
    parser.add_argument("--min_negatives_per_image", type=int, default=100)
    parser.add_argument(
        "--focal_obj_gamma",
        type=float,
        default=0.0,
        help="Set > 0 to use focal weighting for objectness loss",
    )
    parser.add_argument("--focal_obj_alpha", type=float, default=0.25)
    parser.add_argument(
        "--focal_objectness",
        action="store_true",
        help="Use focal objectness loss with gamma=2.0, alpha=0.25 unless overridden",
    )
    parser.add_argument(
        "--class_balanced_loss",
        action="store_true",
        help="Use inverse-sqrt class-frequency weights for classification loss",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from a checkpoint, for example ./models/last.pth",
    )
    parser.add_argument(
        "--threshold_sweep",
        action="store_true",
        help="Sweep validation confidence/NMS thresholds at each evaluation",
    )
    parser.add_argument(
        "--class_threshold_sweep",
        action="store_true",
        help="After the global sweep, greedily tune per-class confidence thresholds",
    )
    parser.add_argument(
        "--conf_thresholds",
        type=str,
        default="0.03,0.05,0.07,0.10,0.15,0.20,0.25,0.30",
    )
    parser.add_argument(
        "--nms_thresholds",
        type=str,
        default="0.35,0.40,0.45,0.50,0.55,0.60",
    )
    parser.add_argument(
        "--class_sweep_thresholds",
        type=str,
        default=(
            "person:0.05,0.07,0.10,0.15,0.20;"
            "car:0.05,0.07,0.10,0.15,0.20;"
            "dog:0.03,0.05,0.07,0.10,0.15;"
            "cat:0.03,0.05,0.07,0.10,0.15;"
            "chair:0.05,0.07,0.10,0.15,0.20,0.25,0.30"
        ),
        help="Semicolon-separated per-class confidence grids for class sweep",
    )
    parser.add_argument(
        "--save_threshold_config",
        type=str,
        default=None,
        help="Where to save best validation thresholds; default checkpoint_dir/thresholds.json",
    )

    parser.add_argument(
        "--pretrained_backbone",
        action="store_true",
        help="Use ImageNet pretrained ResNet18 backbone",
    )

    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["cosine", "cosine_warmup", "onecycle"],
    )
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--grad_clip", type=float, default=10.0)

    parser.add_argument(
        "--multi_scale",
        action="store_true",
        help="Enable random multi-scale training for train batches",
    )
    parser.add_argument(
        "--multi_scale_sizes",
        type=str,
        default="384,416,448,480,512",
        help="Comma-separated sizes used by --multi_scale",
    )
    parser.add_argument("--aug_grayscale_prob", type=float, default=0.05)
    parser.add_argument("--aug_blur_prob", type=float, default=0.08)
    parser.add_argument("--aug_sharpness_prob", type=float, default=0.08)

    parser.add_argument("--ema", action="store_true", help="Track EMA weights")
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument(
        "--eval_ema",
        action="store_true",
        help="Evaluate EMA model in addition to raw model when EMA is enabled",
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
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_backbone(model: torch.nn.Module):
    if hasattr(model, "backbone") and isinstance(model.backbone, torch.nn.Module):
        for param in model.backbone.parameters():
            param.requires_grad = False


def unfreeze_backbone(model: torch.nn.Module):
    if hasattr(model, "backbone") and isinstance(model.backbone, torch.nn.Module):
        for param in model.backbone.parameters():
            param.requires_grad = True


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        ema_state = self.module.state_dict()
        model_state = model.state_dict()

        for key, ema_value in ema_state.items():
            model_value = model_state[key]
            if torch.is_floating_point(ema_value):
                ema_value.mul_(self.decay).add_(model_value.detach(), alpha=1.0 - self.decay)
            else:
                ema_value.copy_(model_value)


def parse_int_list(value: str) -> List[int]:
    values = []
    for item in value.split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise ValueError("Expected at least one integer value")
    return values


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    args,
    steps_per_epoch: int,
):
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(args.epochs, 1),
        )
        return scheduler, False

    if args.scheduler == "cosine_warmup":
        total_steps = max(args.epochs * max(steps_per_epoch, 1), 1)
        warmup_steps = min(max(args.warmup_epochs * max(steps_per_epoch, 1), 1), total_steps)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return scheduler, True

    if args.scheduler == "onecycle":
        total_steps = max(args.epochs * max(steps_per_epoch, 1), 1)
        pct_start = min(max(float(args.warmup_epochs) / float(max(args.epochs, 1)), 0.01), 0.5)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=total_steps,
            pct_start=pct_start,
            anneal_strategy="cos",
        )
        return scheduler, True

    raise ValueError(f"Unsupported scheduler: {args.scheduler}")


def maybe_resize_batch_for_multiscale(
    images: torch.Tensor,
    targets: List[Dict[str, torch.Tensor]],
    multi_scale_sizes: List[int] | None,
):
    if not multi_scale_sizes:
        return images, targets

    new_size = int(random.choice(multi_scale_sizes))
    current_h, current_w = int(images.shape[-2]), int(images.shape[-1])
    if new_size == current_h and new_size == current_w:
        return images, targets

    images = F.interpolate(
        images,
        size=(new_size, new_size),
        mode="bilinear",
        align_corners=False,
    )

    scale_x = float(new_size) / float(current_w)
    scale_y = float(new_size) / float(current_h)

    resized_targets = []
    for target in targets:
        updated = dict(target)
        boxes = target["boxes"]
        if boxes.numel() > 0:
            boxes = boxes.clone()
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale_x
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale_y
        updated["boxes"] = boxes
        updated["resized_size"] = torch.tensor([new_size, new_size], dtype=torch.long)
        resized_targets.append(updated)

    return images, resized_targets


@torch.no_grad()
def predictions_from_outputs(
    outputs: Dict[str, torch.Tensor],
    targets: List[Dict[str, torch.Tensor]],
    image_size: int,
    conf_threshold: float,
    nms_threshold: float,
    nms_type: str,
    max_detections: int,
    max_detections_per_class: int = 0,
    soft_nms_sigma: float = 0.5,
    soft_nms_min_score: float = 1e-3,
    class_conf_thresholds=None,
    candidate_topk: int = 1000,
) -> List[Dict]:
    return postprocess_outputs(
        outputs=outputs,
        image_infos=targets,
        image_size=image_size,
        class_names=CLASS_NAMES,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
        nms_type=nms_type,
        max_detections=max_detections,
        max_detections_per_class=max_detections_per_class,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_min_score=soft_nms_min_score,
        class_conf_thresholds=class_conf_thresholds,
        candidate_topk=candidate_topk,
    )


@torch.no_grad()
def validate_and_predict(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    image_size: int,
    conf_threshold: float,
    nms_threshold: float,
    nms_type: str,
    max_detections: int,
    max_detections_per_class: int = 0,
    soft_nms_sigma: float = 0.5,
    soft_nms_min_score: float = 1e-3,
    class_conf_thresholds=None,
    candidate_topk: int = 1000,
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
            nms_type=nms_type,
            max_detections=max_detections,
            max_detections_per_class=max_detections_per_class,
            soft_nms_sigma=soft_nms_sigma,
            soft_nms_min_score=soft_nms_min_score,
            class_conf_thresholds=class_conf_thresholds,
            candidate_topk=candidate_topk,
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


def parse_float_list(value: str) -> List[float]:
    values = []
    for item in value.split(","):
        item = item.strip()
        if item:
            values.append(float(item))
    if not values:
        raise ValueError("Expected at least one threshold value")
    return values


def parse_class_threshold_grid(value: str, fallback: List[float]) -> Dict[str, List[float]]:
    result = {class_name: list(fallback) for class_name in CLASS_NAMES}
    if not value:
        return result

    for class_part in value.split(";"):
        class_part = class_part.strip()
        if not class_part:
            continue
        if ":" not in class_part:
            raise ValueError(
                "Class threshold grids must use 'class:v1,v2' entries"
            )
        class_name, thresholds = class_part.split(":", 1)
        class_name = class_name.strip()
        if class_name not in result:
            raise ValueError(f"Unknown class in class_sweep_thresholds: {class_name}")
        result[class_name] = parse_float_list(thresholds)

    return result


def threshold_config_path(args, checkpoint_dir: Path) -> Path:
    if args.save_threshold_config:
        return Path(args.save_threshold_config)
    return checkpoint_dir / "thresholds.json"


def load_evaluator_context(ground_truth_path: str, max_detections: int):
    gt_path = Path(ground_truth_path)
    public_dir = gt_path.parent.parent
    evaluator_path = public_dir / "tools" / "evaluate_predictions.py"

    if not evaluator_path.exists():
        raise FileNotFoundError(f"Cannot find evaluator script: {evaluator_path}")

    spec = importlib.util.spec_from_file_location(
        "assignment_evaluate_predictions",
        evaluator_path,
    )
    if spec is None:
        raise FileNotFoundError(f"Cannot create module spec for: {evaluator_path}")
    if spec.loader is None:
        raise FileNotFoundError(f"Cannot create module loader for: {evaluator_path}")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    with open(gt_path, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    classes, image_info = evaluator.validate_ground_truth(ground_truth)
    return {
        "evaluator": evaluator,
        "ground_truth": ground_truth,
        "classes": classes,
        "image_info": image_info,
        "max_detections": max_detections,
    }


def evaluate_predictions_in_memory(context: Dict, predictions: List[Dict]) -> Dict:
    evaluator = context["evaluator"]
    normalized = evaluator.normalize_predictions(
        predictions,
        classes=context["classes"],
        image_info=context["image_info"],
        max_detections_per_image=context["max_detections"],
        require_complete=True,
    )
    return evaluator.evaluate(
        ground_truth=context["ground_truth"],
        predictions=normalized,
        classes=context["classes"],
        iou_threshold=0.5,
    )


def score_is_better(score: Dict, best_score: Dict | None) -> bool:
    if best_score is None:
        return True
    score_map = float(score.get("mAP@0.5", 0.0))
    best_map = float(best_score.get("mAP@0.5", 0.0))
    if score_map > best_map + 1e-9:
        return True
    if abs(score_map - best_map) <= 1e-9:
        return float(score.get("micro_precision", 0.0)) > float(
            best_score.get("micro_precision", 0.0)
        )
    return False


def summarize_threshold_config(config: Dict, score: Dict) -> Dict:
    result = {
        "conf_threshold": float(config["conf_threshold"]),
        "nms_threshold": float(config["nms_threshold"]),
        "nms_type": str(config.get("nms_type", "hard")),
        "soft_nms_sigma": float(config.get("soft_nms_sigma", 0.5)),
        "soft_nms_min_score": float(config.get("soft_nms_min_score", 1e-3)),
        "max_detections": int(config["max_detections"]),
        "max_detections_per_class": int(config.get("max_detections_per_class", 0)),
        "class_conf_thresholds": config.get("class_conf_thresholds"),
        "mAP@0.5": float(score.get("mAP@0.5", 0.0)),
        "micro_precision": float(score.get("micro_precision", 0.0)),
        "micro_recall": float(score.get("micro_recall", 0.0)),
    }
    return result


def save_threshold_config(path: Path, config: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def print_per_class_metrics(score: Dict):
    per_class = score.get("per_class", {})
    if not per_class:
        return
    print("Per-class AP:")
    for class_name in CLASS_NAMES:
        metrics = per_class.get(class_name, {})
        print(
            f"  {class_name:<6} "
            f"AP={float(metrics.get('ap', 0.0)):.6f} "
            f"P={float(metrics.get('precision', 0.0)):.6f} "
            f"R={float(metrics.get('recall', 0.0)):.6f} "
            f"pred={int(metrics.get('num_predictions', 0))} "
            f"gt={int(metrics.get('num_ground_truth', 0))}"
        )


def compute_class_weights(dataset: DetectionDataset) -> torch.Tensor:
    counts = torch.zeros((len(CLASS_NAMES),), dtype=torch.float32)
    for anns in dataset.anns_by_image.values():
        for ann in anns:
            class_name = ann.get("class")
            if class_name in dataset.class_to_idx:
                counts[dataset.class_to_idx[class_name]] += 1.0

    safe_counts = counts.clamp(min=1.0)
    weights = 1.0 / torch.sqrt(safe_counts)
    weights = weights / weights.mean().clamp(min=1e-6)

    print("Class counts:", {name: int(counts[i].item()) for i, name in enumerate(CLASS_NAMES)})
    print(
        "Class weights:",
        {name: round(float(weights[i].item()), 4) for i, name in enumerate(CLASS_NAMES)},
    )
    return weights


@torch.no_grad()
def collect_validation_candidates(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    image_size: int,
    min_conf_threshold: float,
    candidate_topk: int,
) -> List[Dict]:
    model.eval()

    candidates = []
    pbar = tqdm(val_loader, desc="Collecting validation candidates", leave=False)
    for images, targets in pbar:
        images = images.to(device)
        outputs = model(images)
        candidates.extend(
            candidates_from_outputs(
                outputs=outputs,
                image_infos=targets,
                image_size=image_size,
                min_conf_threshold=min_conf_threshold,
                candidate_topk=candidate_topk,
            )
        )

    return candidates


def predictions_for_config(candidates: List[Dict], config: Dict) -> List[Dict]:
    return predictions_from_candidates(
        candidates=candidates,
        class_names=CLASS_NAMES,
        conf_threshold=float(config["conf_threshold"]),
        nms_threshold=float(config["nms_threshold"]),
        nms_type=str(config.get("nms_type", "hard")),
        max_detections=int(config["max_detections"]),
        max_detections_per_class=int(config.get("max_detections_per_class", 0)),
        soft_nms_sigma=float(config.get("soft_nms_sigma", 0.5)),
        soft_nms_min_score=float(config.get("soft_nms_min_score", 1e-3)),
        class_conf_thresholds=config.get("class_conf_thresholds"),
    )


def sweep_validation_thresholds(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    image_size: int,
    args,
) -> tuple[List[Dict], Dict, Dict]:
    conf_values = parse_float_list(args.conf_thresholds)
    nms_values = parse_float_list(args.nms_thresholds)
    class_threshold_values = parse_class_threshold_grid(
        args.class_sweep_thresholds,
        conf_values,
    )
    all_threshold_values = list(conf_values)
    if args.class_threshold_sweep:
        for values in class_threshold_values.values():
            all_threshold_values.extend(values)
    min_conf = min(all_threshold_values + [args.conf_threshold])

    candidates = collect_validation_candidates(
        model=model,
        val_loader=val_loader,
        device=device,
        image_size=image_size,
        min_conf_threshold=min_conf,
        candidate_topk=args.candidate_topk,
    )
    eval_context = load_evaluator_context(args.val_data, args.max_detections)

    best_config = None
    best_score = None
    best_predictions = []
    grid_results = []

    for conf_threshold, nms_threshold in itertools.product(conf_values, nms_values):
        config = {
            "conf_threshold": conf_threshold,
            "nms_threshold": nms_threshold,
            "nms_type": args.nms_type,
            "soft_nms_sigma": args.soft_nms_sigma,
            "soft_nms_min_score": args.soft_nms_min_score,
            "max_detections": args.max_detections,
            "max_detections_per_class": args.max_detections_per_class,
            "class_conf_thresholds": None,
        }
        predictions = predictions_for_config(candidates, config)
        score = evaluate_predictions_in_memory(eval_context, predictions)
        grid_results.append(summarize_threshold_config(config, score))

        if score_is_better(score, best_score):
            best_config = config
            best_score = score
            best_predictions = predictions

    if args.class_threshold_sweep and best_config is not None:
        class_thresholds = {
            class_name: float(best_config["conf_threshold"])
            for class_name in CLASS_NAMES
        }
        class_grid_results = []

        for class_name in CLASS_NAMES:
            class_best_threshold = class_thresholds[class_name]
            class_best_score = best_score
            class_best_predictions = best_predictions

            for conf_threshold in class_threshold_values[class_name]:
                trial_thresholds = dict(class_thresholds)
                trial_thresholds[class_name] = conf_threshold
                trial_config = {
                    "conf_threshold": best_config["conf_threshold"],
                    "nms_threshold": best_config["nms_threshold"],
                    "nms_type": best_config.get("nms_type", args.nms_type),
                    "soft_nms_sigma": best_config.get("soft_nms_sigma", args.soft_nms_sigma),
                    "soft_nms_min_score": best_config.get(
                        "soft_nms_min_score",
                        args.soft_nms_min_score,
                    ),
                    "max_detections": args.max_detections,
                    "max_detections_per_class": args.max_detections_per_class,
                    "class_conf_thresholds": trial_thresholds,
                }
                predictions = predictions_for_config(candidates, trial_config)
                score = evaluate_predictions_in_memory(eval_context, predictions)
                trial_summary = summarize_threshold_config(trial_config, score)
                trial_summary["sweep_class"] = class_name
                trial_summary["sweep_threshold"] = conf_threshold
                class_grid_results.append(trial_summary)

                if score_is_better(score, class_best_score):
                    class_best_threshold = conf_threshold
                    class_best_score = score
                    class_best_predictions = predictions

            if class_best_score is not None and score_is_better(
                class_best_score,
                best_score,
            ):
                class_thresholds[class_name] = class_best_threshold
                best_config = {
                    "conf_threshold": best_config["conf_threshold"],
                    "nms_threshold": best_config["nms_threshold"],
                    "nms_type": best_config.get("nms_type", args.nms_type),
                    "soft_nms_sigma": best_config.get("soft_nms_sigma", args.soft_nms_sigma),
                    "soft_nms_min_score": best_config.get(
                        "soft_nms_min_score",
                        args.soft_nms_min_score,
                    ),
                    "max_detections": args.max_detections,
                    "max_detections_per_class": args.max_detections_per_class,
                    "class_conf_thresholds": dict(class_thresholds),
                }
                best_score = class_best_score
                best_predictions = class_best_predictions
    else:
        class_grid_results = []

    if best_config is None or best_score is None:
        raise ValueError("Threshold sweep failed: best_config or best_score is None")

    threshold_summary = summarize_threshold_config(best_config, best_score)
    threshold_summary["grid_results"] = grid_results
    threshold_summary["class_grid_results"] = class_grid_results
    threshold_summary["source"] = "validation_threshold_sweep"

    return best_predictions, best_score, threshold_summary


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    scheduler=None,
    step_scheduler_per_batch: bool = False,
    scaler=None,
    use_amp: bool = False,
    grad_clip: float = 10.0,
    multi_scale_sizes: List[int] | None = None,
    ema_model: ModelEMA | None = None,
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
        images, targets = maybe_resize_batch_for_multiscale(
            images,
            targets,
            multi_scale_sizes=multi_scale_sizes,
        )

        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss, loss_dict = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss, loss_dict = criterion(outputs, targets)

            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        if scheduler is not None and step_scheduler_per_batch:
            scheduler.step()

        if ema_model is not None:
            ema_model.update(model)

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
    scheduler,
    epoch: int,
    best_map: float,
    args,
    scaler=None,
    ema_model: ModelEMA | None = None,
    threshold_config: Dict | None = None,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_map": best_map,
        "args": vars(args),
        "class_names": CLASS_NAMES,
        "threshold_config": threshold_config,
    }

    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    if ema_model is not None:
        checkpoint["ema_state_dict"] = ema_model.module.state_dict()

    torch.save(checkpoint, path)


def load_training_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    scaler=None,
    ema_model: ModelEMA | None = None,
) -> tuple[int, float, Dict | None]:
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if ema_model is not None and checkpoint.get("ema_state_dict") is not None:
        ema_model.module.load_state_dict(checkpoint["ema_state_dict"], strict=True)

    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_map = float(checkpoint.get("best_map", -1.0))
    threshold_config = checkpoint.get("threshold_config")
    return start_epoch, best_map, threshold_config


def main():
    args = parse_args()
    set_seed(42)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print(f"Training detector variant: {args.model_variant}")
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
        grayscale_prob=args.aug_grayscale_prob,
        blur_prob=args.aug_blur_prob,
        sharpness_prob=args.aug_sharpness_prob,
        normalize=True,
    )

    val_dataset = DetectionDataset(
        annotation_path=args.val_data,
        image_dir=args.val_image_dir,
        image_size=args.image_size,
        train=False,
        hflip_prob=0.0,
        color_jitter=False,
        grayscale_prob=0.0,
        blur_prob=0.0,
        sharpness_prob=0.0,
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

    use_pretrained_backbone = args.pretrained_backbone and args.resume is None
    if args.pretrained_backbone and args.resume is not None:
        print("Resume checkpoint provided; skipping ImageNet weight initialization.")

    model = build_model(
        num_classes=args.num_classes,
        image_size=args.image_size,
        pretrained_backbone=use_pretrained_backbone,
        model_variant=args.model_variant,
    ).to(device)

    focal_obj_gamma = args.focal_obj_gamma
    focal_obj_alpha = args.focal_obj_alpha
    if args.focal_objectness:
        focal_obj_gamma = 2.0 if focal_obj_gamma <= 0 else focal_obj_gamma
        focal_obj_alpha = 0.25

    class_weights = compute_class_weights(train_dataset) if args.class_balanced_loss else None

    criterion = build_loss(
        num_classes=args.num_classes,
        positive_iou_threshold=args.positive_iou_threshold,
        negative_iou_threshold=args.negative_iou_threshold,
        topk_anchors_per_gt=args.topk_anchors_per_gt,
        neg_pos_ratio=args.neg_pos_ratio,
        min_negatives_per_image=args.min_negatives_per_image,
        box_loss_weight=args.box_loss_weight,
        cls_loss_weight=args.cls_loss_weight,
        obj_loss_weight=args.obj_loss_weight,
        box_loss=args.box_loss,
        focal_obj_gamma=focal_obj_gamma,
        focal_obj_alpha=focal_obj_alpha,
        class_weights=class_weights,
    ).to(device)

    if focal_obj_gamma > 0:
        print(f"Using focal objectness: gamma={focal_obj_gamma}, alpha={focal_obj_alpha}")
    print(f"Box loss: {args.box_loss} | topk_anchors_per_gt={args.topk_anchors_per_gt}")
    print(f"Scheduler: {args.scheduler} | grad_clip={args.grad_clip}")
    if args.nms_type == "soft":
        print(
            f"Validation NMS: soft (sigma={args.soft_nms_sigma}, min_score={args.soft_nms_min_score})"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler, step_scheduler_per_batch = build_scheduler(
        optimizer=optimizer,
        args=args,
        steps_per_epoch=max(len(train_loader), 1),
    )

    ema_model = ModelEMA(model, decay=args.ema_decay) if args.ema else None
    if ema_model is not None:
        print(f"EMA enabled: decay={args.ema_decay}")

    use_amp = args.amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    best_map = -1.0
    best_path = checkpoint_dir / "best.pth"
    last_path = checkpoint_dir / "last.pth"
    threshold_path = threshold_config_path(args, checkpoint_dir)
    best_threshold_config = {
        "conf_threshold": args.conf_threshold,
        "nms_threshold": args.nms_threshold,
        "nms_type": args.nms_type,
        "soft_nms_sigma": args.soft_nms_sigma,
        "soft_nms_min_score": args.soft_nms_min_score,
        "max_detections": args.max_detections,
        "max_detections_per_class": args.max_detections_per_class,
        "class_conf_thresholds": None,
        "source": "fixed_cli_thresholds",
    }

    multi_scale_sizes = parse_int_list(args.multi_scale_sizes) if args.multi_scale else None
    if multi_scale_sizes:
        print(f"Using multi-scale sizes: {multi_scale_sizes}")

    start_epoch = 1
    if args.resume:
        start_epoch, best_map, loaded_threshold_config = load_training_checkpoint(
            path=Path(args.resume),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            scaler=scaler,
            ema_model=ema_model,
        )
        if loaded_threshold_config:
            best_threshold_config = loaded_threshold_config
        print(f"Resumed from {args.resume}")
        print(f"Starting at epoch {start_epoch}; best mAP@0.5={best_map:.6f}")

    for epoch in range(start_epoch, args.epochs + 1):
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
            scheduler=scheduler,
            step_scheduler_per_batch=step_scheduler_per_batch,
            scaler=scaler,
            use_amp=use_amp,
            grad_clip=args.grad_clip,
            multi_scale_sizes=multi_scale_sizes,
            ema_model=ema_model,
        )

        if scheduler is not None and not step_scheduler_per_batch:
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
            scheduler=scheduler,
            epoch=epoch,
            best_map=best_map,
            args=args,
            scaler=scaler,
            ema_model=ema_model,
            threshold_config=best_threshold_config,
        )

        if epoch % args.eval_every != 0:
            continue

        pred_path = Path(args.save_val_predictions)
        score_path = Path(args.save_val_score)

        try:
            eval_models = [("model", model)]
            if ema_model is not None:
                eval_models.append(("ema", ema_model.module))

            best_eval = None
            for eval_name, eval_model in eval_models:
                if args.threshold_sweep:
                    eval_predictions, eval_score, eval_threshold_config = sweep_validation_thresholds(
                        model=eval_model,
                        val_loader=val_loader,
                        device=device,
                        image_size=args.image_size,
                        args=args,
                    )
                else:
                    eval_threshold_config = {
                        "conf_threshold": args.conf_threshold,
                        "nms_threshold": args.nms_threshold,
                        "nms_type": args.nms_type,
                        "soft_nms_sigma": args.soft_nms_sigma,
                        "soft_nms_min_score": args.soft_nms_min_score,
                        "max_detections": args.max_detections,
                        "max_detections_per_class": args.max_detections_per_class,
                        "class_conf_thresholds": None,
                        "source": "fixed_cli_thresholds",
                    }
                    eval_predictions = validate_and_predict(
                        model=eval_model,
                        val_loader=val_loader,
                        device=device,
                        image_size=args.image_size,
                        conf_threshold=args.conf_threshold,
                        nms_threshold=args.nms_threshold,
                        nms_type=args.nms_type,
                        max_detections=args.max_detections,
                        max_detections_per_class=args.max_detections_per_class,
                        soft_nms_sigma=args.soft_nms_sigma,
                        soft_nms_min_score=args.soft_nms_min_score,
                        candidate_topk=args.candidate_topk,
                    )

                    eval_pred_path = pred_path.with_name(f"{pred_path.stem}_{eval_name}{pred_path.suffix}")
                    eval_score_path = score_path.with_name(
                        f"{score_path.stem}_{eval_name}{score_path.suffix}"
                    )
                    with open(eval_pred_path, "w", encoding="utf-8") as f:
                        json.dump(eval_predictions, f, ensure_ascii=False, indent=2)
                    eval_score = run_evaluator(
                        ground_truth_path=args.val_data,
                        predictions_path=str(eval_pred_path),
                        score_path=str(eval_score_path),
                    )

                if best_eval is None or score_is_better(eval_score, best_eval["score"]):
                    best_eval = {
                        "name": eval_name,
                        "model": eval_model,
                        "predictions": eval_predictions,
                        "score": eval_score,
                        "threshold_config": eval_threshold_config,
                    }

            if best_eval is None:
                raise ValueError("Validation produced no evaluation result")

            predictions = best_eval["predictions"]
            score = best_eval["score"]
            current_threshold_config = dict(best_eval["threshold_config"])
            current_threshold_config["eval_source"] = best_eval["name"]

            with open(pred_path, "w", encoding="utf-8") as f:
                json.dump(predictions, f, ensure_ascii=False, indent=2)
            with open(score_path, "w", encoding="utf-8") as f:
                json.dump(score, f, ensure_ascii=False, indent=2)

            map_50 = float(score.get("mAP@0.5", 0.0))
            precision = float(score.get("micro_precision", 0.0))
            recall = float(score.get("micro_recall", 0.0))
            points = score.get("performance_points", 0)
            current_threshold_config = dict(current_threshold_config)
            current_threshold_config.update(
                {
                    "mAP@0.5": map_50,
                    "micro_precision": precision,
                    "micro_recall": recall,
                }
            )

            print(
                f"Val | "
                f"mAP@0.5={map_50:.6f} "
                f"precision={precision:.6f} "
                f"recall={recall:.6f} "
                f"points={points} "
                f"source={current_threshold_config.get('eval_source', 'model')}"
            )
            print_per_class_metrics(score)
            print(
                "Thresholds | "
                f"conf={float(current_threshold_config['conf_threshold']):.2f} "
                f"nms={float(current_threshold_config['nms_threshold']):.2f} "
                f"nms_type={current_threshold_config.get('nms_type', 'hard')} "
                f"max_det={int(current_threshold_config['max_detections'])} "
                f"max_det_cls={int(current_threshold_config.get('max_detections_per_class', 0))}"
            )
            if current_threshold_config.get("class_conf_thresholds"):
                print(
                    "Class thresholds | "
                    + ", ".join(
                        f"{name}={float(value):.2f}"
                        for name, value in current_threshold_config[
                            "class_conf_thresholds"
                        ].items()
                    )
                )

            if map_50 > best_map:
                best_map = map_50
                best_threshold_config = current_threshold_config
                save_checkpoint(
                    path=best_path,
                    model=best_eval["model"],
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    best_map=best_map,
                    args=args,
                    scaler=scaler,
                    ema_model=ema_model,
                    threshold_config=best_threshold_config,
                )
                save_threshold_config(threshold_path, best_threshold_config)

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
