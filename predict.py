import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.detector import build_model
from utils.dataset import InferenceImageDataset
from utils.inference import DEFAULT_CLASS_NAMES, predictions_from_outputs


def parse_args():
    parser = argparse.ArgumentParser(description="Run custom detector inference")
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="./models/best.pth")
    parser.add_argument("--threshold_config", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument(
        "--model_variant",
        type=str,
        default=None,
        choices=["baseline", "tiny_resnet18", "fpn_resnet18", "fpn_resnet34"],
        help="Override model variant saved in the checkpoint",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--conf_threshold", type=float, default=None)
    parser.add_argument("--nms_threshold", type=float, default=None)
    parser.add_argument(
        "--nms_type",
        type=str,
        default=None,
        choices=["hard", "soft"],
    )
    parser.add_argument("--soft_nms_sigma", type=float, default=None)
    parser.add_argument("--soft_nms_min_score", type=float, default=None)
    parser.add_argument("--max_detections", type=int, default=None)
    parser.add_argument("--max_detections_per_class", type=int, default=None)
    parser.add_argument(
        "--class_conf_thresholds",
        type=str,
        default=None,
        help=(
            "Optional JSON/dict path or comma list, e.g. "
            "'person:0.2,car:0.25,dog:0.15,cat:0.15,chair:0.3'"
        ),
    )
    return parser.parse_args()


def inference_collate_fn(batch):
    images, infos = zip(*batch)
    return torch.stack(images, dim=0), list(infos)


def load_json_if_exists(path: Path) -> Dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_checkpoint(path: Path, device: torch.device) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def parse_class_thresholds(value: str | None, class_names: List[str]):
    if not value:
        return None

    maybe_path = Path(value)
    if maybe_path.exists():
        data = load_json_if_exists(maybe_path)
        if "class_conf_thresholds" in data:
            data = data["class_conf_thresholds"]
        return {name: float(data[name]) for name in class_names if name in data}

    value = value.strip()
    if value.startswith("{"):
        data = json.loads(value)
        return {name: float(data[name]) for name in class_names if name in data}

    parts = [part.strip() for part in value.split(",") if part.strip()]
    if all(":" in part for part in parts):
        parsed = {}
        for part in parts:
            name, threshold = part.split(":", 1)
            parsed[name.strip()] = float(threshold)
        return {name: parsed[name] for name in class_names if name in parsed}

    values = [float(part) for part in parts]
    if len(values) != len(class_names):
        raise ValueError(
            f"Expected {len(class_names)} comma-separated class thresholds"
        )
    return dict(zip(class_names, values))


def resolve_threshold_config(args, checkpoint: Dict, checkpoint_path: Path):
    config = {
        "conf_threshold": 0.25,
        "nms_threshold": 0.5,
        "nms_type": "hard",
        "soft_nms_sigma": 0.5,
        "soft_nms_min_score": 1e-3,
        "max_detections": 100,
        "max_detections_per_class": 0,
        "class_conf_thresholds": None,
    }

    ckpt_config = checkpoint.get("threshold_config")
    if isinstance(ckpt_config, dict):
        config.update({k: v for k, v in ckpt_config.items() if v is not None})

    sibling_config = checkpoint_path.with_name("thresholds.json")
    if args.threshold_config:
        file_config = load_json_if_exists(Path(args.threshold_config))
        config.update({k: v for k, v in file_config.items() if v is not None})
    elif sibling_config.exists():
        file_config = load_json_if_exists(sibling_config)
        config.update({k: v for k, v in file_config.items() if v is not None})

    if args.conf_threshold is not None:
        config["conf_threshold"] = args.conf_threshold
    if args.nms_threshold is not None:
        config["nms_threshold"] = args.nms_threshold
    if args.nms_type is not None:
        config["nms_type"] = args.nms_type
    if args.soft_nms_sigma is not None:
        config["soft_nms_sigma"] = args.soft_nms_sigma
    if args.soft_nms_min_score is not None:
        config["soft_nms_min_score"] = args.soft_nms_min_score
    if args.max_detections is not None:
        config["max_detections"] = args.max_detections
    if args.max_detections_per_class is not None:
        config["max_detections_per_class"] = args.max_detections_per_class
    if args.class_conf_thresholds is not None:
        config["class_conf_thresholds"] = parse_class_thresholds(
            args.class_conf_thresholds,
            DEFAULT_CLASS_NAMES,
        )

    return config


@torch.no_grad()
def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, device)

    saved_args = checkpoint.get("args", {})
    image_size = args.image_size or int(saved_args.get("image_size", 416))
    num_classes = int(saved_args.get("num_classes", args.num_classes))
    model_variant = args.model_variant or saved_args.get("model_variant", "baseline")

    model = build_model(
        num_classes=num_classes,
        image_size=image_size,
        pretrained_backbone=False,
        model_variant=model_variant,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    threshold_config = resolve_threshold_config(args, checkpoint, checkpoint_path)

    dataset = InferenceImageDataset(
        image_dir=args.image_dir,
        image_size=image_size,
        normalize=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=inference_collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    predictions = []
    for images, infos in tqdm(loader, desc="Predicting"):
        images = images.to(device)
        outputs = model(images)
        predictions.extend(
            predictions_from_outputs(
                outputs=outputs,
                image_infos=infos,
                image_size=image_size,
                class_names=DEFAULT_CLASS_NAMES,
                conf_threshold=float(threshold_config["conf_threshold"]),
                nms_threshold=float(threshold_config["nms_threshold"]),
                nms_type=str(threshold_config.get("nms_type", "hard")),
                max_detections=int(threshold_config["max_detections"]),
                max_detections_per_class=int(
                    threshold_config.get("max_detections_per_class", 0)
                ),
                soft_nms_sigma=float(threshold_config.get("soft_nms_sigma", 0.5)),
                soft_nms_min_score=float(threshold_config.get("soft_nms_min_score", 1e-3)),
                class_conf_thresholds=threshold_config.get("class_conf_thresholds"),
            )
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(predictions)} image predictions to {output_path}")


if __name__ == "__main__":
    main()
