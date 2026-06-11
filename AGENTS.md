# AI Agent Guide (Chat)

Full specification: [project.md](project.md)

## Purpose
This workspace currently contains the assignment specification only. Use this guide to keep chat responses and code generation aligned with grading and format requirements.

## Non-Negotiable Constraints
- Build object detection from scratch.
- Do not use complete detector frameworks or prebuilt detector models (YOLOv5/v8, Detectron2, MMDetection, Faster R-CNN/SSD detector implementations).
- PyTorch and basic neural network layers are allowed.
- Pretrained feature backbones are allowed only if the assignment policy permits.

## Required Commands
- Train:
  - `python train.py --train_data ./public/annotations/train.json --val_data ./public/annotations/val.json --image_dir ./public/train/images --val_image_dir ./public/val/images --checkpoint_dir ./models/`
- Predict:
  - `python predict.py --image_dir /path/to/images --output predictions.json`
- Evaluate (local check):
  - `python public/tools/evaluate_predictions.py --ground_truth public/annotations/val.json --predictions val_predictions.json --output val_score.json`

## Output Contract
- `predictions.json` must be a JSON array.
- Each item must include `image_id` and `boxes`.
- `boxes` may be empty (`[]`) when no detections are found.
- Each box item must include:
  - `class` in: person, car, dog, cat, chair
  - `confidence` in [0, 1]
  - `bbox` as `[xmin, ymin, xmax, ymax]`
- Bounding boxes must be in original image pixel coordinates.

## High-Risk Mistakes To Avoid
- Emitting box coordinates in resized/normalized space instead of original image space.
- Applying global NMS instead of per-class NMS.
- Omitting entries for images with no detections.
- Producing invalid class names or malformed JSON.

## Chat Response Priorities
When helping in chat, prioritize in this order:
1. Correct data pipeline (reader, resize/normalize, multi-object handling, augmentation with horizontal flip).
2. Valid detector head and losses (classification + localization + objectness if used).
3. Correct inference steps (confidence threshold, per-class NMS, coordinate restoration).
4. Compliance with command signatures and output schema.

## Source of Truth
- Keep implementation details consistent with [project.md](project.md).
- If a conflict appears, follow [project.md](project.md).
