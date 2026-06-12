# Custom Object Detection Assignment

This project implements a custom anchor-based object detector for five classes:
`person`, `car`, `dog`, `cat`, and `chair`.

The detector uses a CNN feature extractor, custom anchor generation, custom
matching, custom losses, custom inference thresholding, and class-wise NMS. It
does not use prebuilt detector frameworks or pretrained detector models.

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

If your environment only exposes `python3`, run the same commands with
`python3` instead of `python`.

## Training

Required training command:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/
```

The best checkpoint is saved to:

```text
./models/best.pth
```

The last checkpoint is saved to:

```text
./models/last.pth
```

## FPN Experiment

The baseline model remains the default. The stronger experimental detector is
enabled with:

```text
--model_variant fpn_resnet18
```

This variant uses the same ResNet C3/C4/C5 backbone outputs, adds a custom FPN
with lateral 1x1 convolutions, nearest-neighbor top-down additions, and 3x3
GroupNorm smoothing blocks, then runs custom detection heads on P3/P4/P5.
It keeps the same anchor generator and prediction contract as the baseline.

Recommended first FPN run:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models_fpn/ \
  --epochs 40 \
  --batch_size 8 \
  --lr 3e-4 \
  --amp \
  --pretrained_backbone \
  --threshold_sweep \
  --class_threshold_sweep \
  --model_variant fpn_resnet18 \
  --focal_objectness \
  --class_balanced_loss \
  --topk_anchors_per_gt 3 \
  --box_loss diou \
  --scheduler cosine_warmup \
  --warmup_epochs 2 \
  --grad_clip 1.0 \
  --multi_scale \
  --ema
```

Optional 512 image-size run:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models_fpn_512/ \
  --epochs 40 \
  --batch_size 4 \
  --lr 2e-4 \
  --amp \
  --pretrained_backbone \
  --threshold_sweep \
  --class_threshold_sweep \
  --model_variant fpn_resnet18 \
  --image_size 512 \
  --focal_objectness
```

The FPN checkpoint is not compatible with the old baseline checkpoint because
the architecture has new FPN and head parameters. Train it from scratch.

## Baseline Fine-Tuning

Fine-tuning command after you already have `models/last.pth`:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/ \
  --epochs 70 \
  --batch_size 8 \
  --lr 5e-5 \
  --amp \
  --pretrained_backbone \
  --threshold_sweep \
  --class_threshold_sweep \
  --resume ./models/last.pth
```

The threshold sweep defaults cover global confidence values
`0.03,0.05,0.07,0.10,0.15,0.20,0.25,0.30` and NMS values
`0.35,0.40,0.45,0.50,0.55,0.60`, plus class-specific confidence ranges for
`person`, `car`, `dog`, `cat`, and `chair`.

Resume training:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/ \
  --resume ./models/last.pth
```

Optional: `--pretrained_backbone` uses ImageNet ResNet18 classification weights
as the feature extractor. Use it only if your assignment policy allows
pretrained classification backbones.

## Inference

Required prediction command:

```bash
python predict.py --image_dir /path/to/images --output predictions.json
```

By default, inference loads:

```text
./models/best.pth
```

You can override the checkpoint:

```bash
python predict.py \
  --image_dir /path/to/images \
  --output predictions.json \
  --checkpoint ./models/best.pth
```

If `models/thresholds.json` exists, `predict.py` uses the saved validation
thresholds unless overridden by CLI flags.

FPN inference:

```bash
python predict.py \
  --image_dir /path/to/images \
  --output predictions.json \
  --checkpoint ./models_fpn/best.pth
```

The model variant is read from the checkpoint. Use the default
`./models/best.pth` command to fall back to the old baseline.

## Diagnostics

Anchor coverage report:

```bash
python analyze_anchors.py \
  --annotations ./public/annotations/train.json \
  --image_size 416
```

Full dataset and anchor diagnostics report:

```bash
python tools/analyze_dataset.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --output analysis_report.json
```

Optional Soft-NMS inference:

```bash
python predict.py \
  --image_dir /path/to/images \
  --output predictions.json \
  --checkpoint ./models_fpn/best.pth \
  --nms_type soft \
  --soft_nms_sigma 0.5
```

## Local Evaluation

Generate validation predictions, then run:

```bash
python public/tools/evaluate_predictions.py \
  --ground_truth public/annotations/val.json \
  --predictions val_predictions.json \
  --output val_score.json
```

`predictions.json` is a JSON array. Every image appears exactly once, and images
with no detections contain `"boxes": []`.
