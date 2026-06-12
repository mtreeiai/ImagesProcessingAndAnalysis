You are an expert computer vision engineer. I want you to create a stronger experimental branch of my custom object detection assignment project.

Current baseline:

* Custom anchor-based detector.
* 5 classes: person, car, dog, cat, chair.
* Current best validation mAP@0.5: 0.642243.
* The model plateaus around 0.63–0.64 after 50 epochs.
* Weakest class is chair.
* Main issue: many false positives and relatively low precision.
* Current model is submission-safe, so do not break the existing required commands.

Important:
Before modifying anything, preserve the current baseline:

* Do not delete existing train.py / predict.py functionality.
* Do not remove the current detector.
* Do not overwrite the known-good checkpoint.
* The current best model should remain a fallback.
* If you change architecture, assume we must train from scratch.

Assignment restrictions:

* Do NOT use complete pretrained object detectors.
* Do NOT use YOLOv5/v8, Detectron2, MMDetection, torchvision Faster R-CNN, torchvision SSD, or any prebuilt detection framework.
* You may use PyTorch modules and a pretrained classification backbone if appropriate.
* Anchor generation, matching, detection heads, losses, training loop, inference, thresholding, and NMS must remain custom.

Required commands must still work:
python train.py 
--train_data ./public/annotations/train.json 
--val_data ./public/annotations/val.json 
--image_dir ./public/train/images 
--val_image_dir ./public/val/images 
--checkpoint_dir ./models/

python predict.py 
--image_dir /path/to/images 
--output predictions.json

The prediction JSON contract must remain:
[
{
"image_id": "img_xxx.jpg",
"boxes": [
{
"class": "person",
"confidence": 0.91,
"bbox": [xmin, ymin, xmax, ymax]
}
]
}
]
Every image must appear exactly once. Empty detections must use "boxes": [].

Goal:
Refactor the model into a stronger but still custom detector that can potentially reach around 0.68–0.70 validation mAP@0.5.

Main requested experiment:
Create a new model variant using a custom FPN detector.

Architecture proposal:

1. Backbone:

   * Use ResNet18 or ResNet34 classification backbone.
   * Use ImageNet classification weights only if --pretrained_backbone is provided.
   * Do not use any pretrained detection model.

2. Feature maps:

   * Extract C3, C4, C5 from the backbone.
   * Build a custom FPN:

     * lateral 1x1 convs
     * top-down upsampling
     * feature addition
     * 3x3 smoothing convs
   * Output P3, P4, P5 for detection.
   * Optionally add P2 if it is simple and helps small objects like chair, but avoid making the architecture too large.

3. Detection heads:

   * Keep custom detection heads.
   * Prefer small shared heads with Conv + GroupNorm + ReLU.
   * Output:

     * objectness logits
     * class logits
     * box regression offsets
   * Keep anchor format compatible with the generated feature maps.

4. Anchors:

   * Do not blindly change anchors.
   * First compute anchor coverage statistics per class and per object size.
   * If chair coverage is poor, add small anchors or adjust sizes.
   * If coverage is already good, keep anchors stable.

5. Loss:

   * Add focal objectness loss for the new experiment.
   * Use gamma=2.0 and alpha=0.25 as a starting point.
   * Keep SmoothL1 or consider GIoU/DIoU only if implemented cleanly from scratch.
   * Add optional class-balanced classification loss using inverse sqrt class frequency or similar.
   * Make loss options configurable by CLI flags.

6. Training:

   * This FPN experiment should train from scratch.

   * Do not resume the old checkpoint if architecture changes.

   * Recommended first experiment:
     python train.py 
     --train_data ./public/annotations/train.json 
     --val_data ./public/annotations/val.json 
     --image_dir ./public/train/images 
     --val_image_dir ./public/val/images 
     --checkpoint_dir ./models_fpn/ 
     --epochs 40 
     --batch_size 8 
     --lr 3e-4 
     --amp 
     --pretrained_backbone 
     --threshold_sweep 
     --class_threshold_sweep 
     --model_variant fpn_resnet18 
     --focal_objectness

   * If memory allows, also test image_size 512:
     python train.py 
     --train_data ./public/annotations/train.json 
     --val_data ./public/annotations/val.json 
     --image_dir ./public/train/images 
     --val_image_dir ./public/val/images 
     --checkpoint_dir ./models_fpn_512/ 
     --epochs 40 
     --batch_size 4 
     --lr 2e-4 
     --amp 
     --pretrained_backbone 
     --threshold_sweep 
     --class_threshold_sweep 
     --model_variant fpn_resnet18 
     --image_size 512 
     --focal_objectness

7. Augmentation:

   * Keep safe augmentations:

     * horizontal flip
     * brightness/contrast/saturation jitter
     * mild random scale/resize if bbox handling is correct
   * Do not add random crop unless bbox clipping/removal is thoroughly tested.
   * Do not add augmentation that can corrupt bounding boxes.

8. Inference:

   * Keep class-wise NMS.
   * Keep threshold_sweep and class_threshold_sweep.
   * Save best thresholds to models/thresholds.json inside the selected checkpoint directory.
   * predict.py must load the correct checkpoint and threshold file.
   * Original-pixel bbox output must be preserved.

9. Diagnostics:
   Add scripts or logs to report:

   * mAP@0.5
   * precision
   * recall
   * per-class AP
   * number of predictions per class
   * chair AP
   * false-positive-heavy classes
   * best threshold configuration

10. Validation:
    After implementation, run:
    python -m py_compile train.py predict.py models/detector.py utils/*.py

Then run unit tests:
python test_dataset.py
python test_box_ops.py
python test_nms.py
python test_anchors.py
python test_detector.py
python test_losses.py

Then train a short smoke test:
python train.py 
--train_data ./public/annotations/train.json 
--val_data ./public/annotations/val.json 
--image_dir ./public/train/images 
--val_image_dir ./public/val/images 
--checkpoint_dir ./models_smoke/ 
--epochs 1 
--batch_size 2 
--model_variant fpn_resnet18

Please output:

1. What files you changed.
2. Exact architecture changes.
3. Whether old checkpoints remain compatible.
4. Whether this experiment needs training from scratch.
5. Exact training command.
6. Exact prediction command.
7. Expected risks.
8. How to fall back to the old 0.642 baseline.
