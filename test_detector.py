import torch
from models.detector import build_model

device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_model(
    num_classes=5,
    image_size=416,
    pretrained_backbone=False,
).to(device)

model.eval()

images = torch.randn(2, 3, 416, 416).to(device)

with torch.no_grad():
    outputs = model(images)

print("obj_logits:", outputs["obj_logits"].shape)
print("cls_logits:", outputs["cls_logits"].shape)
print("box_reg:", outputs["box_reg"].shape)
print("anchors:", outputs["anchors"].shape)

assert outputs["obj_logits"].shape == (2, 31941, 1)
assert outputs["cls_logits"].shape == (2, 31941, 5)
assert outputs["box_reg"].shape == (2, 31941, 4)
assert outputs["anchors"].shape == (31941, 4)

print("Detector forward test passed.")