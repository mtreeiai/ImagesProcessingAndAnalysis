import torch

from models.detector import build_model
from utils.losses import build_loss


device = "cuda" if torch.cuda.is_available() else "cpu"

model = build_model(
    num_classes=5,
    image_size=416,
    pretrained_backbone=False,
).to(device)

criterion = build_loss(num_classes=5).to(device)

model.train()

images = torch.randn(2, 3, 416, 416).to(device)

targets = [
    {
        "boxes": torch.tensor(
            [
                [50, 60, 180, 220],
                [250, 250, 380, 390],
            ],
            dtype=torch.float32,
        ),
        "labels": torch.tensor([0, 2], dtype=torch.long),
        "image_id": "fake_1.jpg",
        "orig_size": torch.tensor([416, 416]),
        "resized_size": torch.tensor([416, 416]),
    },
    {
        # ảnh không có object
        "boxes": torch.zeros((0, 4), dtype=torch.float32),
        "labels": torch.zeros((0,), dtype=torch.long),
        "image_id": "fake_2.jpg",
        "orig_size": torch.tensor([416, 416]),
        "resized_size": torch.tensor([416, 416]),
    },
]

outputs = model(images)
loss, loss_dict = criterion(outputs, targets)

print("Loss:", loss.item())
for k, v in loss_dict.items():
    print(k, v.item())

loss.backward()
print("Backward passed.")