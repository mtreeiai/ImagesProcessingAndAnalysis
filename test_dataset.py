from torch.utils.data import DataLoader
from utils.dataset import DetectionDataset, detection_collate_fn

train_dataset = DetectionDataset(
    annotation_path="./public/annotations/train.json",
    image_dir="./public/train/images",
    image_size=416,
    train=True,
)

print("Number of train images:", len(train_dataset))
print("Classes:", train_dataset.classes)

image, target = train_dataset[0]

print("Image shape:", image.shape)
print("Image id:", target["image_id"])
print("Boxes shape:", target["boxes"].shape)
print("Labels shape:", target["labels"].shape)
print("Original size:", target["orig_size"])
print("Resized size:", target["resized_size"])
print("Boxes:", target["boxes"])
print("Labels:", target["labels"])

loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=detection_collate_fn,
)

images, targets = next(iter(loader))

print("Batch images:", images.shape)
print("Batch targets:", len(targets))
for i, t in enumerate(targets):
    print(i, t["image_id"], t["boxes"].shape, t["labels"].shape)