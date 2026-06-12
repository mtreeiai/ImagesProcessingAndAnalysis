import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import Dataset


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


class DetectionDataset(Dataset):
    """
    Dataset cho bài object detection.

    Annotation format:
    {
        "classes": ["person", "car", "dog", "cat", "chair"],
        "images": [
            {
                "id": "xxx.jpg",
                "file_name": "train/images/xxx.jpg",
                "width": 500,
                "height": 375
            }
        ],
        "annotations": [
            {
                "image_id": "xxx.jpg",
                "class": "person",
                "bbox": [xmin, ymin, xmax, ymax]
            }
        ]
    }

    Output:
        image: Tensor [3, H, W]
        target: dict
            boxes: Tensor [N, 4], resized bbox
            labels: Tensor [N]
            image_id: str
            orig_size: Tensor [2] = [orig_h, orig_w]
            resized_size: Tensor [2] = [H, W]
    """

    def __init__(
        self,
        annotation_path: str,
        image_dir: str,
        image_size: int | Tuple[int, int] = 416,
        train: bool = True,
        hflip_prob: float = 0.5,
        color_jitter: bool = True,
        grayscale_prob: float = 0.0,
        blur_prob: float = 0.0,
        sharpness_prob: float = 0.0,
        normalize: bool = True,
    ):
        super().__init__()

        self.annotation_path = Path(annotation_path)
        self.image_dir = Path(image_dir)
        self.train = train
        self.hflip_prob = hflip_prob if train else 0.0
        self.color_jitter = color_jitter and train
        self.grayscale_prob = grayscale_prob if train else 0.0
        self.blur_prob = blur_prob if train else 0.0
        self.sharpness_prob = sharpness_prob if train else 0.0
        self.normalize = normalize

        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)  # (H, W)
        else:
            self.image_size = image_size

        with open(self.annotation_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.classes: List[str] = data["classes"]
        self.class_to_idx: Dict[str, int] = {name: idx for idx, name in enumerate(self.classes)}
        self.idx_to_class: Dict[int, str] = {idx: name for name, idx in self.class_to_idx.items()}

        self.images: List[dict] = data["images"]

        # Gom annotation theo image_id vì mỗi ảnh có thể có nhiều object
        self.anns_by_image: Dict[str, List[dict]] = {img["id"]: [] for img in self.images}
        for ann in data["annotations"]:
            image_id = ann["image_id"]
            if image_id in self.anns_by_image:
                self.anns_by_image[image_id].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image_info = self.images[index]

        image_id = image_info["id"]

        # annotation có file_name kiểu train/images/xxx.jpg,
        # nhưng image_dir truyền vào đã là ./public/train/images
        image_name = Path(image_info["file_name"]).name
        image_path = self.image_dir / image_name

        if not image_path.exists():
            # fallback nếu file_name trong json đã là path đúng
            alt_path = self.annotation_path.parent.parent / image_info["file_name"]
            if alt_path.exists():
                image_path = alt_path
            else:
                raise FileNotFoundError(f"Cannot find image: {image_path}")

        image = Image.open(image_path).convert("RGB")
        orig_w, orig_h = image.size

        anns = self.anns_by_image.get(image_id, [])

        boxes = []
        labels = []

        for ann in anns:
            bbox = ann["bbox"]
            cls_name = ann["class"]

            xmin, ymin, xmax, ymax = map(float, bbox)

            # Bỏ bbox lỗi nếu có
            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.class_to_idx[cls_name])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.long)

        # Resize ảnh và bbox
        image, boxes = self._resize(image, boxes)

        # Augmentation: horizontal flip
        if self.train and random.random() < self.hflip_prob:
            image, boxes = self._horizontal_flip(image, boxes)

        # Augmentation nhẹ: thay đổi màu/sáng/contrast
        if self.color_jitter:
            image = self._color_jitter(image)

        # Convert PIL image -> torch tensor
        image = self._to_tensor(image)

        if self.normalize:
            image = (image - IMAGENET_MEAN) / IMAGENET_STD

        resized_h, resized_w = self.image_size

        target = {
            "boxes": boxes,  # [N, 4], theo ảnh đã resize
            "labels": labels,  # [N]
            "image_id": image_id,
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.long),
            "resized_size": torch.tensor([resized_h, resized_w], dtype=torch.long),
        }

        return image, target

    def _resize(self, image: Image.Image, boxes: torch.Tensor):
        new_h, new_w = self.image_size
        orig_w, orig_h = image.size

        scale_x = new_w / orig_w
        scale_y = new_h / orig_h

        image = image.resize((new_w, new_h), resample=Image.BILINEAR)

        if boxes.numel() > 0:
            boxes = boxes.clone()
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
            boxes = self._clip_boxes(boxes, new_w, new_h)

        return image, boxes

    def _horizontal_flip(self, image: Image.Image, boxes: torch.Tensor):
        w, h = image.size
        image = image.transpose(Image.FLIP_LEFT_RIGHT)

        if boxes.numel() > 0:
            boxes = boxes.clone()
            old_xmin = boxes[:, 0].clone()
            old_xmax = boxes[:, 2].clone()

            boxes[:, 0] = w - old_xmax
            boxes[:, 2] = w - old_xmin
            boxes = self._clip_boxes(boxes, w, h)

        return image, boxes

    def _color_jitter(self, image: Image.Image):
        # Jitter nhẹ, tránh làm ảnh thay đổi quá mạnh
        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Brightness(image).enhance(factor)

        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Contrast(image).enhance(factor)

        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Color(image).enhance(factor)

        if self.grayscale_prob > 0 and random.random() < self.grayscale_prob:
            image = ImageOps.grayscale(image).convert("RGB")

        if self.blur_prob > 0 and random.random() < self.blur_prob:
            blur_radius = random.uniform(0.2, 1.2)
            image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        if self.sharpness_prob > 0 and random.random() < self.sharpness_prob:
            sharpness = random.uniform(0.5, 1.6)
            image = ImageEnhance.Sharpness(image).enhance(sharpness)

        return image

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        arr = np.array(image, dtype=np.float32) / 255.0  # [H, W, 3]
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]
        return tensor

    def _clip_boxes(self, boxes: torch.Tensor, width: int, height: int):
        boxes[:, 0].clamp_(min=0, max=width)
        boxes[:, 2].clamp_(min=0, max=width)
        boxes[:, 1].clamp_(min=0, max=height)
        boxes[:, 3].clamp_(min=0, max=height)

        # Giữ lại box hợp lệ sau resize/flip
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[keep]

        return boxes


def detection_collate_fn(batch):
    """
    Collate function cho object detection.

    Lý do cần custom:
    Mỗi ảnh có số object khác nhau, nên không thể stack target như classification.
    """
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)
    targets = list(targets)
    return images, targets


class InferenceImageDataset(Dataset):
    """
    Dataset dùng cho predict.py khi chỉ có folder ảnh, không có annotation.

    Output:
        image: Tensor [3, H, W]
        info: dict
            image_id
            orig_size
            resized_size
    """

    def __init__(
        self,
        image_dir: str,
        image_size: int | Tuple[int, int] = 416,
        normalize: bool = True,
    ):
        super().__init__()

        self.image_dir = Path(image_dir)
        self.normalize = normalize

        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = image_size

        exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
        self.image_paths = []
        for ext in exts:
            self.image_paths.extend(list(self.image_dir.glob(ext)))

        self.image_paths = sorted(self.image_paths)

        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        image_id = image_path.name

        image = Image.open(image_path).convert("RGB")
        orig_w, orig_h = image.size

        new_h, new_w = self.image_size
        image = image.resize((new_w, new_h), resample=Image.BILINEAR)

        arr = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        if self.normalize:
            image = (image - IMAGENET_MEAN) / IMAGENET_STD

        info = {
            "image_id": image_id,
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.long),
            "resized_size": torch.tensor([new_h, new_w], dtype=torch.long),
        }

        return image, info