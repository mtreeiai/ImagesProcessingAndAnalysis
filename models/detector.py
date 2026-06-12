from typing import Dict, List

import torch
import torch.nn as nn
import torchvision.models as tv_models

from utils.anchors import generate_anchors


class ResNet18Backbone(nn.Module):
    """
    ResNet18 backbone dùng để trích xuất feature maps ở 3 scale:

        C3: stride 8
        C4: stride 16
        C5: stride 32

    Không dùng detector có sẵn, chỉ dùng ResNet làm feature extractor.
    """

    def __init__(self, pretrained: bool = False, backbone_name: str = "resnet18"):
        super().__init__()

        if backbone_name == "resnet18":
            weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = tv_models.resnet18(weights=weights)
        elif backbone_name == "resnet34":
            weights = tv_models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = tv_models.resnet34(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )

        self.layer1 = resnet.layer1  # stride 4
        self.layer2 = resnet.layer2  # stride 8,  channels 128
        self.layer3 = resnet.layer3  # stride 16, channels 256
        self.layer4 = resnet.layer4  # stride 32, channels 512

        self.out_channels = [128, 256, 512]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)

        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        return [c3, c4, c5]


class ConvGNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        groups = 32 if out_channels % 32 == 0 else 16
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeaturePyramid(nn.Module):
    """
    Custom FPN over C3/C4/C5.

    Produces P3/P4/P5 with the same spatial strides as the original detector
    heads, so anchor count and anchor order remain compatible with P3/P4/P5.
    """

    def __init__(self, in_channels: List[int], out_channels: int = 256):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(channels, out_channels, kernel_size=1) for channels in in_channels]
        )
        self.smooth_convs = nn.ModuleList(
            [ConvGNReLU(out_channels, out_channels, kernel_size=3) for _ in in_channels]
        )

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        c3, c4, c5 = features
        p5 = self.lateral_convs[2](c5)
        p4 = self.lateral_convs[1](c4) + torch.nn.functional.interpolate(
            p5,
            size=c4.shape[-2:],
            mode="nearest",
        )
        p3 = self.lateral_convs[0](c3) + torch.nn.functional.interpolate(
            p4,
            size=c3.shape[-2:],
            mode="nearest",
        )

        return [
            self.smooth_convs[0](p3),
            self.smooth_convs[1](p4),
            self.smooth_convs[2](p5),
        ]


class DetectionHead(nn.Module):
    """
    Detection head cho một feature map.

    Mỗi cell dự đoán:
        num_anchors_per_cell anchors

    Mỗi anchor có:
        objectness: 1 logit
        class logits: num_classes
        bbox regression: 4 offsets
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 5,
        num_anchors_per_cell: int = 9,
        hidden_channels: int = 256,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_anchors_per_cell = num_anchors_per_cell

        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.obj_head = nn.Conv2d(
            hidden_channels,
            num_anchors_per_cell,
            kernel_size=1,
        )

        self.cls_head = nn.Conv2d(
            hidden_channels,
            num_anchors_per_cell * num_classes,
            kernel_size=1,
        )

        self.box_head = nn.Conv2d(
            hidden_channels,
            num_anchors_per_cell * 4,
            kernel_size=1,
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        # Bias âm để ban đầu model không dự đoán quá nhiều object
        nn.init.constant_(self.obj_head.bias, -4.0)

    def forward(self, feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            feature: Tensor [B, C, H, W]

        Returns:
            obj_logits: Tensor [B, H*W*A, 1]
            cls_logits: Tensor [B, H*W*A, num_classes]
            box_reg: Tensor [B, H*W*A, 4]
        """
        x = self.shared(feature)

        obj_logits = self.obj_head(x)
        cls_logits = self.cls_head(x)
        box_reg = self.box_head(x)

        b, _, h, w = obj_logits.shape
        a = self.num_anchors_per_cell

        # [B, A, H, W] -> [B, H, W, A, 1] -> [B, H*W*A, 1]
        obj_logits = obj_logits.permute(0, 2, 3, 1).contiguous()
        obj_logits = obj_logits.view(b, h * w * a, 1)

        # [B, A*C, H, W] -> [B, H, W, A, C] -> [B, H*W*A, C]
        cls_logits = cls_logits.view(b, a, self.num_classes, h, w)
        cls_logits = cls_logits.permute(0, 3, 4, 1, 2).contiguous()
        cls_logits = cls_logits.view(b, h * w * a, self.num_classes)

        # [B, A*4, H, W] -> [B, H, W, A, 4] -> [B, H*W*A, 4]
        box_reg = box_reg.view(b, a, 4, h, w)
        box_reg = box_reg.permute(0, 3, 4, 1, 2).contiguous()
        box_reg = box_reg.view(b, h * w * a, 4)

        return {
            "obj_logits": obj_logits,
            "cls_logits": cls_logits,
            "box_reg": box_reg,
        }


class FPNDetectionHead(nn.Module):
    """
    Small custom detection head for FPN features.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 5,
        num_anchors_per_cell: int = 9,
        hidden_channels: int = 256,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors_per_cell = num_anchors_per_cell

        self.shared = nn.Sequential(
            ConvGNReLU(in_channels, hidden_channels, kernel_size=3),
            ConvGNReLU(hidden_channels, hidden_channels, kernel_size=3),
        )
        self.obj_head = nn.Conv2d(hidden_channels, num_anchors_per_cell, kernel_size=1)
        self.cls_head = nn.Conv2d(
            hidden_channels,
            num_anchors_per_cell * num_classes,
            kernel_size=1,
        )
        self.box_head = nn.Conv2d(
            hidden_channels,
            num_anchors_per_cell * 4,
            kernel_size=1,
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        nn.init.constant_(self.obj_head.bias, -4.0)

    def forward(self, feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.shared(feature)
        obj_logits = self.obj_head(x)
        cls_logits = self.cls_head(x)
        box_reg = self.box_head(x)

        b, _, h, w = obj_logits.shape
        a = self.num_anchors_per_cell

        obj_logits = obj_logits.permute(0, 2, 3, 1).contiguous()
        obj_logits = obj_logits.view(b, h * w * a, 1)

        cls_logits = cls_logits.view(b, a, self.num_classes, h, w)
        cls_logits = cls_logits.permute(0, 3, 4, 1, 2).contiguous()
        cls_logits = cls_logits.view(b, h * w * a, self.num_classes)

        box_reg = box_reg.view(b, a, 4, h, w)
        box_reg = box_reg.permute(0, 3, 4, 1, 2).contiguous()
        box_reg = box_reg.view(b, h * w * a, 4)

        return {
            "obj_logits": obj_logits,
            "cls_logits": cls_logits,
            "box_reg": box_reg,
        }


class TinyAnchorDetector(nn.Module):
    """
    Custom single-stage anchor-based detector.

    Output:
        obj_logits: [B, A, 1]
        cls_logits: [B, A, 5]
        box_reg:    [B, A, 4]
        anchors:    [A, 4]
    """

    def __init__(
        self,
        num_classes: int = 5,
        image_size: int = 416,
        pretrained_backbone: bool = False,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.image_size = image_size

        self.backbone = ResNet18Backbone(pretrained=pretrained_backbone)

        self.heads = nn.ModuleList([
            DetectionHead(
                in_channels=128,
                num_classes=num_classes,
                num_anchors_per_cell=9,
            ),
            DetectionHead(
                in_channels=256,
                num_classes=num_classes,
                num_anchors_per_cell=9,
            ),
            DetectionHead(
                in_channels=512,
                num_classes=num_classes,
                num_anchors_per_cell=9,
            ),
        ])

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            images: Tensor [B, 3, 416, 416]

        Returns:
            dict with:
                obj_logits: [B, A, 1]
                cls_logits: [B, A, num_classes]
                box_reg: [B, A, 4]
                anchors: [A, 4]
        """
        features = self.backbone(images)

        obj_logits_all = []
        cls_logits_all = []
        box_reg_all = []

        for feature, head in zip(features, self.heads):
            out = head(feature)
            obj_logits_all.append(out["obj_logits"])
            cls_logits_all.append(out["cls_logits"])
            box_reg_all.append(out["box_reg"])

        obj_logits = torch.cat(obj_logits_all, dim=1)
        cls_logits = torch.cat(cls_logits_all, dim=1)
        box_reg = torch.cat(box_reg_all, dim=1)

        anchors = generate_anchors(
            image_size=(int(images.shape[-2]), int(images.shape[-1])),
            device=images.device,
        )

        return {
            "obj_logits": obj_logits,
            "cls_logits": cls_logits,
            "box_reg": box_reg,
            "anchors": anchors,
        }


class FPNAnchorDetector(nn.Module):
    """
    Custom FPN single-stage anchor detector.

    It keeps the same anchor generator and prediction tensor contract as the
    baseline detector, but replaces raw C3/C4/C5 features with P3/P4/P5.
    """

    def __init__(
        self,
        num_classes: int = 5,
        image_size: int = 416,
        pretrained_backbone: bool = False,
        backbone_name: str = "resnet18",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size
        self.backbone = ResNet18Backbone(
            pretrained=pretrained_backbone,
            backbone_name=backbone_name,
        )
        self.fpn = FeaturePyramid(self.backbone.out_channels, out_channels=256)
        self.heads = nn.ModuleList(
            [
                FPNDetectionHead(
                    in_channels=256,
                    num_classes=num_classes,
                    num_anchors_per_cell=9,
                )
                for _ in range(3)
            ]
        )

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.fpn(self.backbone(images))

        obj_logits_all = []
        cls_logits_all = []
        box_reg_all = []

        for feature, head in zip(features, self.heads):
            out = head(feature)
            obj_logits_all.append(out["obj_logits"])
            cls_logits_all.append(out["cls_logits"])
            box_reg_all.append(out["box_reg"])

        anchors = generate_anchors(
            image_size=(int(images.shape[-2]), int(images.shape[-1])),
            device=images.device,
        )

        return {
            "obj_logits": torch.cat(obj_logits_all, dim=1),
            "cls_logits": torch.cat(cls_logits_all, dim=1),
            "box_reg": torch.cat(box_reg_all, dim=1),
            "anchors": anchors,
        }


def build_model(
    num_classes: int = 5,
    image_size: int = 416,
    pretrained_backbone: bool = False,
    model_variant: str = "baseline",
) -> nn.Module:
    if model_variant in {"tiny", "tiny_resnet18", "baseline"}:
        return TinyAnchorDetector(
            num_classes=num_classes,
            image_size=image_size,
            pretrained_backbone=pretrained_backbone,
        )
    if model_variant == "fpn_resnet18":
        return FPNAnchorDetector(
            num_classes=num_classes,
            image_size=image_size,
            pretrained_backbone=pretrained_backbone,
            backbone_name="resnet18",
        )
    if model_variant == "fpn_resnet34":
        return FPNAnchorDetector(
            num_classes=num_classes,
            image_size=image_size,
            pretrained_backbone=pretrained_backbone,
            backbone_name="resnet34",
        )
    raise ValueError(f"Unknown model_variant: {model_variant}")
