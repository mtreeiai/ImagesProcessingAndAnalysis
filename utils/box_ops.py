import torch


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """
    Tính diện tích bbox.

    Args:
        boxes: Tensor [N, 4] format [xmin, ymin, xmax, ymax]

    Returns:
        areas: Tensor [N]
    """
    if boxes.numel() == 0:
        return torch.zeros((boxes.shape[0],), device=boxes.device, dtype=boxes.dtype)

    widths = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
    heights = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    return widths * heights


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Tính IoU giữa 2 tập bbox.

    Args:
        boxes1: Tensor [N, 4]
        boxes2: Tensor [M, 4]

    Returns:
        iou: Tensor [N, M]
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros(
            (boxes1.shape[0], boxes2.shape[0]),
            device=boxes1.device,
            dtype=boxes1.dtype,
        )

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    left_top = torch.max(boxes1[:, None, :2], boxes2[:, :2])       # [N, M, 2]
    right_bottom = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])   # [N, M, 2]

    wh = (right_bottom - left_top).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]            # [N, M]

    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-6)

    return iou


def clip_boxes_to_image(
    boxes: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """
    Cắt bbox để không vượt khỏi biên ảnh.

    Args:
        boxes: Tensor [N, 4]
        height: chiều cao ảnh
        width: chiều rộng ảnh

    Returns:
        clipped boxes: Tensor [N, 4]
    """
    if boxes.numel() == 0:
        return boxes

    boxes = boxes.clone()
    boxes[:, 0].clamp_(min=0, max=width)
    boxes[:, 2].clamp_(min=0, max=width)
    boxes[:, 1].clamp_(min=0, max=height)
    boxes[:, 3].clamp_(min=0, max=height)
    return boxes


def remove_small_boxes(
    boxes: torch.Tensor,
    min_size: float = 1.0,
) -> torch.Tensor:
    """
    Loại bbox quá nhỏ hoặc không hợp lệ.

    Args:
        boxes: Tensor [N, 4]
        min_size: kích thước nhỏ nhất của width/height

    Returns:
        keep: Tensor index các box hợp lệ
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]

    keep = (widths >= min_size) & (heights >= min_size)
    return torch.where(keep)[0]


def boxes_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """
    Chuyển [xmin, ymin, xmax, ymax] -> [cx, cy, w, h].
    """
    if boxes.numel() == 0:
        return boxes

    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    return torch.stack([cx, cy, w, h], dim=1)


def cxcywh_to_boxes(boxes: torch.Tensor) -> torch.Tensor:
    """
    Chuyển [cx, cy, w, h] -> [xmin, ymin, xmax, ymax].
    """
    if boxes.numel() == 0:
        return boxes

    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]

    xmin = cx - 0.5 * w
    ymin = cy - 0.5 * h
    xmax = cx + 0.5 * w
    ymax = cy + 0.5 * h

    return torch.stack([xmin, ymin, xmax, ymax], dim=1)


def encode_boxes(
    gt_boxes: torch.Tensor,
    anchors: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Encode ground-truth boxes thành offsets so với anchors.

    Args:
        gt_boxes: Tensor [N, 4], format [xmin, ymin, xmax, ymax]
        anchors: Tensor [N, 4], format [xmin, ymin, xmax, ymax]

    Returns:
        offsets: Tensor [N, 4], format [tx, ty, tw, th]

    Công thức:
        tx = (gt_cx - anchor_cx) / anchor_w
        ty = (gt_cy - anchor_cy) / anchor_h
        tw = log(gt_w / anchor_w)
        th = log(gt_h / anchor_h)
    """
    if gt_boxes.numel() == 0:
        return torch.zeros_like(gt_boxes)

    gt = boxes_to_cxcywh(gt_boxes)
    anc = boxes_to_cxcywh(anchors)

    gt_cx, gt_cy, gt_w, gt_h = gt[:, 0], gt[:, 1], gt[:, 2], gt[:, 3]
    anc_cx, anc_cy, anc_w, anc_h = anc[:, 0], anc[:, 1], anc[:, 2], anc[:, 3]

    anc_w = anc_w.clamp(min=eps)
    anc_h = anc_h.clamp(min=eps)
    gt_w = gt_w.clamp(min=eps)
    gt_h = gt_h.clamp(min=eps)

    tx = (gt_cx - anc_cx) / anc_w
    ty = (gt_cy - anc_cy) / anc_h
    tw = torch.log(gt_w / anc_w)
    th = torch.log(gt_h / anc_h)

    return torch.stack([tx, ty, tw, th], dim=1)


def decode_boxes(
    offsets: torch.Tensor,
    anchors: torch.Tensor,
) -> torch.Tensor:
    """
    Decode offsets model dự đoán về bbox thật.

    Args:
        offsets: Tensor [N, 4], format [tx, ty, tw, th]
        anchors: Tensor [N, 4], format [xmin, ymin, xmax, ymax]

    Returns:
        boxes: Tensor [N, 4], format [xmin, ymin, xmax, ymax]
    """
    if offsets.numel() == 0:
        return torch.zeros_like(offsets)

    anc = boxes_to_cxcywh(anchors)

    anc_cx, anc_cy, anc_w, anc_h = anc[:, 0], anc[:, 1], anc[:, 2], anc[:, 3]

    tx, ty, tw, th = offsets[:, 0], offsets[:, 1], offsets[:, 2], offsets[:, 3]

    # Clamp để tránh exp quá lớn khi model mới train
    tw = tw.clamp(min=-10, max=10)
    th = th.clamp(min=-10, max=10)

    pred_cx = tx * anc_w + anc_cx
    pred_cy = ty * anc_h + anc_cy
    pred_w = torch.exp(tw) * anc_w
    pred_h = torch.exp(th) * anc_h

    pred_cxcywh = torch.stack([pred_cx, pred_cy, pred_w, pred_h], dim=1)
    pred_boxes = cxcywh_to_boxes(pred_cxcywh)

    return pred_boxes


def scale_boxes(
    boxes: torch.Tensor,
    from_size: tuple[int, int],
    to_size: tuple[int, int],
) -> torch.Tensor:
    """
    Scale bbox từ kích thước ảnh này sang kích thước ảnh khác.

    Args:
        boxes: Tensor [N, 4]
        from_size: (height, width), ví dụ (416, 416)
        to_size: (height, width), ví dụ ảnh gốc (375, 500)

    Returns:
        scaled boxes: Tensor [N, 4]
    """
    if boxes.numel() == 0:
        return boxes

    from_h, from_w = from_size
    to_h, to_w = to_size

    scale_x = to_w / from_w
    scale_y = to_h / from_h

    boxes = boxes.clone()
    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    boxes = clip_boxes_to_image(boxes, height=to_h, width=to_w)

    return boxes