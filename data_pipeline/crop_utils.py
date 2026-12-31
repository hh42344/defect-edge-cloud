# -*- coding: utf-8 -*-
"""
B线 统一裁剪工具 —— 任务1(背景块) 与 任务2(ROI) 共用的唯一裁剪函数。
分工要求：「1、2 都需要裁剪，函数必须相同」。本文件就是那个唯一来源。

坐标约定：YOLO 归一化 (cx, cy, w, h)，取值 0~1，中心点+宽高形式。
调用方式：
    from crop_utils import crop_by_box, box_iou, sample_background_boxes
"""
from PIL import Image
import random

CLASSES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]
CLASS_CN = {
    "crazing": "裂纹", "inclusion": "夹杂", "patches": "斑块",
    "pitted_surface": "麻点表面", "rolled-in_scale": "轧入氧化皮", "scratches": "划痕",
    "background": "背景(无缺陷)",
}


# ---------------------------------------------------------------------------
# 核心：唯一裁剪函数（任务1、任务2 都调它）
# ---------------------------------------------------------------------------
def crop_by_box(img, box, out_size=224, expand=1.15, resample=Image.LANCZOS,
                keep_aspect=True, pad_color=(114, 114, 114)):
    """
    按 YOLO 归一化框从图片裁出小图。

    参数:
        img       : PIL.Image（任意模式，内部统一转 RGB）
        box       : (cx, cy, w, h) 归一化坐标
        out_size  : 输出边长(正方形)，224=云端 ResNet 常用输入；None/0 表示不缩放
        expand    : 框的放大倍数(>1 多带上下文，1.0 严格贴框)
        resample  : resize 插值方式
    返回:
        PIL.Image(RGB)。越界部分自动 clip 到图像范围内。
    """
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    W, H = img.size
    cx, cy, w, h = box
    bw, bh = max(w * W * expand, 1.0), max(h * H * expand, 1.0)
    x1 = cx * W - bw / 2.0
    y1 = cy * H - bh / 2.0
    x2, y2 = x1 + bw, y1 + bh
    # clip 到图像边界
    x1c, y1c = max(0, int(round(x1))), max(0, int(round(y1)))
    x2c, y2c = min(W, int(round(x2))), min(H, int(round(y2)))
    if x2c <= x1c or y2c <= y1c:          # 极端框：退化成一个像素兜底
        x1c, y1c = max(0, min(x1c, W - 1)), max(0, min(y1c, H - 1))
        x2c, y2c = min(W, x1c + 1), min(H, y1c + 1)
    crop = img.crop((x1c, y1c, x2c, y2c))
    if out_size:
        n = int(out_size)
        if keep_aspect:
            # letterbox：按长边缩放，短边补边，不改变缺陷的形状比例
            cw, ch = crop.size
            s = n / float(max(cw, ch))
            nw, nh = max(1, int(round(cw * s))), max(1, int(round(ch * s)))
            crop = crop.resize((nw, nh), resample)
            canvas = Image.new("RGB", (n, n), pad_color)
            canvas.paste(crop, ((n - nw) // 2, (n - nh) // 2))
            crop = canvas
        else:
            # 旧行为：直接拉伸成正方形（会改变长宽比，仅为兼容保留）
            crop = crop.resize((n, n), resample)
    return crop


# ---------------------------------------------------------------------------
# IoU：判断背景块是否与缺陷框重叠
# ---------------------------------------------------------------------------
def box_iou(a, b):
    """两框 IoU，输入均为 (cx, cy, w, h) 归一化坐标。"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax1, ay1, ax2, ay2 = ax - aw/2, ay - ah/2, ax + aw/2, ay + ah/2
    bx1, by1, bx2, by2 = bx - bw/2, by - bh/2, bx + bw/2, by + bh/2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a, area_b = aw * ah, bw * bh
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def sample_background_boxes(gt_boxes, n=3, min_area=0.004, max_area=0.10,
                            iou_thresh=0.0, margin=0.005, seed=0, max_trial=400):
    """
    在一张图里采样 n 个「纯背景框」：与所有 GT 缺陷框 IoU 为 0，且留出 margin。

    尺寸从该图真实缺陷框里随机挑一个作为模板 —— 让背景块与缺陷块尺度分布一致，
    避免分类器靠"大小"走捷径。

    参数:
        gt_boxes   : 该图所有 GT 框 [(cx,cy,w,h), ...]
        n          : 最多采样多少个背景块
        min/max_area: 背景块面积占比范围(过滤过大/过小)
        iou_thresh : 与缺陷框允许的最大 IoU(默认 0=严格不重叠)
        margin     : 中心点额外避让距离(归一化)
    返回:
        list of (cx, cy, w, h)
    """
    if not gt_boxes:
        return []
    rng = random.Random(seed)
    candidates = [b for b in gt_boxes if min_area <= b[2]*b[3] <= max_area]
    if not candidates:
        candidates = sorted(gt_boxes, key=lambda b: b[2]*b[3])[:len(gt_boxes)]
    out = []
    for _ in range(max_trial):
        if len(out) >= n:
            break
        _, _, w, h = rng.choice(candidates)
        # 轻微扰动尺寸(0.8~1.2)，增加多样性
        w = min(w * rng.uniform(0.8, 1.2), 0.98)
        h = min(h * rng.uniform(0.8, 1.2), 0.98)
        cx = rng.uniform(w/2 + margin, 1 - w/2 - margin)
        cy = rng.uniform(h/2 + margin, 1 - h/2 - margin)
        cand = (cx, cy, w, h)
        # 与所有缺陷框、已选背景框都不能重叠
        if any(box_iou(cand, g) > iou_thresh for g in gt_boxes):
            continue
        if any(box_iou(cand, o) > 0.05 for o in out):
            continue
        out.append(cand)
    return out


def read_yolo_labels(txt_path, with_conf=False):
    """读 YOLO 标签 -> (labels, boxes[, confs])。
    labels 为类别 int 列表，boxes 为 (cx,cy,w,h)，confs 为第 6 列（无则 None）。
    with_conf=True 时返回三元组，供 roi_qc.py --source detect 记录置信度。"""
    labels, boxes, confs = [], [], []
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                p = line.split()
                if len(p) < 5:
                    continue
                labels.append(int(float(p[0])))
                boxes.append(tuple(float(x) for x in p[1:5]))
                confs.append(float(p[5]) if len(p) >= 6 else None)
    except FileNotFoundError:
        print(f"[警告] 标签文件不存在: {txt_path}")
    if with_conf:
        return labels, boxes, confs
    return labels, boxes
