# -*- coding: utf-8 -*-
"""
B线 任务2：ROI 处理 + 质检。

流程：
  1) 从图片按「框」裁出 ROI 小图 —— 复用 crop_utils.crop_by_box（与任务1同一函数）
  2) 脚本质检：尺寸一致性、空白/纯色检测、越界、重复图、来源核对
  3) 人工质检：生成 contact sheet 拼图（缺陷块 + 背景块），人眼核对裁剪对不对

两种框来源（--source）：
  gt        : 用数据集 GT 框（默认，数据准备阶段）
  detect    : 用边端检测输出的 YOLO txt 框（等邓骋军重跑推理后，传 --det-dir）
              —— 裁剪函数完全相同，只换框的来源，接口即插即用。

运行：
  .conda_env/python.exe roi_qc.py                          # GT框，全量
  .conda_env/python.exe roi_qc.py --source detect --det-dir <检测txt目录>
  .conda_env/python.exe roi_qc.py --limit 30                # 试跑
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from crop_utils import (
    CLASSES, CLASS_CN, crop_by_box,
    sample_background_boxes, read_yolo_labels,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT
OUT = Path(__file__).resolve().parent / "roi_qc_v2"   # 不覆盖已交付的 roi_qc/（保留原始质检证据）
OUT_SIZE = 224
BG_PER_IMAGE = 3
EXPAND = 1.15           # 与 build_dataset.py 保持一致
SEED = 0


def is_blank(img, std_thresh=0.6, mean_lo=4.0, mean_hi=253.0,
             pad=114, pad_tol=2):
    """
    判断是否为真正的无效块（纯黑/纯白/近乎单一颜色）。

    注意 1：NEU-DET 钢材表面本身纹理均匀，std 常在 1~3 之间，是**正常背景**，
    不能一刀切判为空白。这里只抓两种情况：
      1) std < 0.6 —— 几乎无灰度变化（纯色块）
      2) 均值贴近 0 或 255 —— 全黑/全白

    注意 2：crop_by_box 现在用 letterbox 补边（默认灰 114）。
    计算时必须**剔除补边像素**，否则纯白块被灰边一包，std 变大，检测会失效。
    """
    a = np.asarray(img.convert("L"), dtype=np.float32)
    mask = np.abs(a - pad) > pad_tol        # True = 真实内容像素
    if mask.sum() < 200:                    # 内容区几乎全是补边，直接判无效
        return True, 0.0
    v = a[mask]
    std, mean = float(v.std()), float(v.mean())
    blank = (std < std_thresh) or (mean < mean_lo) or (mean > mean_hi)
    return blank, round(std, 2)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def process(split, source, det_dir, limit=None):
    img_dir = DATA / "images" / split
    lab_dir = DATA / "labels" / split
    det_path = Path(det_dir) if det_dir else None
    out_split = OUT / source / split
    roi_dir = out_split / "roi"
    roi_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(img_dir.glob("*.jpg"))
    if limit:
        imgs = imgs[:limit]

    records = []
    for idx, img_path in enumerate(imgs):
        name = img_path.stem
        with Image.open(img_path) as im:
            W, H = im.size
            if source == "gt":
                labels, boxes = read_yolo_labels(lab_dir / (name + ".txt"))
                confs = [None] * len(labels)
            else:
                labels, boxes, confs = read_yolo_labels(det_path / (name + ".txt"), with_conf=True)

            # 缺陷 ROI（用统一函数）
            for k, (cls_id, box) in enumerate(zip(labels, boxes)):
                crop = crop_by_box(im, box, out_size=OUT_SIZE, expand=EXPAND)
                fn = f"{name}_d{k}_{CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else cls_id}.jpg"
                p = roi_dir / fn
                crop.save(p, quality=92)
                blank, std = is_blank(crop)
                records.append(dict(split=split, source=source, image=name, kind="defect",
                                    cls=CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else str(cls_id),
                                    file=str(p.relative_to(OUT)), size=crop.size,
                                    blank=blank, std=std, box=box, conf=confs[k]))

            # 背景 ROI（同样用统一函数）—— gt 模式下用 GT 框采样；detect 模式跳过
            if source == "gt":
                bg = sample_background_boxes(boxes, n=BG_PER_IMAGE, seed=SEED + idx)
                for k, box in enumerate(bg):
                    crop = crop_by_box(im, box, out_size=OUT_SIZE, expand=EXPAND)
                    fn = f"{name}_bg{k}_background.jpg"
                    p = roi_dir / fn
                    crop.save(p, quality=92)
                    blank, std = is_blank(crop)
                    records.append(dict(split=split, source=source, image=name, kind="background",
                                        cls="background", file=str(p.relative_to(OUT)), size=crop.size,
                                        blank=blank, std=std, box=box, conf=None))
        if (idx + 1) % 200 == 0:
            print(f"  [{source}/{split}] {idx+1}/{len(imgs)} ...")
    return records, imgs


def make_contact_sheet(records, out_path, per_cls=6, thumb=112, cols=8):
    """人工质检拼图：每类抽样若干，拼成大图，标题标类别。"""
    by_cls = defaultdict(list)
    for r in records:
        by_cls[r["cls"]].append(r)
    cells = []
    for cls in CLASSES + ["background"]:
        for r in by_cls.get(cls, [])[:per_cls]:
            cells.append((cls, r))
    if not cells:
        return
    rows = (len(cells) + cols - 1) // cols
    title_h = 24
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + title_h)), "white")
    draw = ImageDraw.Draw(canvas)
    # 加载中文字体（Windows 自带），避免标题乱码
    font = None
    for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
               r"C:\Windows\Fonts\simsun.ttc"):
        if os.path.exists(fp):
            try:
                font = ImageFont.truetype(fp, 14)
                break
            except Exception:
                pass
    for i, (cls, r) in enumerate(cells):
        x, y = (i % cols) * thumb, (i // cols) * (thumb + title_h)
        p = OUT / r["file"]
        with Image.open(p) as im:
            im = im.convert("RGB").resize((thumb - 4, thumb - 4))
            canvas.paste(im, (x + 2, y + title_h))
        label = f"{CLASS_CN.get(cls, cls)}"
        draw.text((x + 4, y + 4), label, fill="black", font=font)
        if r["blank"]:
            draw.rectangle([x + 2, y + title_h, x + thumb - 3, y + thumb + title_h - 3],
                           outline="red", width=3)
    canvas.save(out_path, quality=90)


def qc_report(records):
    total = len(records)
    bad_size = [r for r in records if r["size"] != (OUT_SIZE, OUT_SIZE)]
    blank = [r for r in records if r["blank"]]
    # 重复图（内容哈希）
    hashes = defaultdict(list)
    for r in records:
        hashes[md5(OUT / r["file"])].append(r["file"])
    dups = {h: fs for h, fs in hashes.items() if len(fs) > 1}
    cls_cnt = Counter(r["cls"] for r in records)
    return {
        "total": total,
        "out_size": [OUT_SIZE, OUT_SIZE],
        "wrong_size": len(bad_size),
        "blank_or_flat": len(blank),
        "blank_files": [r["file"] for r in blank][:50],
        "duplicate_groups": len(dups),
        "duplicate_examples": list(dups.values())[:5],
        "class_distribution": dict(cls_cnt),
        "status": "PASS" if not bad_size and not blank and not dups else "CHECK",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["gt", "detect"], default="gt")
    ap.add_argument("--det-dir", default=None, help="detect模式：边端检测txt目录")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # detect 模式必须给 --det-dir，否则会静默跑出 0 个样本
    if args.source == "detect":
        if not args.det_dir:
            ap.error("--source detect 必须同时指定 --det-dir（边端检测 txt 目录）")
        if not Path(args.det_dir).is_dir():
            ap.error(f"--det-dir 不存在或不是目录: {args.det_dir}")

    all_rec = []
    for split in ("train", "val"):
        print(f"\n=== ROI处理 [{args.source}/{split}] ===")
        rec, _ = process(split, args.source, args.det_dir, args.limit)
        all_rec += rec
        print(f"  生成 {len(rec)} 个 ROI")

    # manifest
    with open(OUT / args.source / "roi_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "source", "image", "kind", "cls", "file",
                    "w", "h", "blank", "std", "cx", "cy", "bw", "bh", "conf"])
        for r in all_rec:
            w.writerow([r["split"], r["source"], r["image"], r["kind"], r["cls"], r["file"],
                        r["size"][0], r["size"][1], r["blank"], r["std"],
                        *[f"{v:.6f}" for v in r["box"]], r["conf"] or ""])

    # 脚本质检
    report = qc_report(all_rec)
    with open(OUT / args.source / "qc_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 人工质检拼图（train/val 各一张）
    for split in ("train", "val"):
        rec = [r for r in all_rec if r["split"] == split]
        make_contact_sheet(rec, OUT / args.source / f"qc_sheet_{split}.jpg")

    print("\n=== 脚本质检 ===")
    print(json.dumps(report, ensure_ascii=False, indent=2)[:2000])
    print(f"\n输出目录: {OUT / args.source}")


if __name__ == "__main__":
    main()
