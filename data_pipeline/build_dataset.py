# -*- coding: utf-8 -*-
"""
B线 任务1：处理数据集 —— 生成云端 ResNet 分类数据集。

思路：
  正样本 = 按 GT 缺陷框裁剪的 ROI（6 类）
  负样本 = 从同一张图「缺陷框以外」的区域裁剪的纯背景块（background 类）
           用途：让云端 ResNet 能识别边端误检（判断上报的 ROI 其实是背景）

关键点：缺陷块与背景块都用 crop_utils.crop_by_box 裁剪 —— 函数完全相同。

输出（分类数据集，torchvision ImageFolder 直接可读）：
  D:/Projects/cloud/b_line/dataset_cls/{train,val}/<类别>/*.jpg
  D:/Projects/cloud/b_line/dataset_cls/classes.txt
  D:/Projects/cloud/b_line/dataset_cls/manifest.csv   （每个样本来源、框、类别）
  D:/Projects/cloud/b_line/dataset_cls/stats.json

运行：
  .conda_env/python.exe build_dataset.py            # 全量
  .conda_env/python.exe build_dataset.py --limit 20 # 试跑前20张
"""
import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from crop_utils import (
    CLASSES, CLASS_CN, crop_by_box,
    sample_background_boxes, read_yolo_labels,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT
OUT = Path(__file__).resolve().parent / "dataset_cls_v2"   
# 输出位置由上一行 OUT 决定（脚本同级目录 dataset_cls_v2/，不覆盖已交付的 dataset_cls/）

# 每张图最多采几个背景块 —— 控制正负样本大致平衡（每图缺陷 1~3 个居多）
BG_PER_IMAGE = 3
OUT_SIZE = 224          # 云端 ResNet 输入边长
EXPAND = 1.15           # 外扩 15%，给纹理型缺陷一点上下文（与 roi_qc.py 保持一致）
SEED = 0


def build_split(split, limit=None):
    img_dir = DATA / "images" / split
    lab_dir = DATA / "labels" / split
    out_dir = OUT / split

    # 建目录
    for c in CLASSES + ["background"]:
        (out_dir / c).mkdir(parents=True, exist_ok=True)

    imgs = sorted([p for p in img_dir.glob("*.jpg")])
    if limit:
        imgs = imgs[:limit]

    manifest = []
    cls_count = Counter()
    bg_img_count = 0
    skipped_no_bg = 0

    for idx, img_path in enumerate(imgs):
        name = img_path.stem
        labels, boxes = read_yolo_labels(lab_dir / (name + ".txt"))
        with Image.open(img_path) as im:
            # --- 正样本：GT 缺陷框 -> 用统一函数裁 ROI ---
            for k, (cls_id, box) in enumerate(zip(labels, boxes)):
                if cls_id < 0 or cls_id >= len(CLASSES):
                    continue
                cls_name = CLASSES[cls_id]
                crop = crop_by_box(im, box, out_size=OUT_SIZE, expand=EXPAND)
                save_name = f"{name}_d{k}_{cls_name}.jpg"
                crop.save(out_dir / cls_name / save_name, quality=92)
                cls_count[cls_name] += 1
                manifest.append([split, name, "defect", cls_name, cls_id,
                                 *[f"{v:.6f}" for v in box], save_name])

            # --- 负样本：缺陷框以外 -> 用同一个函数裁背景块 ---
            bg_boxes = sample_background_boxes(boxes, n=BG_PER_IMAGE, seed=SEED + idx)
            if not bg_boxes and boxes:
                skipped_no_bg += 1
            for k, box in enumerate(bg_boxes):
                crop = crop_by_box(im, box, out_size=OUT_SIZE, expand=EXPAND)
                save_name = f"{name}_bg{k}_background.jpg"
                crop.save(out_dir / "background" / save_name, quality=92)
                cls_count["background"] += 1
                bg_img_count += 1
                manifest.append([split, name, "background", "background", -1,
                                 *[f"{v:.6f}" for v in box], save_name])

        if (idx + 1) % 200 == 0:
            print(f"  [{split}] {idx+1}/{len(imgs)} 张 ...")

    return manifest, cls_count, len(imgs), bg_img_count, skipped_no_bg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="每个split只处理前N张(试跑用)")
    args = ap.parse_args()

    random.seed(SEED)
    all_manifest, stats = [], {}

    for split in ("train", "val"):
        print(f"\n=== 处理 {split} ===")
        man, cnt, n_img, n_bg, n_skip = build_split(split, limit=args.limit)
        all_manifest += man
        stats[split] = {
            "images": n_img,
            "samples": dict(cnt),
            "total_samples": sum(cnt.values()),
            "background_blocks": n_bg,
            "images_no_background": n_skip,
        }
        print(f"  完成: {n_img}张图, {sum(cnt.values())}样本, 各类 {dict(cnt)}")

    # manifest.csv
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "source_image", "kind", "class", "class_id",
                    "cx", "cy", "w", "h", "saved_file"])
        w.writerows(all_manifest)

    with open(OUT / "classes.txt", "w", encoding="utf-8") as f:
        for c in CLASSES + ["background"]:
            f.write(c + "\n")

    stats["_config"] = {
        "out_size": OUT_SIZE, "expand": EXPAND,
        "bg_per_image": BG_PER_IMAGE, "seed": SEED,
        "crop_function": "crop_utils.crop_by_box (任务1/任务2共用)",
    }
    with open(OUT / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n=== 汇总 ===")
    for split in ("train", "val"):
        s = stats[split]
        print(f"  {split}: {s['images']}张图 -> {s['total_samples']}样本 "
              f"(背景块 {s['background_blocks']}, 无背景可裁的图 {s['images_no_background']})")
    print(f"\n输出目录: {OUT}")


if __name__ == "__main__":
    main()
