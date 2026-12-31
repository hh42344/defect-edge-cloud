# -*- coding: utf-8 -*-
"""tools/eval_cls_on_detect.py -- 在「真实检测框」上评估云端分类器

为什么要这个脚本
    分类器在 GT 框上做到了 crazing 召回 0.9643、background 召回 0.9402，
    但那是在【人工精确标注框 + 随机撒的空白背景】上测的。
    真实推理时，云端拿到的是【检测器报出来的框】——可能偏、可能擦边、可能是纯噪声。

    本脚本就回答一个问题：分类器在真实检测框上，到底能不能筛掉虚警？

三个核心指标
    虚警驳回率   FP 框中被判为 background 的比例        ← 越高越好（省掉无效复检）
    真缺陷保留率 TP 框中未被判为 background 的比例      ← 越高越好（不能误杀召回）
    类别正确率   TP 框中，分类器判的类别与 GT 一致的比例

用法
    python tools\\eval_cls_on_detect.py
    python tools\\eval_cls_on_detect.py --conf-low 0.05 --conf-high 0.5

产出
    results/cls_on_detect_detail.csv    逐框明细（可溯源）
    results/cls_on_detect_summary.csv   按置信度分档的汇总
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = ["crazing", "inclusion", "patches",
               "pitted_surface", "rolled-in_scale", "scratches"]
# 分类器的 7 类顺序（ImageFolder 字母序）
CLS7 = ["background", "crazing", "inclusion", "patches",
        "pitted_surface", "rolled-in_scale", "scratches"]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def iou_one(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def load_gt(txt: Path, w: int, h: int):
    """YOLO 标签 -> [(类别名, (x1,y1,x2,y2)), ...]"""
    out = []
    if not txt.exists():
        return out
    for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = int(float(p[0]))
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        name = CLASS_NAMES[c] if 0 <= c < len(CLASS_NAMES) else str(c)
        out.append((name, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                           (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def match_flags(preds, gts, thr: float):
    """贪心匹配：返回 (每框 is_tp, 每框匹配到的 GT 类别)"""
    order = sorted(range(len(preds)), key=lambda i: -float(preds[i]["conf"]))
    used = [False] * len(gts)
    flags = [False] * len(preds)
    gt_cls = [None] * len(preds)
    for i in order:
        pc = preds[i]["cls"]
        box = preds[i]["xyxy"]
        best_j, best_v = -1, thr
        for j, (gc, gb) in enumerate(gts):
            if used[j] or gc != pc:
                continue
            v = iou_one(box, gb)
            if v >= best_v:
                best_j, best_v = j, v
        if best_j >= 0:
            used[best_j] = True
            flags[i] = True
            gt_cls[i] = gts[best_j][0]
    return flags, gt_cls


def preprocess(crop: Image.Image) -> np.ndarray:
    a = np.asarray(crop.convert("RGB"), dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def main() -> int:
    root = Path(__file__).resolve().parent.parent

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(root))
    ap.add_argument("--cache", default="results/cache/cache_v2.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--onnx", default="roi_classifier/roi_cls/best.onnx")
    ap.add_argument("--crop-utils-dir", default="roi_classifier/tools",
                    help="crop_utils.py 所在目录（必须与训练时同一版）")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--expand", type=float, default=1.15)
    ap.add_argument("--conf-low", type=float, default=0.05, help="候选池下界")
    ap.add_argument("--conf-high", type=float, default=0.50, help="候选池上界（≥此值直接输出）")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 张图（调试）")
    args = ap.parse_args()

    root = Path(args.root).resolve()

    # 统一裁剪函数：直接 import 交付包里的那一份，避免复制导致版本漂移
    sys.path.insert(0, str(root / args.crop_utils_dir))
    from crop_utils import crop_by_box  # noqa: E402

    import onnxruntime as ort
    sess = ort.InferenceSession(str(root / args.onnx),
                                providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    cache_path = root / args.cache
    if not cache_path.exists():
        print(f"[错误] 找不到 {cache_path}\n先跑：python tools\\eval_metrics.py")
        return 1
    records = json.loads(cache_path.read_text(encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]

    img_dir = root / "images" / args.split
    lbl_dir = root / "labels" / args.split

    detail = []
    n_img = 0
    for k, rec in enumerate(records, 1):
        img_path = img_dir / rec["img"]
        if not img_path.exists():
            continue
        n_img += 1
        w, h = rec["w"], rec["h"]
        gts = load_gt(lbl_dir / (Path(rec["img"]).stem + ".txt"), w, h)
        preds = rec.get("preds", [])
        flags, gt_cls = match_flags(preds, gts, args.iou)

        # 只评估候选池里的框（真实会被送云的那批）
        idx = [i for i, b in enumerate(preds)
               if args.conf_low <= float(b["conf"]) < args.conf_high]
        if not idx:
            continue

        crops, meta = [], []
        with Image.open(img_path) as im:
            for i in idx:
                b = preds[i]
                x1, y1, x2, y2 = b["xyxy"]
                # 像素框 -> 归一化 (cx,cy,w,h)，与 crop_by_box 的约定一致
                box = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                       (x2 - x1) / w, (y2 - y1) / h)
                crops.append(preprocess(crop_by_box(im, box, out_size=224,
                                                    expand=args.expand)))
                meta.append((i, b, flags[i], gt_cls[i]))

        # 分批推理
        for s in range(0, len(crops), args.batch):
            chunk = np.stack(crops[s:s + args.batch])
            logits = sess.run([out_name], {in_name: chunk})[0]
            for row, (i, b, is_tp, gcl) in zip(logits, meta[s:s + args.batch]):
                e = np.exp(row - row.max())
                p = e / e.sum()
                j = int(p.argmax())
                detail.append({
                    "img": rec["img"], "conf": round(float(b["conf"]), 4),
                    "det_cls": b["cls"], "is_tp": int(is_tp),
                    "gt_cls": gcl or "",
                    "pred": CLS7[j], "prob": round(float(p[j]), 4),
                    "p_bg": round(float(p[0]), 4),
                    "is_bg": int(CLS7[j] == "background"),
                })

        if k % 60 == 0:
            print(f"  [{k}/{len(records)}] 已处理 ...")

    if not detail:
        print("[错误] 候选池里没有框，检查 --conf-low / --conf-high 或 cache 内容")
        return 1

    # ---------- 总体 ----------
    tp = [d for d in detail if d["is_tp"]]
    fp = [d for d in detail if not d["is_tp"]]

    def rate(xs, key="is_bg"):
        return sum(d[key] for d in xs) / len(xs) if xs else 0.0

    rej = rate(fp)                       # FP 中被判为 background 的比例
    keep = 1 - rate(tp)                  # TP 中未被判为 background 的比例
    cls_ok = (sum(1 for d in tp if d["pred"] == d["gt_cls"]) / len(tp)) if tp else 0.0

    print("\n" + "=" * 62)
    print(f"在「真实检测框」上评估  |  图数 {n_img}  |  候选池框 {len(detail)}"
          f"（conf ∈ [{args.conf_low}, {args.conf_high})）")
    print("=" * 62)
    print(f"  真缺陷框 (TP)  {len(tp):>5} 个")
    print(f"  虚警框   (FP)  {len(fp):>5} 个   （占 {len(fp)/len(detail):.1%}）")
    print("-" * 62)
    print(f"  ★ 虚警驳回率     {rej:.4f}   （FP 中被判 background 的比例，越高越好）")
    print(f"  ★ 真缺陷保留率   {keep:.4f}   （TP 中未被驳回的比例，越高越好）")
    print(f"    类别正确率     {cls_ok:.4f}   （保留的 TP 中类别判对的比例）")
    print("=" * 62)

    # ---------- 按置信度分档 ----------
    bands = [(0.05, 0.10), (0.10, 0.15), (0.15, 0.20),
             (0.20, 0.30), (0.30, 0.40), (0.40, 0.50)]
    summary = []
    print("\n按置信度分档（路由就是按这个分档挑框的）：")
    print(f"{'区间':<14}{'框数':>6}{'TP':>6}{'FP':>6}{'虚警驳回率':>12}{'真缺陷保留率':>14}")
    print("-" * 62)
    for lo, hi in bands:
        sub = [d for d in detail if lo <= d["conf"] < hi]
        if not sub:
            continue
        stp = [d for d in sub if d["is_tp"]]
        sfp = [d for d in sub if not d["is_tp"]]
        r = rate(sfp)
        kp = 1 - rate(stp)
        print(f"[{lo:.2f},{hi:.2f})   {len(sub):>6}{len(stp):>6}{len(sfp):>6}"
              f"{r:>12.3f}{kp:>14.3f}")
        summary.append({"conf_lo": lo, "conf_hi": hi, "n": len(sub),
                        "n_tp": len(stp), "n_fp": len(sfp),
                        "fp_reject_rate": round(r, 4),
                        "tp_keep_rate": round(kp, 4)})

    # ---------- 落盘 ----------
    res = root / "results"
    res.mkdir(parents=True, exist_ok=True)
    with open(res / "cls_on_detect_detail.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader(); w.writerows(detail)
    if summary:
        with open(res / "cls_on_detect_summary.csv", "w", newline="",
                  encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader(); w.writerows(summary)

    print(f"\n已写入 results/cls_on_detect_detail.csv（{len(detail)} 行）")
    if summary:
        print("已写入 results/cls_on_detect_summary.csv")

    print("\n解读：")
    print("  · 虚警驳回率高 → 云端能省掉大量无效复检")
    print("  · 真缺陷保留率低 → 会把真缺陷误判成背景，直接伤召回（不可接受）")
    print("  · 若两者都高，说明这套「边缘多报 + 云端驳回」的架构成立")
    return 0


if __name__ == "__main__":
    sys.exit(main())
