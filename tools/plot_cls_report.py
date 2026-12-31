# -*- coding: utf-8 -*-
"""tools/plot_cls_report.py -- 分类器报告图（混淆矩阵 + 虚警分解）

为什么还需要画图
    交付包里只有 confusion_matrix.csv，没有图；而论文/答辩需要：
      ① 混淆矩阵热力图 —— 证明分类器每类都学到了
      ② 虚警分解图     —— 证明"驳回率低"是口径问题，不是模型废了

产出
    figures/fig_confusion.png    7×7 混淆矩阵（行归一化 + 计数）
    figures/fig_fp_breakdown.png FP 按重叠度分解 + 判决阈值扫描

依赖
    roi_classifier/roi_cls/confusion_matrix.csv   （交付包自带）
    results/cache/cache_v2.json                      （检测框）
    results/cls_on_detect_detail.csv                 （逐框 p_bg / is_tp）
    labels/val/*.txt                                 （算重叠度用）
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CLS7 = ["background", "crazing", "inclusion", "patches",
        "pitted_surface", "rolled-in_scale", "scratches"]
CLS_CN = ["背景", "裂纹", "夹杂", "斑块", "麻点", "氧化皮", "划痕"]
DET_CLS = ["crazing", "inclusion", "patches",
           "pitted_surface", "rolled-in_scale", "scratches"]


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
    out = []
    if not txt.exists():
        return out
    for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = int(float(p[0]))
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        name = DET_CLS[c] if 0 <= c < len(DET_CLS) else str(c)
        out.append((name, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                           (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    figdir = root / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    # ---------------- 图 1：混淆矩阵 ----------------
    cm_path = root / "roi_classifier" / "roi_cls" / "confusion_matrix.csv"
    if cm_path.exists():
        cm = np.loadtxt(cm_path, delimiter=",", dtype=int)
        row_sum = cm.sum(1, keepdims=True)
        norm = cm / np.maximum(row_sum, 1)

        fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(7)); ax.set_yticks(range(7))
        ax.set_xticklabels(CLS_CN, rotation=30, ha="right")
        ax.set_yticklabels(CLS_CN)
        ax.set_xlabel("模型预测"); ax.set_ylabel("人工标注")
        ax.set_title("ResNet18 混淆矩阵（行归一化，括号内为样本数）", fontsize=11)

        for i in range(7):
            for j in range(7):
                v = norm[i, j]
                if v < 0.005:
                    continue
                ax.text(j, i, f"{v:.2f}\n({cm[i, j]})", ha="center", va="center",
                        fontsize=7.5, color="white" if v > 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="占该行比例")
        fig.tight_layout()
        fig.savefig(figdir / "fig_confusion.png")
        print("[完成] figures/fig_confusion.png")
        print(f"       总体准确率 {np.trace(cm)/cm.sum():.4f}"
              f"（{np.trace(cm)}/{cm.sum()}）")
    else:
        print(f"[跳过] 找不到 {cm_path}")

    # ---------------- 图 2：虚警分解 + 阈值扫描 ----------------
    cache_path = root / "results" / "cache" / "cache_v2.json"
    det_path = root / "results" / "cls_on_detect_detail.csv"
    if not (cache_path.exists() and det_path.exists()):
        print("[跳过] 缺少 cache_v2.json 或 cls_on_detect_detail.csv")
        return 0

    records = json.loads(cache_path.read_text(encoding="utf-8"))
    det = {f"{r['img']}|{r['conf']}|{r['det_cls']}": r
           for r in csv.DictReader(open(det_path, encoding="utf-8-sig"))}

    rows = []
    for rec in records:
        w, h = rec["w"], rec["h"]
        gts = load_gt(root / "labels" / "val" / (Path(rec["img"]).stem + ".txt"), w, h)
        for b in rec.get("preds", []):
            c = float(b["conf"])
            if not (0.05 <= c < 0.50):
                continue
            key = f"{rec['img']}|{round(c, 4)}|{b['cls']}"
            d = det.get(key)
            if d is None:
                continue
            mx = max((iou_one(b["xyxy"], g[1]) for g in gts), default=0.0)
            rows.append({"is_tp": d["is_tp"] == "1",
                         "p_bg": float(d["p_bg"]), "max_iou": mx})

    fp = [r for r in rows if not r["is_tp"]]
    tp = [r for r in rows if r["is_tp"]]
    buckets = [(0.00, 0.05, "纯背景\nIoU<0.05"), (0.05, 0.15, "轻微重叠\n0.05-0.15"),
               (0.15, 0.30, "明显重叠\n0.15-0.30"), (0.30, 0.50, "基本框到\n0.30-0.50")]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    # 左：FP 分解（数量 + 驳回率）
    ax = axes[0]
    names, cnts, rejs = [], [], []
    for lo, hi, name in buckets:
        sub = [r for r in fp if lo <= r["max_iou"] < hi]
        if not sub:
            continue
        names.append(name)
        cnts.append(len(sub))
        rejs.append(sum(1 for r in sub if r["p_bg"] >= 0.10) / len(sub))
    x = np.arange(len(names))
    bars = ax.bar(x, cnts, color="#90A4AE", alpha=0.85, label="框数")
    for b_, v in zip(bars, cnts):
        ax.text(b_.get_x() + b_.get_width() / 2, v, str(v),
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("候选框数")
    ax.set_title("虚警框按「与真实缺陷的重叠度」分解", fontsize=11)

    ax2 = ax.twinx()
    ax2.plot(x, rejs, "o-", color="#C62828", lw=2, ms=7, label="驳回率（阈值0.10）")
    for i, v in enumerate(rejs):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", color="#C62828", fontsize=9)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("驳回率", color="#C62828")
    ax2.tick_params(axis="y", colors="#C62828")
    ax.set_ylim(0, max(cnts) * 1.25)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("虚警框按「与真实缺陷的重叠度」分解\n（只有 IoU<0.05 的才算真误报）",
                 fontsize=10.5)

    # 右：阈值扫描
    ax = axes[1]
    ts = np.arange(0.01, 0.81, 0.01)
    pure = [r for r in fp if r["max_iou"] < 0.05]
    rej = [(np.array([r["p_bg"] for r in pure]) >= t).mean() for t in ts]
    kill = [(np.array([r["p_bg"] for r in tp]) >= t).mean() for t in ts]
    ax.plot(ts, rej, "-", color="#2E7D32", lw=2, label="虚警驳回率（纯背景框）")
    ax.plot(ts, kill, "--", color="#C62828", lw=2, label="真缺陷误杀率")
    ax.axvline(0.10, color="gray", ls=":", lw=1)
    ax.text(0.11, 0.05, "推荐阈值 0.10", color="gray", fontsize=8.5)
    ax.set_xlabel("判决阈值 t（p_bg > t 判为背景并驳回）")
    ax.set_ylabel("比例")
    ax.set_ylim(0, 1)
    ax.set_title("判决阈值扫描：驳回虚警 vs 误杀真缺陷", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right", fontsize=9)

    fig.tight_layout()
    fig.savefig(figdir / "fig_fp_breakdown.png")
    print("[完成] figures/fig_fp_breakdown.png")

    pure_n = len([r for r in fp if r["max_iou"] < 0.05])
    print(f"       FP {len(fp)} 个，其中纯背景 {pure_n} 个"
          f"（{pure_n/len(fp):.1%}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
