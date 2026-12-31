# -*- coding: utf-8 -*-
"""tools/plot_scheme_figs.py -- 申报书/研制报告用的两张示意图

fig_problem.png       三种方案都撞墙
fig_orchestration.png 端到端流程 + 四层编排
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

C_OK = "#2E7D32"
C_BAD = "#C62828"
C_TASK = "#2E7D32"
C_DATA = "#1565C0"
C_SCHED = "#E65100"
C_EVAL = "#6A1B9A"


def rbox(ax, x, y, w, h, fc="white", ec="#90A4AE", lw=1.2, r=0.012, z=2, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha))


def arrow(ax, x1, y1, x2, y2, color="#607D8B", lw=1.6, z=3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=13,
                                 color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0))


def fig_problem(out: Path) -> None:
    fig = plt.figure(figsize=(12.2, 4.9), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.955, "现有三条技术路线，每一条都撞墙",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#212121")

    panels = [
        dict(x=0.025, title="纯边缘 · 轻量模型",
             flow=[("图", "img"), ("端", "edge")],
             rows=[("时延 30 ms", True), ("整体召回 0.592", False),
                   ("crazing 漏检 60%", False)],
             tag="快，但漏得多", tag_c=C_BAD, hl=False),
        dict(x=0.355, title="全量上云 · 整图重检",
             flow=[("图", "img"), ("云", "cloud")],
             rows=[("单帧 490 ms", False), ("带宽 36 MB/s", False),
                   ("召回收益 ≈ 0", False)],
             tag="准不了，还慢", tag_c=C_BAD, hl=False),
        dict(x=0.685, title="云边协同 · 任务解耦",
             flow=[("图", "img"), ("端", "edge"), ("云", "cloud")],
             rows=[("边缘召回 0.865", True), ("真缺陷保留 98%", True),
                   ("虚警驳回 54%", True)],
             tag="本项目方案", tag_c=C_OK, hl=True),
    ]

    W, H, Y = 0.29, 0.62, 0.20
    for p in panels:
        x = p["x"]
        rbox(ax, x, Y, W, H,
             fc="#F1F8E9" if p["hl"] else "#FAFAFA",
             ec=C_OK if p["hl"] else "#B0BEC5",
             lw=2.2 if p["hl"] else 1.2)

        ax.text(x + W / 2, Y + H - 0.055, p["title"], ha="center", va="center",
                fontsize=11.5, fontweight="bold",
                color=C_OK if p["hl"] else "#37474F")

        n = len(p["flow"])
        bw, bh = 0.062, 0.085
        gap = (W - n * bw) / (n + 1)
        cy = Y + H - 0.215
        xs = []
        for i, (lab, kind) in enumerate(p["flow"]):
            bx = x + gap + i * (bw + gap)
            xs.append(bx)
            fc = "#CFD8DC" if kind == "img" else (
                "#C8E6C9" if kind == "edge" else "#BBDEFB")
            rbox(ax, bx, cy, bw, bh, fc=fc, ec="#78909C", lw=1.0, r=0.008, z=4)
            ax.text(bx + bw / 2, cy + bh / 2, lab, ha="center", va="center",
                    fontsize=9.5, color="#263238", zorder=5)
            if i > 0:
                arrow(ax, xs[i - 1] + bw, cy + bh / 2, bx, cy + bh / 2,
                      color="#546E7A", lw=1.3)

        ry = Y + H - 0.355
        for text, ok in p["rows"]:
            mark = "√" if ok else "×"
            mc = C_OK if ok else C_BAD
            ax.text(x + 0.022, ry, mark, ha="left", va="center",
                    fontsize=12, fontweight="bold", color=mc)
            ax.text(x + 0.055, ry, text, ha="left", va="center",
                    fontsize=10, color="#37474F")
            ry -= 0.078

        ax.text(x + W / 2, Y + 0.055, p["tag"], ha="center", va="center",
                fontsize=10, fontweight="bold", color=p["tag_c"])

    rbox(ax, 0.025, 0.035, 0.95, 0.105, fc="#FFF8E1", ec="#F9A825", lw=1.4, r=0.012)
    ax.text(0.5, 0.0875,
            "共同假设：用一个模型、在一侧、解决全部问题   ——   瓶颈不是模型不够好，而是任务没被切开",
            ha="center", va="center", fontsize=11, color="#4E342E", fontweight="bold")

    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"[完成] {out}")


def fig_orchestration(out: Path) -> None:
    fig = plt.figure(figsize=(13.6, 5.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.955, "云边协同四层编排：一次质检任务的端到端执行路径",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#212121")

    stages = [
        ("钢板图像", "img", None, "输入"),
        ("边缘检测", "task", C_TASK, "30 ms"),
        ("候选池", "sched", C_SCHED, "1092 框"),
        ("路由·预算 k", "sched", C_SCHED, "取前 k"),
        ("ROI 裁剪", "data", C_DATA, "224×224"),
        ("HTTP 传输", "data", C_DATA, "仅数十 KB"),
        ("云端复检", "task", C_TASK, "ResNet18"),
        ("合并输出", "img", None, "确认 / 驳回"),
    ]

    n = len(stages)
    Wb, gap = 0.090, 0.026
    total = n * Wb + (n - 1) * gap
    x0 = (1 - total) / 2
    yb, hb = 0.62, 0.135

    for i, (name, kind, color, sub) in enumerate(stages):
        x = x0 + i * (Wb + gap)
        fc = "#ECEFF1" if kind == "img" else "white"
        rbox(ax, x, yb, Wb, hb, fc=fc,
             ec=color if color else "#90A4AE", lw=1.6, r=0.010, z=2)
        if color:
            ax.add_patch(FancyBboxPatch((x + 0.004, yb + hb - 0.012), Wb - 0.008, 0.012,
                                        boxstyle="round,pad=0,rounding_size=0.004",
                                        fc=color, ec="none", zorder=4))
        ax.text(x + Wb / 2, yb + hb / 2 + 0.004, name, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="#263238", zorder=5)
        ax.text(x + Wb / 2, yb - 0.028, sub, ha="center", va="center",
                fontsize=8.2, color="#607D8B")

        if i > 0:
            px = x0 + (i - 1) * (Wb + gap) + Wb
            arrow(ax, px + 0.004, yb + hb / 2, x - 0.004, yb + hb / 2,
                  color="#78909C", lw=1.5)

    ax.add_patch(FancyArrowPatch((0.03, 0.47), (0.97, 0.47),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=C_EVAL, lw=2.0, linestyle=(0, (5, 3)),
                                 shrinkA=0, shrinkB=0, zorder=3))
    ax.text(0.5, 0.425, "评价编排：全程以 Recall@FPPI 度量（取代 mAP），并统计 p50 / p95 分段时延",
            ha="center", va="center", fontsize=10.5, color=C_EVAL, fontweight="bold")

    layers = [
        (C_TASK, "任务编排", "端定位、云定性；检测与复检任务形式解耦"),
        (C_DATA, "数据编排", "传 ROI 不传原图；带宽与相机分辨率解耦"),
        (C_SCHED, "调度编排", "按复检收益排序，在预算 k 内分配复检名额"),
    ]
    bw_, bh_ = 0.30, 0.175
    for i, (c, name, desc) in enumerate(layers):
        x = 0.03 + i * 0.325
        rbox(ax, x, 0.105, bw_, bh_, fc="white", ec=c, lw=1.6, r=0.012)
        ax.add_patch(FancyBboxPatch((x, 0.105 + bh_ - 0.042), bw_, 0.042,
                                    boxstyle="round,pad=0,rounding_size=0.010",
                                    fc=c, ec="none", zorder=4))
        ax.text(x + 0.02, 0.105 + bh_ - 0.021, name, ha="left", va="center",
                fontsize=10.5, fontweight="bold", color="white", zorder=5)
        ax.text(x + 0.02, 0.105 + (bh_ - 0.042) / 2, desc, ha="left", va="center",
                fontsize=8.8, color="#37474F")

    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"[完成] {out}")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    figdir = root / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig_problem(figdir / "fig_problem.png")
    fig_orchestration(figdir / "fig_orchestration.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
