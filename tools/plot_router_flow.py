# -*- coding: utf-8 -*-
"""tools/plot_router_flow.py -- 图 3-2 预算约束下的学习型路由算法流程（大字精简版）"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

C_OFF = "#2E7D32"
C_ON = "#1565C0"
C_MODEL = "#E65100"


def rbox(ax, x, y, w, h, fc="white", ec="#90A4AE", lw=1.6, r=0.012, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, p1, p2, color="#546E7A", lw=2.2, rad=0.0, z=2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=20,
                                 color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2, zorder=z))


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out = root / "figures" / "fig_router_flow.png"

    fig = plt.figure(figsize=(13.0, 7.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.955, "预算约束下的学习型路由算法流程",
            ha="center", va="center", fontsize=22, fontweight="bold", color="#212121")

    # 泳道
    rbox(ax, 0.020, 0.030, 0.450, 0.865, fc="#F1F8E9", ec=C_OFF, lw=2.0, r=0.016, z=1)
    rbox(ax, 0.530, 0.030, 0.450, 0.865, fc="#E3F2FD", ec=C_ON, lw=2.0, r=0.016, z=1)
    ax.text(0.245, 0.830, "离线训练", ha="center", va="center",
            fontsize=19, fontweight="bold", color=C_OFF)
    ax.text(0.755, 0.830, "在线推理", ha="center", va="center",
            fontsize=19, fontweight="bold", color=C_ON)

    BW, BH = 0.370, 0.110
    LX, RX = 0.060, 0.570
    ys = [0.680, 0.540, 0.400, 0.260, 0.120]

    left = ["① 训练集候选框", "② 决策前特征提取", "③ 复检价值标签",
            "④ 按图 5 折交叉验证", "⑤ 训练排序模型"]
    right = ["① 待检图像候选池", "② 同一套特征", "③ 路由模型打分",
             "④ 取前 k 个", "⑤ 上传云端复检"]

    for labels, x, color, fc_edge in (
            (left, LX, "#1B5E20", C_OFF), (right, RX, "#0D47A1", C_ON)):
        for i, (t, y) in enumerate(zip(labels, ys)):
            highlight = (i == len(ys) - 1)
            if highlight and x == LX:
                rbox(ax, x, y, BW, BH, fc="#FFF3E0", ec=C_MODEL, lw=2.6)
                ax.text(x + BW / 2, y + BH / 2, t, ha="center", va="center",
                        fontsize=16.5, fontweight="bold", color=C_MODEL)
            else:
                rbox(ax, x, y, BW, BH, fc="white", ec=fc_edge, lw=1.8)
                ax.text(x + BW / 2, y + BH / 2, t, ha="center", va="center",
                        fontsize=16.5, fontweight="bold", color=color)
            if i > 0:
                arrow(ax, (x + BW / 2, ys[i - 1]), (x + BW / 2, y + BH))

    # 模型参数 -> 在线打分
    arrow(ax, (LX + BW + 0.004, ys[4] + BH / 2),
          (RX - 0.004, ys[2] + BH / 2), color=C_MODEL, lw=2.6, rad=-0.25)
    ax.text(0.503, 0.400, "模型参数 w", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color=C_MODEL, rotation=-22,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_MODEL, lw=1.2))

    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"[完成] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
