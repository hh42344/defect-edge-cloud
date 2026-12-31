"""plot_results.py — 把扫参/对比的 CSV 画成申报书可直接用的图

用法：
  python plot_results.py            # 同时画两张（文件存在才画）
  产物：
  - fig_tau_curve.png      τ 扫参权衡曲线（双 y 轴：时延 + 上云比例）
  - fig_model_compare.png  多模型五联图（mAP50 / Recall / crazing召回 / 体积 / 时延）

依赖：pip install matplotlib pandas（环境里应该都有）
中文显示：Windows 自动用微软雅黑，无需额外配置
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无窗口环境也能出图
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def plot_tau(csv_path="results/tau_summary.csv", out="figures/fig_tau_curve.png"):
    if not Path(csv_path).exists():
        print(f"[跳过] {csv_path} 不存在（先跑 route_v2.py）")
        return
    df = pd.read_csv(csv_path)

    tau_rows = df[df["方案"].str.startswith("tau=")].copy()
    tau_rows["tau"] = tau_rows["方案"].str.replace("tau=", "").astype(float)
    tau_rows = tau_rows.sort_values("tau")
    a = df[df["方案"] == "A_全边缘"].iloc[0]
    b = df[df["方案"] == "B_全上云"].iloc[0]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # 左轴：时延
    ax1.plot(tau_rows["tau"], tau_rows["p50_ms"], "o-", color="#1565C0", label="p50 时延")
    ax1.plot(tau_rows["tau"], tau_rows["p95_ms"], "s-", color="#E53935", label="p95 时延")
    ax1.axhline(a["p50_ms"], ls="--", lw=1, color="#888", alpha=0.6)
    ax1.axhline(b["p50_ms"], ls=":", lw=1, color="#888", alpha=0.6)
    ax1.text(tau_rows["tau"].min(), a["p50_ms"], "  全边缘 p50", va="bottom", fontsize=9, color="#666")
    ax1.text(tau_rows["tau"].min(), b["p50_ms"], "  全上云 p50", va="bottom", fontsize=9, color="#666")
    ax1.set_xlabel("分流阈值 τ")
    ax1.set_ylabel("端到端时延 (ms)")
    ax1.set_ylim(0, max(b["p95_ms"], tau_rows["p95_ms"].max()) * 1.15)

    # 右轴：上云比例
    ax2 = ax1.twinx()
    ax2.plot(tau_rows["tau"], tau_rows["上云比例"], "^--", color="#00897B", label="上云比例")
    ax2.set_ylabel("上云比例")
    ax2.set_ylim(0, 1)

    # 合并图例
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)

    ax1.set_title("置信度路由：τ 扫参权衡曲线（NEU-DET 测试集）")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"[完成] {out}")


def plot_compare(csv_path="results/compare_summary.csv",
                 out="figures/fig_model_compare.png",
                 selected="v10n"):
    """五联图：mAP50 / Recall / crazing 召回 / 体积 / 推理时延。
    统一高亮选定的模型；在 Recall 与 crazing 召回两格中额外强调（红框+红字）。"""
    if not Path(csv_path).exists():
        print(f"[跳过] {csv_path} 不存在（先跑 model_compare_v2.py）")
        return
    df = pd.read_csv(csv_path).sort_values("mAP50", ascending=False).reset_index(drop=True)

    # 容错匹配：CSV 里写的是 v10n，允许传 "v10n" 或 "YOLOv10n"
    models = df["model"].astype(str).tolist()
    sel_name = selected if selected in models else None
    if sel_name is None:
        for m in models:
            if str(m).lower() in str(selected).lower():
                sel_name = m
                break
    if sel_name is None:
        print(f"[警告] CSV 中找不到模型「{selected}」，将不画高亮")
        print(f"       CSV 里可选：{models}")

    # (列名, 标题, 颜色, 数值格式, 是否重点强调)
    items = [
        ("mAP50",            "mAP@0.5",                  "#1565C0", "{:.4f}", False),
        ("Recall",           "Recall（整体查全率）",       "#00897B", "{:.4f}", True),
        ("R_crazing",        "crazing 召回（短板类）",     "#7B1FA2", "{:.4f}", True),
        ("size_mb",          "模型体积 (MB) ↓越小越好",    "#F9A825", "{:.2f}", True),
        ("infer_ms_per_img", "CPU 推理时延 (ms/张) ↓",     "#EF6C00", "{:.1f}", False),
    ]
    items = [it for it in items if it[0] in df.columns]

    # 布局：上排 3 格（精度类），下排 2 格加宽（代价类）
    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 6, hspace=0.45, wspace=0.55)
    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 0:3], gs[1, 3:6]]
    axes = [fig.add_subplot(s) for s in slots]

    for ax, (col, label, color, fmt, emphasize) in zip(axes, items):
        vals = df[col].to_numpy()
        bars = ax.bar(models, vals, color=color, alpha=0.85)
        for i, (bar, v) in enumerate(zip(bars, vals)):
            is_sel = (models[i] == sel_name)
            if is_sel:
                bar.set_edgecolor("#D32F2F")
                bar.set_linewidth(2.5)
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt.format(v),
                    ha="center", va="bottom", fontsize=8,
                    fontweight="bold" if (is_sel and emphasize) else "normal",
                    color="#D32F2F" if (is_sel and emphasize) else "black")
        ax.set_title(label, fontsize=11.5)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=25, labelsize=9)
        ax.set_ylim(0, float(vals.max()) * 1.18)
        # 横轴标签里把选中模型标红
        for tick in ax.get_xticklabels():
            if tick.get_text() == sel_name:
                tick.set_color("#D32F2F")
                tick.set_fontweight("bold")

    fig.suptitle("多模型对比（NEU-DET 验证集 360 张；红框为最终选定的边缘模型）",
                 fontsize=13)
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.05, right=0.98)
    fig.savefig(out, dpi=200)
    print(f"[完成] {out}")


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only in ("all", "tau"):
        plot_tau()
    if only in ("all", "compare"):
        plot_compare()
