# -*- coding: utf-8 -*-
"""tools/train_router.py -- 路由打分器：学习"_送哪个框最可能捞回真缺陷_"

要回答的问题
    边缘每图平均有 3 个候选框，云端只能看 k 个。
    按置信度排序（conf_desc）是当前最好的简单策略：k=2 时 Recall = 0.7685。
    学了多特征之后，能不能更高？

方法
    标签  : is_tp（这个框和 GT 对上了 = 真缺陷）
    特征  : 决策前可得的 7 类信息（conf / 类别的 one-hot / 面积 / 长短比 /
            同图同类框数 / 同图最大 conf / 同图框总数）
    模型  : 逻辑回归（样本 ~1000，用神经网络必过拟合）
    验证  : 按【图】5 折交叉验证，取 out-of-fold 分数后再统一评估
            （同一张图的框绝不跨折）

对比
    random / conf_asc / conf_desc / 学习路由

用法
    前置：先跑 tools\\eval_cls_on_detect.py 生成逐框标签
    python tools\\train_router.py

产出
    results/router_eval.csv      每个 k × 每条策略的 Recall
    results/router_coef.csv      逻辑回归系数（可解释性）
    figures/fig_router.png       四条曲线
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CLASS_NAMES = ["crazing", "inclusion", "patches",
               "pitted_surface", "rolled-in_scale", "scratches"]
N_FOLD = 5
SEED = 0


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
        name = CLASS_NAMES[c] if 0 <= c < len(CLASS_NAMES) else str(c)
        out.append((name, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                           (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def count_tp(preds, gts, thr: float = 0.5) -> int:
    """预测框按置信度降序贪心匹配 GT，返回 TP 个数"""
    order = sorted(range(len(preds)), key=lambda i: -float(preds[i]["conf"]))
    used = [False] * len(gts)
    tp = 0
    for i in order:
        pc, box = preds[i]["cls"], preds[i]["xyxy"]
        best_j, best_v = -1, thr
        for j, (gc, gb) in enumerate(gts):
            if used[j] or gc != pc:
                continue
            v = iou_one(box, gb)
            if v >= best_v:
                best_j, best_v = j, v
        if best_j >= 0:
            used[best_j] = True
            tp += 1
    return tp


# ---------------------------------------------------------------- 工具

def auc_score(scores, labels) -> float:
    """rank 法算 AUC（正样本分数高于负样本的概率）"""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_logreg(X, y, l2=1e-3, iters=300):
    """用 L-BFGS 拟合逻辑回归（不依赖 sklearn，只用 numpy）"""
    X = np.hstack([X, np.ones((len(X), 1))])          # 加偏置列
    w = np.zeros(X.shape[1])

    def loss_grad(w):
        z = X @ w
        # 数值稳定的 sigmoid
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        loss += l2 * np.sum(w[:-1] ** 2)
        grad = X.T @ (p - y) / len(y)
        grad[:-1] += 2 * l2 * w[:-1]
        return loss, grad

    # 简单梯度下降（步长自适应），比 L-BFGS 好实现且这里维度很小
    lr = 1.0
    loss, grad = loss_grad(w)
    for _ in range(iters * 20):
        w_new = w - lr * grad
        loss_new, grad_new = loss_grad(w_new)
        if loss_new < loss:
            w, loss, grad = w_new, loss_new, grad_new
            lr *= 1.02
        else:
            lr *= 0.5
            if lr < 1e-8:
                break
    return w


def predict_logreg(w, X):
    X = np.hstack([X, np.ones((len(X), 1))])
    z = np.clip(X @ w, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------- 主流程

def main() -> int:
    root = Path(__file__).resolve().parent.parent
    cache_path = root / "results" / "cache" / "cache_v2.json"
    det_path = root / "results" / "cls_on_detect_detail.csv"

    if not cache_path.exists():
        print(f"[错误] 找不到 {cache_path}\n先跑：python tools\\eval_metrics.py")
        return 1
    if not det_path.exists():
        print(f"[错误] 找不到 {det_path}\n先跑：python tools\\eval_cls_on_detect.py")
        return 1

    records = json.loads(cache_path.read_text(encoding="utf-8"))
    # 逐框标签：key = 图名|conf|检测类别
    labels = {}
    for r in csv.DictReader(open(det_path, encoding="utf-8-sig")):
        labels[f"{r['img']}|{r['conf']}|{r['det_cls']}"] = int(r["is_tp"])

    LOW, HIGH = 0.05, 0.50
    rows = []
    for rec in records:
        img, w, h = rec["img"], rec["w"], rec["h"]
        preds = rec.get("preds", [])
        if not preds:
            continue
        img_max = max(float(p["conf"]) for p in preds)
        n_boxes = len(preds)
        cnt_cls = Counter(p["cls"] for p in preds)

        for b in preds:
            conf = float(b["conf"])
            if not (LOW <= conf < HIGH):
                continue
            key = f"{img}|{round(conf, 4)}|{b['cls']}"
            if key not in labels:
                continue
            x1, y1, x2, y2 = b["xyxy"]
            bw, bh = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
            onehot = [1.0 if b["cls"] == c else 0.0 for c in CLASS_NAMES]
            rows.append({
                "img": img,
                "is_tp": labels[key],
                "conf": conf,
                "n_same": cnt_cls[b["cls"]],
                "img_max": img_max,
                "n_boxes": n_boxes,
                "feat": [conf,
                         (bw * bh) / (w * h),
                         bw / bh,
                         cnt_cls[b["cls"]],
                         img_max,
                         n_boxes] + onehot,
            })

    if not rows:
        print("[错误] 没拼出任何样本，检查 cache 与标签文件的 key 是否对得上")
        return 1

    imgs = sorted({r["img"] for r in rows})
    y = np.array([r["is_tp"] for r in rows])
    X = np.array([r["feat"] for r in rows], dtype=float)
    conf = np.array([r["conf"] for r in rows])

    print(f"样本 {len(rows)} 个框 / {len(imgs)} 张图 | 正样本(真缺陷) {int(y.sum())} "
          f"({y.mean():.1%}) | 特征 {X.shape[1]} 维")

    # ---------- 按图 5 折，拿 out-of-fold 分数 ----------
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(imgs))
    fold_of_img = {imgs[i]: k % N_FOLD for k, i in enumerate(perm)}
    fold_of_box = np.array([fold_of_img[r["img"]] for r in rows])

    oof = np.zeros(len(rows))
    for k in range(N_FOLD):
        tr = fold_of_box != k
        te = ~tr
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        w = fit_logreg((X[tr] - mu) / sd, y[tr])
        oof[te] = predict_logreg(w, (X[te] - mu) / sd)

    auc = auc_score(oof, y)
    print(f"按图 {N_FOLD} 折交叉验证  AUC = {auc:.4f}   "
          f"（0.5=瞎猜；≥0.70 才可用）")

    # 全量重训一次，导出系数供解释
    mu, sd = X.mean(0), X.std(0) + 1e-9
    w_full = fit_logreg((X - mu) / sd, y)
    coef_names = ["conf", "area_ratio", "aspect", "n_same",
                  "img_max", "n_boxes"] + [f"cls_{c}" for c in CLASS_NAMES]
    coef_rows = [{"feature": n, "coef": round(float(v), 4)}
                 for n, v in zip(coef_names, w_full[:-1])]
    coef_rows.sort(key=lambda r: -abs(r["coef"]))
    with open(root / "results" / "router_coef.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=["feature", "coef"])
        wr.writeheader()
        wr.writerows(coef_rows)

    print("\n逻辑回归系数（绝对值越大越重要）：")
    for r in coef_rows[:8]:
        print(f"  {r['feature']:<18} {r['coef']:+.3f}")

    # ---------- 评估：按图取前 k ----------
    # 系统召回 = (高置信框直接输出的 TP + 送检选中且为真的 TP) / 这些图的 GT 总数
    by_img = defaultdict(list)
    for i, r in enumerate(rows):
        by_img[r["img"]].append(i)

    by_name = {rec["img"]: rec for rec in records}
    base_tp, n_gt_total = 0, 0
    for im in by_img:
        rec = by_name[im]
        gts = load_gt(root / "labels" / "val" / (Path(im).stem + ".txt"),
                      rec["w"], rec["h"])
        n_gt_total += len(gts)
        high = [p for p in rec["preds"] if float(p["conf"]) >= HIGH]
        base_tp += count_tp(high, gts)
    print(f"评估覆盖 {len(by_img)} 张图 / GT {n_gt_total} 个 / "
          f"高置信直接输出 TP {base_tp} 个 → 基线召回 {base_tp / n_gt_total:.4f}")

    def tp_at(k, score):
        tp = 0
        for _, idxs in by_img.items():
            idxs = sorted(idxs, key=lambda i: -score[i])[:k]
            tp += int(y[idxs].sum())
        return tp

    kmax = 5
    strategies = {
        "random": None,
        "conf_asc": -conf,
        "conf_desc": conf,
        "learned": oof,
    }

    rng2 = np.random.default_rng(SEED)
    table = []
    for k in range(0, kmax + 1):
        for name, sc in strategies.items():
            if name == "random":
                reps = []
                for _ in range(20):
                    rnd = rng2.random(len(rows))
                    reps.append(tp_at(k, rnd))
                tp = float(np.mean(reps))
            else:
                tp = tp_at(k, sc)
            table.append({"k": k, "strategy": name,
                          "tp_selected": int(round(tp)),
                          "recall": round((base_tp + tp) / n_gt_total, 4)})

    with open(root / "results" / "router_eval.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        wr.writeheader()
        wr.writerows(table)

    print(f"\n{'k':>2} {'random':>9} {'conf_asc':>9} {'conf_desc':>10} {'learned':>9}")
    print("-" * 44)
    for k in range(0, kmax + 1):
        d = {r["strategy"]: r["recall"] for r in table if r["k"] == k}
        print(f"{k:>2} {d['random']:>9.4f} {d['conf_asc']:>9.4f} "
              f"{d['conf_desc']:>10.4f} {d['learned']:>9.4f}")

    gain = {k: next(r["recall"] for r in table if r["k"] == k and r["strategy"] == "learned")
               - next(r["recall"] for r in table if r["k"] == k and r["strategy"] == "conf_desc")
            for k in range(1, kmax + 1)}
    best_k = max(gain, key=gain.get)
    print(f"\n相对 conf_desc 的提升：最大在 k={best_k}，"
          f"{gain[best_k]*100:+.2f} 个百分点")

    # ---------- 画图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        style = {"random": ("#7f8c8d", "o-", "random"),
                 "conf_asc": ("#2980b9", "s--", "conf 升序（最不确定优先）"),
                 "conf_desc": ("#e67e22", "^-", "conf 降序（最可能为真优先）"),
                 "learned": ("#c0392b", "D-", f"学习型路由（AUC={auc:.3f}）")}
        fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
        for name, (c, m, lab) in style.items():
            xs = [r["k"] for r in table if r["strategy"] == name]
            ys = [r["recall"] for r in table if r["strategy"] == name]
            ax.plot(xs, ys, m, color=c, lw=1.8, ms=5, label=lab)
        ax.set_xlabel("k  (每图送检候选框数)")
        ax.set_ylabel("Recall")
        ax.set_title(f"路由策略对比（{N_FOLD} 折按图交叉验证，out-of-fold）")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        ax.set_xticks(range(0, kmax + 1))
        fig.tight_layout()
        fig.savefig(root / "figures" / "fig_router.png")
        print("\n已写入 results/router_eval.csv、results/router_coef.csv、"
              "figures/fig_router.png")
    except Exception as e:
        print(f"[提示] 画图失败（{e}），但 CSV 已写好")

    # ---------- 结论 ----------
    print("\n" + "=" * 52)
    if auc < 0.60:
        print("结论：AUC 太低，多特征没有带来判别力 → 退回 conf_desc 基线")
    elif gain[best_k] >= 0.03:
        print(f"结论：学习型路由有效，k={best_k} 时比基线高 "
              f"{gain[best_k]*100:.1f} 个点 ✅")
    elif gain[best_k] > 0:
        print(f"结论：有提升但幅度小（{gain[best_k]*100:.1f} 个点），"
              f"需要补特征或补困难负样本")
    else:
        print("结论：打不过 conf_desc，说明单靠这些特征不够 → 需要更强的特征")
    print("=" * 52)
    return 0


if __name__ == "__main__":
    sys.exit(main())
