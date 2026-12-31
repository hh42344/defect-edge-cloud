# 面向产线视觉质检的云边协同 AI 服务编排系统

NEU-DET 热轧带钢表面缺陷数据集（1800 幅、6 类、200×200 灰度）上的云边协同质检实验仓库。

**一句话架构**：边缘轻量检测（YOLOv10n）负责「**不漏**」→ 候选池 → 预算约束路由挑 k 个 → ROI 裁剪上传 → 云端分类复检（ResNet18）负责「**不误**」。评价以 Recall / FPPI（FROC）为主，不用 mAP。

> 状态日期：2026-12-31。**组件级验证完成，端到端云边联调尚未开始。**

---

## 1. 目录结构

```
defect-edge-cloud/
├── README.md / .gitignore / neu_det.yaml
├── app.py                     Streamlit 演示（占位版：云端仍是阈值占位规则）
├── tools/                     分析、评估、画图脚本（13 个）
├── data_pipeline/             分类数据集构建（原 B线_脚本与说明）
│   ├── build_dataset.py       生成 dataset_cls_v2（7 类 ROI）
│   ├── crop_utils.py          统一裁剪函数 crop_by_box（外扩 1.15 + letterbox）
│   ├── roi_qc.py              ROI 质检（尺寸/空白/重复）
│   ├── README_B线说明.md      林依凝的原始交付说明（路径仍为旧的，仅作历史参考）
│   ├── dataset_cls_v2/        ⚠ 不进 Git：7528 张 224×224 ROI（train/val × 7 类）
│   └── roi_qc/                GT ROI 质检拼图 + manifest + qc_report
├── roi_classifier/            云端复检分类器（原 ResNet18_正式交付）
│   ├── roi_cls/               best.onnx / best.pt（不进 Git）+ 指标 / 混淆矩阵 / README
│   └── tools/                 train_roi_cls.py / infer_roi.py / crop_utils.py
├── models/                    8 个 YOLO：v8n/v8s/v8m/v9t/v10n/v11n/v12n/v26n
├── images/  labels/           NEU-DET：train 1440 / val 360（images 不进 Git，labels 进）
├── test_images/               19 张手动测试图
├── results/                   结果表 CSV；results/cache/ 为中间缓存（不进 Git）
├── figures/                   10 张图
├── docs/                      术语表、分工计划、路由基线实验、交接文档
<<<<<<< HEAD
=======
├── archive/                   旧版数据集与改代码前备份
│   ├── dataset_cls_v1/        旧版分类数据集（硬拉伸、BG=2）已废弃
│   └── backups/               改代码前的 *.orig
├── other/                     v1 早期脚本（历史，勿用于当前实验）
├── 新建文件夹/                 9–10 月旧 DQN / routing 实验（历史，不进 Git）
├── runs/                      Ultralytics 训练产物（不进 Git）
└── .conda_env/                Python 环境（1.2GB，不进 Git）
```

> `other/` 和 `新建文件夹/` 因 Windows 文件权限没能在整理时移入 `archive/`，原处保留并已加入 `.gitignore`。`archive/dataset_cls_v1/` 是旧版分类数据集，**不要拿来训练**。
>
> `docs/分工与任务计划.md` 写于 11-20，里面的一些数字/结论（如 v9t 选型）已经过时，仅作分工参考；当前数字以本 README 第 3 节为准。

---

## 2. 数据流（哪一步读什么、写什么）

```
images/ + labels/
   ├── tools/eval_metrics.py ──► results/froc.csv
   │                         ├─► results/metrics_by_class.csv
   │                         ├─► results/cache/cache_v2.json
   │                         └─► figures/fig_froc.png
   ├── tools/box_stats.py     ──► results/box_stats.csv
   ├── tools/model_compare_v2.py ──► results/compare_summary.csv
   ├── tools/route_v2.py      ──► results/tau_summary.csv
   ├── data_pipeline/build_dataset.py ──► data_pipeline/dataset_cls_v2/
   │                                     └─► roi_classifier/tools/train_roi_cls.py
   │                                         └─► roi_classifier/roi_cls/best.onnx
   └── tools/eval_cls_on_detect.py ──► results/cls_on_detect_detail.csv
                                     ├─► results/cls_on_detect_summary.csv
                                     └─► tools/train_router.py ──► results/router_eval.csv
                                                                 ├► results/router_coef.csv
                                                                 └► figures/fig_router.png
```

---

## 3. 现在的进度（2026-12-31）

| 模块 | 状态 | 关键结果 |
|---|---|---|
| 数据体检 | ✅ | NEU-DET 1800 幅；train 1440 / val 360；已核对无重叠 |
| 8 模型评测 | ✅ | 选定 **YOLOv10n**：8.96 MB、CPU 30 ms；mAP50 0.7502、整体召回 0.7135、crazing 召回 0.3643（8 个中最高） |
| 阈值 / 延迟建模 | ✅ | 阈值 0.50→0.05：召回 0.592→0.864，FPPI 0.23→2.63；p95 是上云比例台阶（1.4%→38.2 ms，6.7%→470.9 ms） |
| FROC 评价体系 | ✅ | 95 个阈值点；`results/froc.csv`、`metrics_by_class.csv` |
| 云端分类器 | ✅ | ResNet18 七分类（`dataset_cls_v2` 7528 张）：人工标注框上 background 召回 0.9402、crazing 0.9643、总 acc 96.1%；ONNX 与 pt 最大 logit 误差 6.4e-5、0 预测差异 |
| 分类器在真实检测框上的评估 | ✅ | 1092 个候选框：228 TP / 864 FP；**纯背景 FP（314 个）驳回率 0.376（argmax）/ 0.535（p_bg>0.10）**，真缺陷保留 0.9825；**0.940→0.376 的落差来自训练/部署背景分布不一致** |
| 路由基线 / 学习型路由 | ⚠ 仅离线 | 逻辑回归 12 特征、按图 5 折：AUC 0.7452；k=2 时 0.7486 vs 置信度降序 0.7302（+1.84 个百分点，289 张有候选框的图 / 708 GT）；360 张全套基线 k=2：随机 0.7284、asc 0.6814、desc 0.7685、oracle 0.8532 |
| 数据级 | ⚠ 只有规范 | `crop_by_box`（外扩 1.15、letterbox、224）；没做真实带宽/HTTP |
| 系统联调 | ❌ 未开始 | 没有 `cloud_service.py`、HTTP 客户端、五段时延、360 张端到端结果 |
| 演示 | ⚠ 占位 | `app.py` 云端仍是 `conf>=0.3` 的占位规则，没有真分类器/预算 k/计时，且还在 `images/train` |
<<<<<<< HEAD
| 文档 | ✅ | 大创申报书文本多轮修改；挑战杯材料只在各人本机，不进 Git |
=======

**关键未完成项（按优先级）**：

1. **P0 系统联调**：云端服务加载 `roi_classifier/roi_cls/best.onnx`，边缘 HTTP 客户端，五段打点（边缘检测 / 路由决策 / ROI 裁剪编码 / 网络往返 / 云端分类），360 张跑通，出 `latency_log.csv`、p50/p95、端到端 Recall/FPPI。
2. **P1 困难负样本**：从**训练集**的真实误报中挖纯背景 FP（conf∈[0.05,0.5)、与所有 GT 的 max IoU<0.05），不能用 val，不能把偏移框（IoU 0.05–0.5）标成 background；重训 ResNet18。
3. **P1 在线化**：保存路由模型（现在只有 `router_coef.csv`，没截距/均值方差）；把 `p_bg > 0.10 → 驳回` 接进链路；更新 `app.py`。
4. **P2**：真实板卡时延、论文/软著/专利。

---

## 4. 常用命令

> 从**项目根目录**运行；`.conda_env` 不随仓库分发，没有它时按需 `conda create` 后装 ultralytics/onnxruntime 等。

```powershell
# 检测与评价
.\.conda_env\python.exe tools\box_stats.py
.\.conda_env\python.exe tools\eval_metrics.py --model models\YOLOv10n\yolov10n_best.onnx --split val
.\.conda_env\python.exe tools\plot_baseline.py
.\.conda_env\python.exe tools\route_v2.py
.\.conda_env\python.exe tools\model_compare_v2.py

# 云端复检评估 / 路由
.\.conda_env\python.exe tools\eval_cls_on_detect.py
.\.conda_env\python.exe tools\train_router.py
.\.conda_env\python.exe tools\plot_cls_report.py

# 出图 / 画示意图
.\.conda_env\python.exe tools\plot_results.py
.\.conda_env\python.exe tools\plot_scheme_figs.py
.\.conda_env\python.exe tools\plot_router_flow.py

# 分类器训练（需自行准备数据和输出目录）
.\.conda_env\python.exe roi_classifier\tools\train_roi_cls.py --data data_pipeline\dataset_cls_v2 --out <新目录>
```

- 单张推理：`roi_classifier\tools\infer_roi.py <图片> [--box cx cy w h]`
<<<<<<< HEAD
- 文档生成：`tools\make_report.py`、`tools\fill_cup_form.py` 需要 **python-docx**（系统 Python，不是 `.conda_env`）；输出到 `report/`，该目录已被 `.gitignore` 排除。
=======
- 文档生成：`tools\make_report.py`、`tools\fill_cup_form.py` 需要 **python-docx**（系统 Python，不是 `.conda_env`）。
>>>>>>> cbb63b269c19eeee9795310fe36dae7d9899123c
  `fill_cup_form.py` 依赖 12/7 的旧模板，现模板已改，**运行会报错**，仅作参考。

---

## 5. 关键数字与口径

**边缘模型（YOLOv10n，验证集 360 张 / 838 个 GT 框）**

| 报出阈值 | Recall | FPPI |
|---|---|---|
| 0.01 | 0.9248 | 7.03 |
| 0.05 | 0.8640 | 2.63 |
| 0.18 | 0.7709 | 1.02 |
| 0.30 | 0.7136 | 0.58 |
| 0.50 | 0.5919 | 0.23 |

- `metrics_by_class.csv` 是 conf≥0.30 工作点：crazing 140 GT 只检出 56，Recall 0.400。
- `froc.csv` 是 max-F1 工作点：整体 Recall 0.7135、crazing 0.3643。
- 13.5% 的 GT 在 conf=0.05 时连候选框都没有 → 路由召回天花板 0.864。

**云端复检**
- 人工标注框 val（1524 张）：background 0.9402、crazing 0.9643、总 acc 96.1%。
- 真实检测框（1092 个候选框）：228 TP / 864 FP；纯背景 FP 314（IoU<0.05）、部分重叠 FP 499、高重叠但类别错 51。
- 纯背景驳回率 0.376（argmax）/ 0.535（p_bg>0.10）；真缺陷保留 0.9825；p_bg 区分 TP/FP 的 AUC≈0.685。

**路由**
- 离线 289 张有候选框的图（1092 框 / 708 GT）：AUC 0.7452；k=2 学习路由 0.7486 vs 置信度降序 0.7302（+1.84 个百分点）。
- 完整 360 张基线：k=2 随机 0.7284 / conf 升序 0.6814 / conf 降序 0.7685 / oracle 0.8532。**置信度升序还不如随机**。
- 路由评估仍隐含“云端能完美确认 TP”的 oracle 假设，**不是端到端实测**。

---

## 6. 硬约束

1. 所有脚本从**项目根目录**运行；`neu_det.yaml` 按相对路径引用 `images/`。
2. 训练/验证按**图**划分，不得按框划分。
3. 路由特征只用**决策前可得**信息（置信度、类别、框几何、同图统计），禁用云端输出 / GT。
4. 评价只报 **Recall + FPPI**（FROC），不报总准确率。
5. **不能把含缺陷的偏移框标成 background**；困难负样本只能取“纯背景 FP”，且只能用 train 集挖。
6. 统一裁剪函数 `crop_by_box`（`data_pipeline/crop_utils.py` 与 `roi_classifier/tools/crop_utils.py` 同源）；训练与推理必须用同一版。

---

## 7. Git 约定

<<<<<<< HEAD
**进 Git**：`tools/`、`data_pipeline/*.py`、`roi_classifier/`（不含权重）、`docs/`、`results/*.csv`、`figures/`、`labels/`、`test_images/`、`neu_det.yaml`、`app.py`、`README.md`。

**不进 Git（`.gitignore`）**：`.conda_env/`、`*.pt / *.pth / *.onnx`、`images/`、`**/dataset_cls_v2/`、`archive/dataset_cls_v1/`、`runs/`、`results/cache/`、`cache*.json`、`*.log`、`*.bak`、`*.orig`、`__pycache__/`、`新建文件夹/`、`report/`（挑战杯材料）。
=======
**进 Git**：`tools/`、`data_pipeline/*.py`、`roi_classifier/`（不含权重）、`docs/`、`results/*.csv`、`figures/`、`report/`、`labels/`、`test_images/`、`neu_det.yaml`、`app.py`、`README.md`。

**不进 Git（`.gitignore`）**：`.conda_env/`、`*.pt / *.pth / *.onnx`、`images/`、`**/dataset_cls_v2/`、`archive/dataset_cls_v1/`、`runs/`、`results/cache/`、`cache*.json`、`*.log`、`*.bak`、`*.orig`、`__pycache__/`、`新建文件夹/`。
>>>>>>> cbb63b269c19eeee9795310fe36dae7d9899123c

大文件走网盘；脚本跑出的 CSV / 图 / 文档可以直接提交。

---

## 8. 归档说明

- `archive/dataset_cls_v1/`：旧版分类数据集（6570 张，**硬拉伸**、BG=2、expand=1.0）—— **已被 `data_pipeline/dataset_cls_v2/` 取代**。
- `archive/backups/`：`build_dataset.py` / `crop_utils.py` / `roi_qc.py` 修改前备份（`.orig`）。
- `other/`：v1 早期探索（已弃用）；`新建文件夹/`：9–10 月旧 DQN 路由实验（仅参考）。
<<<<<<< HEAD
- 挑战杯材料（作品封面、研制报告、申报书、汇总表、查重报告）只保存在本机，不进 Git。
=======
- `report/final_submission/`：2026-12-09 提交的挑战杯最终材料快照（作品封面、研制报告、申报书、汇总表、查重报告）；`report/挑战杯_研制报告.docx` 是脚本可再生版本。
>>>>>>> cbb63b269c19eeee9795310fe36dae7d9899123c
