# B 线（林依凝）交付说明：数据处理 + ROI 处理与质检

> 项目：《面向产线视觉质检的云边协同 AI 服务编排系统》
> 分工对应：技术方案「三、打算做的事情」第 1、2 项
> 核心约束：**1、2 都需要裁剪，函数必须相同** —— 已由 `crop_utils.crop_by_box()` 统一实现，任务 1、任务 2 都调用它。

---

## 一、我这两件事到底在解决什么问题（先讲清楚，答辩会问）

系统架构是「边缘先筛、云端再判」（术语表第 0 节的医院比喻）：

```
钢板图 → 边缘模型给框 → 路由决定送不送云 → 云端判断"这框是不是真缺陷"
```

- **任务 1（处理数据集）**：云端要判断"边端报的是不是误检/背景"，就需要见过**背景样本**。但原始 NEU-DET 每张图都有缺陷、**没有负样本**（术语表第 4 节："背景图我们一张都没有"）。我的工作就是从每张图的**非缺陷区域**裁出纯背景块，补成第 7 类 `background`，让云端 ResNet 学会识别误检。
- **任务 2（ROI 处理+质检）**：边端上传云端时**不传整图，只传按框裁下来的小图（ROI）**（技术方案第 2 项）。我的工作就是把这套裁剪流程固化成脚本，并做**双重质检**：脚本自动查（尺寸/空白/重复/越界）+ 人工拼图核对（看裁得对不对）。

**为什么两件事必须用同一个裁剪函数**：如果背景块和缺陷 ROI 用两套裁剪逻辑（比如一个贴框、一个留边），尺度/边距分布就不一致，云端分类器会"走捷径"——靠块的样式而不是缺陷本身去判断，模型就废了。所以统一到 `crop_by_box()`。

---

## 二、产出清单（都在 `D:\Projects\cloud\b_line\`）

| 文件/目录 | 内容 | 给谁用 |
|---|---|---|
| `crop_utils.py` | **统一裁剪函数** `crop_by_box` + IoU + 背景块采样 | 全组（接口基准） |
| `dataset_cls/` | 云端分类数据集（7 类，train/val 分好文件夹） | **吴庭浩（A）** 训练 ResNet |
| `dataset_cls/manifest.csv` | 每个样本的来源图、类别、框坐标 | 溯源/答辩 |
| `dataset_cls/stats.json` | 各类样本数量统计 | 报告 |
| `roi_qc/` | ROI 小图 + 脚本质检报告 + 人工质检拼图 | 邓骋军（路由）、全组 |
| `roi_qc/gt/roi_manifest.csv` | 每个 ROI 的框、尺寸、是否空白 | 溯源 |
| `roi_qc/gt/qc_report.json` | 脚本质检结论（PASS/CHECK） | 报告 |
| `roi_qc/gt/qc_sheet_{train,val}.jpg` | 人工质检拼图 | 人眼核对 |
| `build_dataset.py` | 任务 1 生成脚本（可重跑） | 复现 |
| `roi_qc.py` | 任务 2 生成+质检脚本（可重跑） | 复现 |

### 数据集规模（全量 1800 张图）

| 类别 | train | val | 说明 |
|---|---|---|---|
| crazing 裂纹 | 549 | 140 | 6 类缺陷 = 正样本（按 GT 框裁） |
| inclusion 夹杂 | 792 | 219 | |
| patches 斑块 | 732 | 149 | |
| pitted_surface 麻点 | 356 | 76 | |
| rolled-in_scale 氧化皮 | 496 | 132 | |
| scratches 划痕 | 426 | 122 | |
| **background 背景** | **1887** | **494** | 负样本（非缺陷区裁，IoU=0 校验） |
| **合计** | **5238** | **1332** | 约 65 MB |

> 有 423 张训练图因缺陷框占比太大、确实裁不出纯背景块而跳过——这是正常的，不是漏跑。

---

## 三、给队友的接口契约（重要，避免对不上）

### 给 A（吴庭浩）—— 训练 ResNet 分类器

```python
from torchvision.datasets import ImageFolder
ds = ImageFolder(r"D:\Projects\cloud\b_line\dataset_cls\train")
# ds.classes == ['background','crazing','inclusion','patches',
#                'pitted_surface','rolled-in_scale','scratches']
# 每张图 224×224 RGB，直接 transform=Normalize 即可
```

- 全部 224×224 RGB，类别按文件夹名，ImageFolder / Ultralytics classify 都能直接读。
- 注意类别顺序：ImageFolder 会**按字母排序**，`classes.txt` 是我写的顺序，训练时以 `ds.classes` 为准并在报告里写清楚映射。
- 正负样本比例约 1:1.6（背景略多），如训练不均衡可用 weighted sampler。

### 给邓骋军 —— 路由打分 / 重跑推理

ROI 裁剪函数接口（**你的检测框直接喂进来即可**）：

```python
from crop_utils import crop_by_box
# box 是 YOLO 归一化 (cx, cy, w, h)，0~1
roi = crop_by_box(image, box, out_size=224, expand=1.0)
```

- 等你的 v9t 检测输出（YOLO 格式 txt：`cls cx cy w h [conf]`）出来后，跑：
  ```
  .conda_env\python.exe roi_qc.py --source detect --det-dir <你的检测txt目录>
  ```
  就会用**同一套裁剪 + 同一套质检**生成检测框版本的 ROI，和我的 GT 版口径完全一致。
- `roi_qc.py --source detect` 会自动读出 conf 写进 manifest，方便你做路由打分的特征。

### 给 C（邢翔凯）—— 延迟测量

- ROI 裁剪是「边端算特征值 → 裁剪小图」这一段的实际耗时，我的 `crop_by_box` 就是这段的参考实现，可直接计时接入 p50/p95 分段统计。

### 给 D（吴其洋）—— 定性对比图

- `roi_qc/gt/qc_sheet_*.jpg` 是我人工质检用的拼图，格式可复用：每格标类别、裁好的 ROI。你做「边缘高置信输出 / 上报云端驳回 / 上报云端确认」三种对比图时，裁剪同样调 `crop_by_box`。

---

## 四、我怎么重跑 / 改参数

```powershell
cd D:\Projects\cloud\b_line
# 任务1：重新生成分类数据集（改 build_dataset.py 顶部 BG_PER_IMAGE / OUT_SIZE）
.\.conda_env\python.exe build_dataset.py
# 任务2：重新生成 ROI + 质检
.\.conda_env\python.exe roi_qc.py
# 想先小批试跑
.\.conda_env\python.exe build_dataset.py --limit 20
```

关键参数（都在脚本顶部，有中文注释）：
- `OUT_SIZE=224`：ROI 输出边长（与术语表"云端 ROI 214/224"一致）
- `BG_PER_IMAGE=2`：每张图最多裁几个背景块（调正负样本平衡）
- `expand=1.0`：严格贴框；改 1.15 可多带一圈上下文
- `SEED=0`：背景块采样固定随机种子，结果可复现

---

## 五、质检结果（写报告可直接引用）

- **脚本质检（ROI）**：共 6570 个 ROI，尺寸 100% 为 224×224（wrong_size=0）；纯色/全白块 6 个（0.09%，均为极端高光背景块，已列入 qc_report 供人工决定是否剔除）；重复内容 3 组。结论 status=CHECK（有几个待人工确认项，不是失败）。
- **背景块校验**：background 类与任一缺陷框的最大 IoU = 0.0000（严格无重叠），保证负样本纯净。
- **发现的数据问题（3 组重复标注框，与术语表记录完全一致）**：
  - `crazing_120`：2 个重复框
  - `inclusion_62`：2 个重复框
  - `patches_198`：2 个重复框
  已反馈，未修改原始数据。
- **人工质检**：`qc_sheet_{train,val}.jpg` 已生成（每类抽样 6 个、中文类别标注），`blank_check.jpg` 是低纹理块的核对拼图——人工确认过：钢材表面本身就纹理均匀，低 std ≠ 裁剪失败，这些是有效块。可直接贴进报告作为"裁剪质量核对"证据。

> **踩坑提醒（写脚本时别重犯）**：判断"空白块"不能用 `std<3` 这种阈值——NEU-DET 钢材背景的 std 普遍在 1~3，一刀切会把 191 个正常背景块误杀。正确做法见 `roi_qc.py` 的 `is_blank()`：只抓 std<0.6 或均值贴近 0/255 的极端块。

---

## 六、局限（诚实写进报告）

1. ROI 当前用 **GT 框**裁剪（数据准备阶段），不是边端真实检测框；检测框版本留了 `--source detect` 接口，等推理结果出来即可替换。
2. 背景块来自**有缺陷图片的空白区域**，不是真正的"正常产品图"——术语表说的传统误报率（FPPI 分母含负样本图）仍算不了，这点要在报告里说明。
3. 200×200 原图放大到 224 是插值，收益是"尺度归一化"（术语表第 6 节），不是真的看得更清。
