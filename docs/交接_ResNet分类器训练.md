# 交接文档：云端 ROI 分类器（ResNet18）训练任务

> **交付方**：邓骋军（队长）
> **接收方**：训练负责人
> **日期**：2026-11-23
> **对应任务**：技术方案「三、打算做的事情」第 3 项 —— 云端模型从 YOLO 改为 ResNet 分类器

---

## 0. 一句话说清楚你要做什么

> **拿 7528 张 224×224 的小图，训一个 7 类分类器，让它能判断"边缘上报的这个框，到底是真缺陷、还是误报"。**

---

## 1. 你拿到的东西

| # | 文件/目录 | 大小 | 说明 |
|---|---|---|---|
| 1 | `dataset_cls_v2/` | **45.9 MB / 7528 张** | 训练数据（图片按类别分好文件夹） |
| 2 | `crop_utils.py` | 6 KB | **推理端必须用的裁剪函数** |
| 3 | 本文档 | — | 要求与验收标准 |

**只需要这三样，不用拿整个项目**（项目里有 1.2 GB 的 conda 环境，别拷）。

---

## 2. 为什么要做这件事（答辩会问，先想清楚）

系统的架构是「**边缘先筛、云端再判**」：

```
钢板图 → 边缘 YOLOv10n 给框 → 路由决定送不送云 → 云端判断"这框是不是真缺陷"
```

**问题在于**：边缘模型召回只有 0.592——每 10 个缺陷漏 4 个。补救办法是**把边缘阈值压低，让它"宁可多报"**（召回提到 0.865），但代价是**每张图平均多 2.6 个虚警**。

**云端分类器的任务，就是把那 2.6 个虚警驳回。**

| | 边缘（YOLOv10n） | 云端（你要训的 ResNet18） |
|---|---|---|
| 任务 | 找位置 + 粗判类别 | **只看一块，判它是不是缺陷** |
| 输入 | 整图 640×640 | 小图 224×224 |
| 职责 | **别漏** | **别乱报** |

**这就是为什么不用检测器、而用一个分类器**：检测器要同时兼顾"找位置"和"判类别"，两样都不精；分类器只干"判类别"一件事，反而更准。

---

## 3. 数据说明

### 3.1 目录结构（`ImageFolder` 直接可读）

```
dataset_cls_v2/
├── train/                  ← 5998 张
│   ├── background/
│   ├── crazing/
│   ├── inclusion/
│   ├── patches/
│   ├── pitted_surface/
│   ├── rolled-in_scale/
│   └── scratches/
├── val/                    ← 1530 张（同样的 7 个文件夹）
├── classes.txt             ← 类别名（⚠️ 仅供人读，见第 4 节）
├── stats.json              ← 数据规模统计
└── manifest.csv            ← 每个样本的来源图与框坐标（溯源用，不用读）
```

### 3.2 规模

| 类别 | train | val | 说明 |
|---|---|---|---|
| background 背景 | 2650 | ~690 | **负样本**：从缺陷框以外的区域裁的 |
| crazing 裂纹 | 549 | 140 | 正样本 |
| inclusion 夹杂 | 792 | 219 | 正样本 |
| patches 斑块 | 732 | 149 | 正样本 |
| pitted_surface 麻点 | 356 | 76 | 正样本 |
| rolled-in_scale 氧化皮 | 496 | 132 | 正样本 |
| scratches 划痕 | 426 | 122 | 正样本 |
| **合计** | **5998** | **1530** | 背景占 44%，正负接近平衡 |

### 3.3 数据是怎么来的

- **正样本**：把原始数据集里每个**人工标注框**裁下来，按类别存文件夹；
- **负样本**：从同一张图**缺陷框以外**的空白区随机裁，要求与**本图所有 GT 框零重叠**（已逐条校验，最大 IoU = 0.00000000）；
- **裁剪方式**：保持长宽比 + 补灰边（letterbox，灰色 114），**不是直接拉伸**；
- **划分**：按**原图**划分，train 1440 图 / val 360 图，**两边交集为 0，无数据泄露**（已验证）。

### 3.4 已经做过的质量验收（你不用重做）

| 检查项 | 结果 |
|---|---|
| train/val 原图重叠 | **0** ✅ |
| 背景块与 GT 框重叠 | **最大 IoU = 0.0** ✅ |
| 缺陷样本数 vs GT 总数 | **4189 = 4189**，每框恰好一个 ✅ |
| 图像尺寸/模式 | 全部 **224×224 RGB** ✅ |
| 纯白/过曝块 | 已删 8 个，剩 3 个（占 0.04%，可不处理） |

---

## 4. 三条铁律（违反必翻车）

### 铁律一：类别顺序以 `ds.classes` 为准，不要用 `classes.txt`

`ImageFolder` 按**文件夹名的字母序**排，实际顺序是：

| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| 类别 | **background** | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |

**注意 `background` 排第 0，而 `classes.txt` 里它排第 7 行——两套顺序不一样。**

**训练脚本里必须写死断言：**

```python
EXPECT = ['background','crazing','inclusion','patches',
          'pitted_surface','rolled-in_scale','scratches']
assert ds.classes == EXPECT, f"类别顺序不符: {ds.classes}"
```

**这个错是"静默错"**：模型照样训练、损失照样下降、准确率照样好看，**但每一类的预测都错位一格**。

### 铁律二：推理时的裁剪必须调 `crop_by_box()`

这套数据是用 `crop_utils.crop_by_box()` 裁的，**保持长宽比 + 补灰边**。

如果你推理时自己写：

```python
img.crop(box).resize((224,224))     # ❌ 硬拉伸，crazing 的 1.8:1 框会被压扁 45%
```

那训练集和推理输入**分布不一致**，模型在真实场景直接掉点。

**正确写法（和训练完全一致）：**

```python
from crop_utils import crop_by_box
roi = crop_by_box(image, (cx, cy, w, h), out_size=224, expand=1.15)
```

> `expand=1.15` 表示框外扩 15%，训练数据就是这么裁的。**不要改这个数。**

### 铁律三：验收只看两个召回，不许报总准确率

背景样本占 44%，**一个"全判背景"的傻模型，总准确率就有 44%**。

**所以总准确率会骗人。** 只看：

- `background` 类的召回 ≥ **0.85**
- `crazing` 类的召回 ≥ **0.75**

---

## 5. 训练要求

### 5.1 模型

- **ResNet18**（torchvision 自带，ImageNet 预训练权重）
- 最后一层 `fc` 换成 **7 类**
- 参数量 11.7 M，CPU 单张约 10 ms

```python
from torchvision import models
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 7)
```

### 5.2 预处理（必须与推理一致）

```python
transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])   # ImageNet 标准
```

**图像已经是 224×224 RGB，不需要再 Resize 或 CenterCrop。**

⚠️ **不要用 `RandomResizedCrop`**——它会把灰边裁掉重新缩放，破坏尺度的统一性。

### 5.3 超参建议

| 项 | 建议值 | 说明 |
|---|---|---|
| optimizer | AdamW | |
| lr（backbone） | 1e-4 | 预训练层，小学习率 |
| lr（fc） | 1e-3 | 新加的分类头，大学习率 |
| weight_decay | 1e-4 | |
| batch size | 32 | 显存不够就 16 |
| epochs | 20–30 | 看 val 损失，不降就停 |
| 增强 | 水平翻转 + 轻微旋转(5°) + 亮度对比度抖动 | **不要用 RandomResizedCrop** |

**数据增强不要开太猛**——这是工业质检，缺陷的**方向/尺度是真实的物理特征**，过度翻转旋转会破坏语义。

### 5.4 完整训练脚本（可直接保存为 `train_roi_cls.py` 运行）

```python
# -*- coding: utf-8 -*-
"""云端 ROI 分类器训练：ResNet18 / 7 类"""
import csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

DATA = r"D:\Projects\defect-edge-cloud\data_pipeline\dataset_cls_v2"
OUT  = r"D:\Projects\defect-edge-cloud\roi_cls"
EPOCHS, BS = 25, 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EXPECT = ['background','crazing','inclusion','patches',
          'pitted_surface','rolled-in_scale','scratches']

train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
val_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

tr = datasets.ImageFolder(os.path.join(DATA,"train"), transform=train_tf)
va = datasets.ImageFolder(os.path.join(DATA,"val"),   transform=val_tf)

# ===== 铁律一：类别断言 =====
assert tr.classes == EXPECT, f"类别顺序不符: {tr.classes}"
assert va.classes == tr.classes
print("类别映射:", dict(enumerate(tr.classes)))

tr_ld = DataLoader(tr, batch_size=BS, shuffle=True,  num_workers=4, pin_memory=True)
va_ld = DataLoader(va, batch_size=BS, shuffle=False, num_workers=4, pin_memory=True)

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, len(EXPECT))
model = model.to(DEVICE)

opt = torch.optim.AdamW([
    {"params":[p for n,p in model.named_parameters() if not n.startswith("fc")], "lr":1e-4},
    {"params":model.fc.parameters(), "lr":1e-3},
], weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
crit  = nn.CrossEntropyLoss()

best_acc, os.makedirs(OUT, exist_ok=True)
best_acc = 0.0
for ep in range(1, EPOCHS+1):
    model.train(); t0 = time.time(); tot=cor=0; loss_sum=0
    for x,y in tr_ld:
        x,y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        out = model(x); loss = crit(out,y)
        loss.backward(); opt.step()
        tot += y.size(0); cor += (out.argmax(1)==y).sum().item(); loss_sum += loss.item()*y.size(0)
    sched.step()

    model.eval(); vtot=vcor=0
    with torch.no_grad():
        for x,y in va_ld:
            x,y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            vtot += y.size(0); vcor += (out.argmax(1)==y).sum().item()
    vac = vcor/vtot
    print(f"[{ep:02d}/{EPOCHS}] train_loss={loss_sum/tot:.4f} train_acc={cor/tot:.4f} "
          f"val_acc={vac:.4f} ({time.time()-t0:.0f}s)")
    if vac > best_acc:
        best_acc = vac
        torch.save(model.state_dict(), os.path.join(OUT,"best.pt"))

# ===== 最终评估：混淆矩阵 + 分类别 P/R =====
model.load_state_dict(torch.load(os.path.join(OUT,"best.pt"), map_location=DEVICE))
model.eval()
cm = np.zeros((len(EXPECT), len(EXPECT)), dtype=int)
with torch.no_grad():
    for x,y in va_ld:
        p = model(x.to(DEVICE)).argmax(1).cpu().numpy()
        for t,pr in zip(y.numpy(), p): cm[t,pr] += 1

rows = []
print("\n类别             support  recall  precision")
for i,c in enumerate(EXPECT):
    tp = cm[i,i]; sup = cm[i].sum(); pred = cm[:,i].sum()
    rec = tp/sup if sup else 0; pre = tp/pred if pred else 0
    print(f"{c:<16} {sup:>7} {rec:>7.3f} {pre:>10.3f}")
    rows.append({"class":c,"support":int(sup),"recall":round(rec,4),"precision":round(pre,4)})

with open(os.path.join(OUT,"metrics_by_class.csv"),"w",newline="",encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

np.savetxt(os.path.join(OUT,"confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
print(f"\nbackground 召回 = {rows[0]['recall']:.3f}   （要求 ≥0.85）")
print(f"crazing    召回 = {rows[1]['recall']:.3f}   （要求 ≥0.75）")
print(f"\n已保存: {OUT}\\best.pt / metrics_by_class.csv / confusion_matrix.csv")
```

> 这份脚本**没有画混淆矩阵图**，跑完你先看控制台的两个召回数字，达标再画。

---

## 6. 验收标准

| 指标 | 合格线 | 怎么看 |
|---|---|---|
| **background 召回** | **≥ 0.85** | 上一步脚本最后会打印 |
| **crazing 召回** | **≥ 0.75** | 同上 |
| 其余五类召回 | ≥ 0.85 | 参考 |
| val 总准确率 | 参考，**不作验收** | — |

**如果 background 召回上不去（比如只有 0.6）**：
说明模型倾向于把所有东西都判成缺陷 → **云端筛不掉误报** → 整个设计失效。
**先别急着加 epoch**，来找我，可能是数据或类别不平衡的问题。

---

## 7. 推理接口要求（这部分交给做云端服务的人）

必须提供 **ONNX** 模型 + 一个 10 行能跑的示例。

**接口约定：**

```python
# 输入：一张 224×224 的 ROI 小图（由 crop_by_box 裁出来）
# 输出：7 个概率 + 最高类别名
{
  "pred": "background",      # 类别名字符串，不是 index！
  "prob": 0.95,
  "probs": [0.95, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005]
}
```

**⚠️ 输出必须是类别名字符串，不能是 index。**

原因：检测器用的是 6 类编号（crazing=0…scratches=5），分类器是 7 类编号（background=0…scratches=6），**两套编号天然冲突**，只有用名字才不会错。

**导出 ONNX：**

```python
torch.onnx.export(model, torch.randn(1,3,224,224).to(DEVICE),
                  os.path.join(OUT,"best.onnx"),
                  input_names=["input"], output_names=["logits"],
                  opset_version=12, dynamic_axes={"input":{0:"batch"}})
```

---

## 8. 你要交回什么

| # | 文件 | 验收 |
|---|---|---|
| 1 | `roi_cls/best.onnx` | 与 `best.pt` 推理结果误差 < 1e-3 |
| 2 | `roi_cls/best.pt` | — |
| 3 | `roi_cls/metrics_by_class.csv` | 7 类 P / R |
| 4 | `roi_cls/confusion_matrix.csv` | 7×7 |
| 5 | `roi_cls/README.md` | 写清：7 类顺序、RGB/BGR、归一化参数、输入尺寸、输出是 logits 还是概率、裁剪参数 expand=1.15 |
| 6 | `tools/infer_roi.py` | 10 行能跑：输入图+框，输出类别+概率 |

**README 里那 6 项任何一个没写清，接服务的人就要回来问你，会返工。**

---

## 9. 常见坑（别人踩过的）

| # | 坑 | 后果 |
|---|---|---|
| 1 | 用 `classes.txt` 的顺序建映射 | 偏移一格，**静默全错** |
| 2 | 推理时自己写 `resize((224,224))` | 训练白做 |
| 3 | 用 OpenCV 读图（BGR）但没转 RGB | 精度掉 10 个点，**还查不出来** |
| 4 | 报总准确率当成绩 | 被背景类刷高，掩盖真实问题 |
| 5 | 用 `RandomResizedCrop` 增强 | 破坏 letterbox 的尺度一致性 |
| 6 | 训练/验证用了同一批图 | 指标虚高，一上真实场景就崩（本数据集已按图划分，不会出现） |

---

## 10. 时间安排

| 步 | 内容 | 耗时 |
|---|---|---|
| 1 | 把数据拷到本地，跑通 `ImageFolder` | 10 分钟 |
| 2 | 训练 25 epoch（RTX 5060） | **30–40 分钟** |
| 3 | 看两个召回，达标则导出 ONNX | 20 分钟 |
| 4 | 写 README + 推理示例 | 30 分钟 |

**半天能交。**

---

## 11. 有疑问找谁

- **数据怎么来的、裁剪参数** → 林依凝（B 线）
- **验收标准、接口约定** → 邓骋军（队长）
- **训练跑不起来** → 先看第 9 节的坑，再找人
