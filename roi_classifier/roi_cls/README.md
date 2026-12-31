# ResNet-18 云端候选框分类器

本次正式训练使用交接的 dataset_cls_v2 和交接文档第 5.4 节示例参数。输入为按照指定规则裁好的钢板 RGB 小图，输出六类缺陷与背景的判断。

## 与服务对接

类别顺序取自 ImageFolder 的目录排序：0 background，1 crazing，2 inclusion，3 patches，4 pitted_surface，5 rolled-in_scale，6 scratches。接口返回类别名称，并按这个顺序给出七个概率。

原图使用 PIL RGB。OpenCV 读入的 BGR 原图应先转换为 RGB。框使用 YOLO 归一化的中心点与宽高 (cx, cy, w, h)。随附的 tools/crop_utils.py 原样来自交接文件。推理脚本调用 crop_by_box，expand=1.15，长边缩放至 224，短边居中填充 RGB (114,114,114)；已经裁好的 224×224 RGB 小图可直接输入。

ONNX 的 input 接收 float32 [N,3,224,224]，RGB，像素除以 255，再逐通道减 [0.485,0.456,0.406] 并除以 [0.229,0.224,0.225]。logits 输出形状为 [N,7]。tools/infer_roi.py 做一次 softmax，返回 pred、prob 和 probs。best.pt 是 torchvision ResNet-18 七分类的 state_dict。

在包含 tools 和 roi_cls 的目录中运行，推理示例依赖 NumPy、Pillow 和 ONNX Runtime。

```powershell
python tools/infer_roi.py "钢板原图.jpg" --box 0.635 0.2225 0.67 0.245
python tools/infer_roi.py "已裁好的小图.jpg"
```

## 本次训练

使用图片目录实际存在的 6001 张训练图和 1524 张验证图。对应 1440 张训练原图和 360 张验证原图，两组原图名称交集为零。

按交接示例从 ImageNet-1K V1 预训练权重初始化，全网络训练 25 轮，batch size 32，训练和验证 DataLoader 均为 4 个 worker，开启 pin_memory。标准 float32 训练、普通交叉熵、AdamW，主干和分类头学习率分别为 1e-4 和 1e-3，weight decay 1e-4，CosineAnnealingLR 的 T_max 为 25。使用 torchvision 原示例的随机水平翻转、RandomRotation(5)、ColorJitter(brightness=0.2, contrast=0.2) 和 ImageNet 归一化。没有额外设定随机种子。选权重沿用示例，以验证分类准确率严格升高时保存；项目验收另按背景和龟裂纹两类召回率判定。

可运行脚本仅适配本机数据、输出路径和 Windows 多进程入口，修复示例中 best_acc 首次赋值前被读取的笔误，并记录保存权重的轮次。核验 best.pt 与 best.onnx 的脚本见 tools/export_verify.py。

metrics_by_class.csv 为每类 support、recall 和 precision。confusion_matrix.csv 是无表头的 7×7 整数矩阵，行代表人工标签，列代表模型预测，类别顺序见上。验证样本来自人工标注框和按规则采样的背景块，端云系统的整图 Recall、FPPI 需要使用实际路由送出的候选框单独评估。
