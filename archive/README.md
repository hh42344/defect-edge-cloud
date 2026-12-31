# archive（历史归档）

这里放**不再参与当前实验**的材料，仅作历史留档。当前流程请从项目根 `README.md` 开始。

| 路径 | 内容 | 为什么归档 |
|---|---|---|
| `dataset_cls_v1/` | 旧版 7 类分类数据集（train/val + classes/manifest/stats，6570 张） | 硬拉伸裁剪、BG=2、expand=1.0，已被 `data_pipeline/dataset_cls_v2/`（letterbox、BG=3、expand=1.15，7528 张）取代 |
| `backups/` | `build_dataset.py.orig`、`crop_utils.py.orig`、`roi_qc.py.orig` | 修改前备份（修复路径、letterbox、is_blank 之前） |

> `other/`（v1 早期脚本）和 `新建文件夹/`（9–10 月旧 DQN/routing 实验）因 Windows 文件权限无法移动，仍留在项目根目录；它们同样属于历史材料，不要用于当前实验。
> `runs/` 是 Ultralytics 训练输出，不进 Git；`.conda_env/` 为 Python 环境，不进 Git。
