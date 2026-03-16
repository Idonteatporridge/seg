# 基于 U-Net 和 YOLOv8 的医疗图像分割项目


*（建议替换为本项目“探头”和“胆管”分割的示例图片）*

本项目是一个集成了 U-Net 和 YOLOv8-seg 模型的医疗图像分割解决方案，主要用于识别和分割医学影像中的“探头”和“胆管”区域。项目不仅包含了完整的训练和预测流程，还提供了一系列数据处理和可视化工具，并最终通过一个 Streamlit Web 应用提供交互式预测功能。
## 项目结构

```
├── unet/                 # U-Net 模型定义
│   ├── utils/            # U-Net 工具函数
│   ├── __init__.py
│   ├── evaluate.py       # U-Net 评估脚本
│   ├── predict_unet.py   # U-Net 预测脚本
│   ├── test.py           # U-Net 测试脚本
│   ├── train.py          # U-Net 训练脚本
│   ├── unet_model.py     # U-Net 模型定义
│   ├── unet_parts.py     # U-Net 模型组件
│   └── yolo_dice.py      # Dice 评分工具
├── yoloseg/
│   ├── custom_yolo/      # 自定义 YOLO 实现
│   │   ├── ultralytics/  # Ultralytics YOLO 库
│   │   ├── analyze_results.py      # 结果分析脚本
│   │   ├── comprehensive_experiment.py  # 综合实验脚本
│   │   └── train_custom_gpu.py     # 自定义 GPU 训练脚本
│   ├── app.py            # Streamlit 应用
│   ├── app_predict_S.py  # 简化版预测应用
│   └── config.yml        # 配置文件
├── .gitignore            # Git 忽略文件
├── Dockerfile            # Docker 配置文件
├── LICENSE               # 许可证文件
├── README.md             # 项目说明文档
├── convert_json_to_mask.py    # JSON 转掩码脚本
├── convert_to_yolo.py         # 标注格式转换脚本
├── convert_yolo_to_mask.py    # YOLO 转掩码脚本
├── evaluate_all_models.py     # 模型评估脚本
├── hubconf.py                 # 模型 hub 配置
├── mask_stats_to_json.py      # 掩码统计转 JSON 脚本
├── rename_files.py            # 文件重命名脚本
├── vis.py                     # 可视化工具
├── visualize_sam_on_image.py  # SAM 标注可视化脚本
└── visualize_yolo_on_image.py # YOLO 标注可视化脚本
```
## 主要功能

- **双模型支持**: 同时集成了 U-Net 和 YOLOv8-seg 两种分割模型。
- **训练与预测**: 提供针对 U-Net (`unet/train.py`, `unet/predict_unet.py`) 和 YOLOv8 (`yoloseg/custom_yolo/train_custom_gpu.py`) 的训练和预测脚本。
- **数据处理**: 包含多种数据格式转换脚本，如 `convert_to_yolo.py`（将 SAM/LabelMe 标注转换为 YOLO 格式）、`convert_json_to_mask.py` 和 `convert_yolo_to_mask.py`。
- **结果可视化**: 支持将 SAM 和 YOLO 格式的标注可视化叠加在原图上 (`visualize_sam_on_image.py`, `visualize_yolo_on_image.py`)。
- **交互式 Web 应用**: 提供基于 Streamlit 的图形化界面 (`yoloseg/app.py`, `yoloseg/app_predict_S.py`)，用户可以方便地上传单张图片或整个文件夹进行实时预测，并查看分割面积。
- **综合实验**: 提供 `yoloseg/custom_yolo/comprehensive_experiment.py` 脚本用于进行综合实验和模型比较。

## 环境准备

1.  **安装依赖**: 确保您的环境中已安装 Python 3.6+ 和 PyTorch。然后通过以下命令安装所需库：
    ```bash
    pip install -r requirements.txt
    pip install streamlit
    ```

## 使用说明

### 1. 数据准备

- **YOLOv8 训练数据**: 请将图像和标注文件整理成 YOLOv8 需要的格式。
- **数据集配置**: 根据实际数据路径和类别信息配置相应的数据集文件。

### 2. 训练模型

- **训练 U-Net 模型**:
    ```bash
    python unet/train.py
    ```

- **训练 YOLOv8 模型**:
    ```bash
    python yoloseg/custom_yolo/train_custom_gpu.py
    ```

### 3. 使用 Streamlit 应用进行预测

这是本项目最便捷的交互方式。首先，请确保 `yoloseg/app.py` 中加载的模型路径正确，然后运行以下命令启动 Web 应用：

```bash
# 进入 yoloseg 目录
cd yoloseg

# 启动应用
streamlit run app.py
```

### 4. 运行综合实验

使用 `comprehensive_experiment.py` 脚本进行模型性能比较和实验：

```bash
python yoloseg/custom_yolo/comprehensive_experiment.py
```

## 自定义模型

项目包含了自定义的 YOLOv8 模型实现，位于 `yoloseg/custom_yolo/` 目录下。您可以根据需要修改模型配置和训练参数，以适应特定的分割任务。

## 注意事项

- 训练过程中的权重和日志将保存在 `yoloseg/runs/segment/` 目录下。
- 请确保 `.gitignore` 文件正确配置，以避免将大的权重文件和训练数据提交到版本控制系统。
- 对于大规模数据集，建议使用 GPU 进行训练以提高效率。
