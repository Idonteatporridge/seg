# 基于 U-Net 和 YOLOv8 的医疗图像分割项目


*（建议替换为本项目“探头”和“胆管”分割的示例图片）*

本项目是一个集成了 U-Net 和 YOLOv8-seg 模型的医疗图像分割解决方案，主要用于识别和分割医学影像中的“探头”和“胆管”区域。项目不仅包含了完整的训练和预测流程，还提供了一系列数据处理和可视化工具，并最终通过一个 Streamlit Web 应用提供交互式预测功能。
## 项目结构

```
├── unet/                 # U-Net 模型定义
├── yoloseg/
│   ├── app.py            # Streamlit 应用
│   ├── train_yolo_gpu_4g.py # YOLOv8 训练脚本
│   ├── predict_yolo_n.py # YOLOv8 预测脚本
│   ├── datasets.yaml     # 数据集配置文件
│   └── yolo_data/        # YOLOv8 数据存放目录
├── utils/                # 数据加载等工具函数
├── convert_to_yolo.py    # 标注格式转换脚本
├── visualize_sam_on_image.py # SAM 标注可视化脚本
└── requirements.txt      # 依赖列表
```
## 主要功能

- **双模型支持**: 同时集成了 U-Net 和 YOLOv8-seg 两种分割模型。
- **训练与预测**: 提供针对 U-Net 和 YOLOv8 的训练 (`train.py`, `yoloseg/train_yolo_gpu_4g.py`) 和预测 (`predict.py`, `yoloseg/predict_yolo_n.py`) 脚本。
- **数据处理**: 包含将 SAM/LabelMe 标注（JSON 格式）转换为 YOLOv8 所需的 TXT 格式的脚本 (`convert_to_yolo.py`)。
- **结果可视化**: 支持将 SAM 和 YOLO 格式的标注可视化叠加在原图上 (`visualize_sam_on_image.py`, `visualize_yolo_on_image.py`)。
- **交互式 Web 应用**: 提供一个基于 Streamlit 的图形化界面 (`yoloseg/app.py`)，用户可以方便地上传单张图片或整个文件夹进行实时预测，并查看分割面积。

## 环境准备

1.  **安装依赖**: 确保您的环境中已安装 Python 3.6+ 和 PyTorch。然后通过以下命令安装所需库：
    ```bash
    pip install -r requirements.txt
    pip install streamlit
    ```

## 使用说明

### 1. 数据准备

- **YOLOv8 训练数据**: 请将图像和标注文件整理成 YOLOv8 需要的格式。项目中的 `yoloseg/yolo_data` 目录展示了一个示例结构。
- **数据集配置文件**: 修改 `yoloseg/datasets.yaml` 文件，正确配置训练集、验证集的路径以及类别信息。

### 2. 训练 YOLOv8 模型

- 通过运行以下脚本来训练 YOLOv8 分割模型。训练过程中的权重和日志将保存在 `yoloseg/runs/segment/` 目录下。
    ```bash
    python yoloseg/train_yolo_gpu_4g.py
    ```

### 3. 使用 Streamlit 应用进行预测

这是本项目最便捷的交互方式。首先，请确保 `yoloseg/app.py` 中加载的模型路径正确，然后运行以下命令启动 Web 应用：

```bash
# 进入 yoloseg 目录
cd yoloseg

# 启动应用
streamlit run app.py
```
