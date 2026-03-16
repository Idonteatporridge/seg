import sys
import os

# 将本地 clone 的 ultralytics 源码路径添加到 sys.path 的最前面
# 确保优先使用本地源码而不是 pip 安装的包
local_ultralytics_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ultralytics')
local_ultralytics_path = os.path.abspath(local_ultralytics_path)

if local_ultralytics_path not in sys.path:
    sys.path.insert(0, local_ultralytics_path)

import ultralytics
import logging
import torch

# 验证是否成功加载了本地包
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logging.info(f"Ultralytics path: {os.path.dirname(ultralytics.__file__)}")

if not os.path.abspath(ultralytics.__file__).startswith(local_ultralytics_path):
    raise ImportError(f"错误：未能使用本地 Ultralytics 源码！当前加载路径为: {ultralytics.__file__}，预期路径前缀为: {local_ultralytics_path}。\n请检查目录结构是否包含 ultralytics/ultralytics/__init__.py")

from ultralytics import YOLO

# ==============================================================================
# 用户配置区域 (User Configuration) - 请在此处统一修改路径和参数
# ==============================================================================
# 脚本所在目录 (自动获取)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录 (假设在上一级，如果不是请修改)
# 如果你的目录结构不同，请直接修改为绝对路径，例如: PROJECT_ROOT = 'D:/桌面/unet/yoloseg'
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# 1. 模型架构文件路径
MODEL_YAML_PATH = os.path.join(CURRENT_DIR, 'yolov8-seg-cbam.yaml')

# 2. 预训练权重路径
PRETRAINED_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, 'yolov8m-seg.pt')

# 3. 数据集配置文件路径
DATA_YAML_PATH = os.path.join(PROJECT_ROOT, 'datasets.yaml')

# 4. 训练结果保存目录
SAVE_DIR = os.path.join(PROJECT_ROOT, 'runs/segment')

# 5. 训练参数
TRAIN_EPOCHS = 400
TRAIN_IMG_SIZE = 512 # 增加分辨率以提升细小物体检测
TRAIN_BATCH_SIZE = 4
TRAIN_WORKERS = 8
TRAIN_NAME = 'train_custom_cbam_0204'
TRAIN_DEVICE = None # None 自动选择, '0' 使用 GPU, 'cpu' 使用 CPU
# ==============================================================================

def train_custom_yolo(
    yaml_path=MODEL_YAML_PATH,
    pretrained_weights=PRETRAINED_WEIGHTS_PATH,
    data_yaml=DATA_YAML_PATH, 
    epochs=TRAIN_EPOCHS, 
    img_size=TRAIN_IMG_SIZE, 
    batch_size=TRAIN_BATCH_SIZE, 
    project_dir=SAVE_DIR,
    name=TRAIN_NAME,
    device=TRAIN_DEVICE
):
    # 自动选择设备
    if device is None:
        if torch.cuda.is_available():
            device = '0'
            logging.info('Using CUDA GPU for training')
        else:
            device = 'cpu'
            logging.info('Using CPU for training')

    # 1. 加载模型架构
    # 注意：这里我们使用 yaml 文件来初始化模型，这意味着模型的结构由 yaml 定义
    # 这一步会随机初始化模型权重
    logging.info(f"Loading model architecture from {yaml_path}...")
    
    # 我们已经在 yaml 文件中指定了 depth_multiple 和 width_multiple，并移除了 scales 字典
    # 这样 YOLO 会直接构建 Medium 规模的模型，不会因为缺少 scale 参数而回退到 Nano
    model = YOLO(yaml_path, task='segment') 
    # 2. 加载预训练权重 (可选但推荐)
    # 如果你修改了架构，可能无法完全加载权重，load() 会自动处理匹配的层
    if os.path.exists(pretrained_weights):
        logging.info(f"Loading pretrained weights from {pretrained_weights}...")
        try:
            model.load(pretrained_weights)
        except Exception as e:
            logging.warning(f"Partial weight loading: {e}")
    else:
        logging.info("No pretrained weights found, training from scratch (random initialization).")

    # 3. 训练
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        patience=200,
        augment=True,
        mosaic=0.8,
        mixup=0.2,
        copy_paste=0.3,
        hsv_h=0.04, hsv_s=0.9, hsv_v=0.7,
        degrees=25.0,
        translate=0.4, shear=5.0,
        lr0=0.0003,
        cls=2.0,
        optimizer='AdamW',
        cos_lr=True,
        amp=True,
        workers=TRAIN_WORKERS, # 使用配置的线程数
        fraction=1.0,
        project=project_dir, # 使用传入的项目目录
        name=name,
        exist_ok=True
    )
    
    logging.info(f"Training completed. Best model saved to {results.save_dir}/weights/best.pt")
    return results

if __name__ == '__main__':
    logging.info(f"Project Root: {PROJECT_ROOT}")
    logging.info(f"Model YAML: {MODEL_YAML_PATH}")
    
    # 检查必要文件是否存在
    if not os.path.exists(MODEL_YAML_PATH):
        raise FileNotFoundError(f"找不到模型配置文件: {MODEL_YAML_PATH}")
    if not os.path.exists(DATA_YAML_PATH):
        raise FileNotFoundError(f"找不到数据集配置文件: {DATA_YAML_PATH}")
        
    train_custom_yolo()
