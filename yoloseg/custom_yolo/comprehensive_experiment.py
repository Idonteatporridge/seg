import sys
import os

# 将本地 clone 的 ultralytics 源码路径添加到 sys.path 的最前面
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
    raise ImportError(f"错误：未能使用本地 Ultralytics 源码！当前加载路径为：{ultralytics.__file__}，预期路径前缀为：{local_ultralytics_path}")

from ultralytics import YOLO

# ==============================================================================
# 用户配置区域 (User Configuration)
# ==============================================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# 基础路径配置
DATA_YAML_PATH = os.path.join(PROJECT_ROOT, 'datasets.yaml')
PRETRAINED_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, 'yolov8m-seg.pt')
SAVE_DIR = os.path.join(PROJECT_ROOT, 'runs/segment')

# 模型配置文件路径
MODEL_CONFIGS = {
    'baseline': os.path.join(CURRENT_DIR, 'yolov8-seg.yaml'),
    'cbam': os.path.join(CURRENT_DIR, 'yolov8-seg-cbam.yaml'),
    'coordatt': os.path.join(CURRENT_DIR, 'yolov8-seg-coordatt.yaml'),
    # 可以添加更多注意力机制配置
}

# 训练参数配置
TRAIN_WORKERS = 8

# ==============================================================================
# 实验配置 (Experiment Configuration)
# ==============================================================================

# 实验 1: 注意力机制消融实验
ABLATION_EXPERIMENTS = [
    {
        'name': 'exp_baseline_512',
        'model': 'baseline',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6,
        'description': 'Baseline YOLOv8m-seg'
    },
    {
        'name': 'exp_cbam_512',
        'model': 'cbam',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6,
        'description': 'CBAM attention on backbone'
    },
    {
        'name': 'exp_coordatt_512',
        'model': 'coordatt',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6,
        'description': 'Coordinate attention on backbone'
    },
]

# 实验 2: 输入尺寸对比实验
IMG_SIZE_EXPERIMENTS = [
    {
        'name': 'exp_cbam_320',
        'model': 'cbam',
        'imgsz': 320,
        'epochs': 400,
        'batch': 8,
        'description': 'CBAM with 320 input size'
    },
    {
        'name': 'exp_cbam_416',
        'model': 'cbam',
        'imgsz': 416,
        'epochs': 400,
        'batch': 8,
        'description': 'CBAM with 416 input size'
    },
    {
        'name': 'exp_cbam_640',
        'model': 'cbam',
        'imgsz': 640,
        'epochs': 400,
        'batch': 4,
        'description': 'CBAM with 640 input size'
    },
]

# 实验 3: 数据增强消融实验
AUGMENTATION_EXPERIMENTS = [
    {
        'name': 'exp_no_mosaic',
        'model': 'baseline',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6,
        'mosaic': 0.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'description': 'Without Mosaic, Mixup, CopyPaste'
    },
    {
        'name': 'exp_mosaic_only',
        'model': 'baseline',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6,
        'mosaic': 0.8,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'description': 'Only Mosaic augmentation'
    },
    {
        'name': 'exp_full_aug',
        'model': 'baseline',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6,
        'mosaic': 0.8,
        'mixup': 0.2,
        'copy_paste': 0.3,
        'description': 'Full augmentation (baseline)'
    },
]

def train_custom_yolo(
    model_yaml,
    experiment_name,
    img_size=512,
    epochs=400,
    batch_size=6,
    mosaic=0.8,
    mixup=0.2,
    copy_paste=0.3,
    device=None
):
    """
    训练自定义 YOLO 模型
    
    Args:
        model_yaml: 模型配置文件路径
        experiment_name: 实验名称
        img_size: 输入图像尺寸
        epochs: 训练轮数
        batch_size: 批次大小
        mosaic: Mosaic 增强概率
        mixup: Mixup 增强概率
        copy_paste: CopyPaste 增强概率
        device: 训练设备
    """
    # 自动选择设备
    if device is None:
        if torch.cuda.is_available():
            device = '0'
            logging.info('Using CUDA GPU for training')
        else:
            device = 'cpu'
            logging.info('Using CPU for training')

    # 1. 加载模型架构
    logging.info(f"Loading model architecture from {model_yaml}...")
    model = YOLO(model_yaml, task='segment')
    
    # 2. 加载预训练权重
    if os.path.exists(PRETRAINED_WEIGHTS_PATH):
        logging.info(f"Loading pretrained weights from {PRETRAINED_WEIGHTS_PATH}...")
        try:
            model.load(PRETRAINED_WEIGHTS_PATH)
        except Exception as e:
            logging.warning(f"Partial weight loading: {e}")
    else:
        logging.info("No pretrained weights found, training from scratch.")

    # 3. 训练
    results = model.train(
        data=DATA_YAML_PATH,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        patience=200,
        augment=True,
        mosaic=mosaic,
        mixup=mixup,
        copy_paste=copy_paste,
        hsv_h=0.04, hsv_s=0.9, hsv_v=0.7,
        degrees=25.0,
        translate=0.4, shear=5.0,
        lr0=0.0003,
        cls=2.0,
        optimizer='AdamW',
        cos_lr=True,
        amp=True,
        workers=TRAIN_WORKERS,
        fraction=1.0,
        project=SAVE_DIR,
        name=experiment_name,
        exist_ok=True,
        deterministic=True,
        seed=0
    )
    
    logging.info(f"Training completed. Best model saved to {results.save_dir}/weights/best.pt")
    return results

def run_experiment_series(experiments, series_name):
    """
    运行一系列实验并输出对比结果
    
    Args:
        experiments: 实验配置列表
        series_name: 实验系列名称
    """
    logging.info(f"\n{'='*80}")
    logging.info(f"Starting {series_name} experiments")
    logging.info(f"{'='*80}\n")
    
    results_summary = []
    
    for i, exp in enumerate(experiments, 1):
        logging.info(f"\n{'='*60}")
        logging.info(f"Running experiment {i}/{len(experiments)}: {exp['name']}")
        logging.info(f"Description: {exp['description']}")
        logging.info(f"{'='*60}\n")
        
        model_yaml = MODEL_CONFIGS[exp['model']]
        
        # 获取数据增强参数（如果没有指定则使用默认值）
        mosaic = exp.get('mosaic', 0.8)
        mixup = exp.get('mixup', 0.2)
        copy_paste = exp.get('copy_paste', 0.3)
        
        try:
            results = train_custom_yolo(
                model_yaml=model_yaml,
                experiment_name=exp['name'],
                img_size=exp['imgsz'],
                epochs=exp['epochs'],
                batch_size=exp['batch'],
                mosaic=mosaic,
                mixup=mixup,
                copy_paste=copy_paste
            )
            
            # 自动验证并提取指标
            val_metrics = validate_and_extract_metrics(results)
            results_summary.append({
                'name': exp['name'],
                'description': exp['description'],
                'model': exp['model'],
                'imgsz': exp['imgsz'],
                'metrics': val_metrics
            })
                
        except Exception as e:
            logging.error(f"Experiment {exp['name']} failed: {e}")
            results_summary.append({
                'name': exp['name'],
                'description': exp['description'],
                'model': exp['model'],
                'imgsz': exp['imgsz'],
                'error': str(e)
            })
    
    # 输出对比表格
    print_comparison_table(results_summary, series_name)
    
    return results_summary


def validate_and_extract_metrics(results):
    """
    验证模型并提取关键指标
    
    Args:
        results: 训练结果对象
    
    Returns:
        dict: 包含关键指标的字典
    """
    metrics = {
        'mask_precision': None,
        'mask_recall': None,
        'mask_mAP50': None,
        'mask_mAP50-95': None,
        'box_mAP50-95': None,
        'inference_time': None
    }
    
    try:
        # 尝试从 results 中提取指标
        if hasattr(results, 'metrics'):
            if hasattr(results.metrics, 'all'):
                all_metrics = results.metrics.all
                # 提取 mask 指标 (通常在后半部分)
                if len(all_metrics) >= 10:
                    metrics['mask_precision'] = float(all_metrics[-4]) if all_metrics[-4] else None
                    metrics['mask_recall'] = float(all_metrics[-3]) if all_metrics[-3] else None
                    metrics['mask_mAP50'] = float(all_metrics[-2]) if all_metrics[-2] else None
                    metrics['mask_mAP50-95'] = float(all_metrics[-1]) if all_metrics[-1] else None
                    metrics['box_mAP50-95'] = float(all_metrics[3]) if len(all_metrics) > 3 and all_metrics[3] else None
    except Exception as e:
        logging.warning(f"Could not extract metrics automatically: {e}")
    
    return metrics


def print_comparison_table(results_summary, series_name):
    """
    打印对比表格
    
    Args:
        results_summary: 结果汇总列表
        series_name: 实验系列名称
    """
    logging.info(f"\n{'='*100}")
    logging.info(f"📊 {series_name} - RESULTS COMPARISON TABLE")
    logging.info(f"{'='*100}")
    
    # 打印表头
    header = f"{'Experiment':<25} {'Model':<15} {'ImgSz':<6} {'Mask P':<8} {'Mask R':<8} {'mAP50':<8} {'mAP50-95':<10} {'Box mAP':<8}"
    logging.info(header)
    logging.info(f"{'-'*100}")
    
    # 找出 baseline 作为参考
    baseline_mAP = None
    for summary in results_summary:
        if 'baseline' in summary['name'].lower() and summary.get('metrics'):
            baseline_mAP = summary['metrics'].get('mask_mAP50-95')
            break
    
    # 打印每个实验的结果
    for summary in results_summary:
        if 'error' in summary:
            logging.info(f"{summary['name']:<25} {summary['model']:<15} {summary['imgsz']:<6} {'ERROR: ' + summary['error'][:40]}")
            continue
        
        m = summary['metrics']
        mAP = m.get('mask_mAP50-95')
        
        # 计算相对 baseline 的提升
        delta = ""
        if baseline_mAP and mAP and 'baseline' not in summary['name'].lower():
            diff = mAP - baseline_mAP
            delta = f" ({'+' if diff > 0 else ''}{diff:.4f})"
        
        row = f"{summary['name']:<25} {summary['model']:<15} {summary['imgsz']:<6} "
        
        # 安全格式化每个指标
        p_val = m.get('mask_precision')
        row += f"{p_val:<8.4f}" if p_val is not None else f"{'N/A':<8}"
        
        r_val = m.get('mask_recall')
        row += f"{r_val:<8.4f}" if r_val is not None else f"{'N/A':<8}"
        
        m50_val = m.get('mask_mAP50')
        row += f"{m50_val:<8.4f}" if m50_val is not None else f"{'N/A':<8}"
        
        m95_val = m.get('mask_mAP50-95')
        if m95_val is not None:
            row += f"{m95_val:<10.4f}{delta}"
        else:
            row += f"{'N/A':<10}"
        
        box_val = m.get('box_mAP50-95')
        row += f"{box_val:<8.4f}" if box_val is not None else f"{'N/A':<8}"
        
        logging.info(row)
    
    logging.info(f"{'-'*100}")
    logging.info(f"{'='*100}\n")
    
    # 输出最佳结果
    valid_results = [s for s in results_summary if 'error' not in s and s.get('metrics', {}).get('mask_mAP50-95')]
    if valid_results:
        best = max(valid_results, key=lambda x: x['metrics']['mask_mAP50-95'])
        logging.info(f"🏆 BEST MODEL: {best['name']} with mAP50-95 = {best['metrics']['mask_mAP50-95']:.4f}")
        logging.info(f"{'='*100}\n")

if __name__ == '__main__':
    logging.info(f"Project Root: {PROJECT_ROOT}")
    logging.info(f"Data YAML: {DATA_YAML_PATH}")
    logging.info(f"Pretrained Weights: {PRETRAINED_WEIGHTS_PATH}")
    
    # 检查必要文件
    if not os.path.exists(DATA_YAML_PATH):
        raise FileNotFoundError(f"找不到数据集配置文件：{DATA_YAML_PATH}")
    if not os.path.exists(PRETRAINED_WEIGHTS_PATH):
        raise FileNotFoundError(f"找不到预训练权重：{PRETRAINED_WEIGHTS_PATH}")
    
    # 检查模型配置文件
    for name, path in MODEL_CONFIGS.items():
        if not os.path.exists(path):
            logging.warning(f"Model config not found: {name} -> {path}")
    
    # ==============================================================================
    # 选择要运行的实验系列 (取消注释以运行)
    # ==============================================================================
    
    # 实验系列 1: 注意力机制消融实验 ⭐ 推荐优先运行
    run_experiment_series(ABLATION_EXPERIMENTS, "Attention Ablation Study")
    
    # 实验系列 2: 输入尺寸对比实验
    # run_experiment_series(IMG_SIZE_EXPERIMENTS, "Input Size Comparison")
    
    # 实验系列 3: 数据增强消融实验
    # run_experiment_series(AUGMENTATION_EXPERIMENTS, "Augmentation Ablation Study")