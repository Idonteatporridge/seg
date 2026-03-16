import os
import csv
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# ==============================================================================
# 配置区域
# ==============================================================================
PROJECT_ROOT = r'D:\桌面\unet\yoloseg'
RUNS_DIR = os.path.join(PROJECT_ROOT, 'runs', 'segment')

# 实验配置
EXPERIMENTS = [
    # 消融实验（统一配置：512 分辨率，400 epochs，batch=6）
    {
        'name': 'exp_baseline_512',
        'model': 'YOLOv8m-seg',
        'description': 'Baseline (无注意力)',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6
    },
    {
        'name': 'exp_cbam_512',
        'model': 'YOLOv8m-seg-CBAM',
        'description': 'CBAM 注意力机制',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6
    },
    {
        'name': 'exp_coordatt_512',
        'model': 'YOLOv8m-seg-CoordAtt',
        'description': 'Coordinate 注意力机制',
        'imgsz': 512,
        'epochs': 400,
        'batch': 6
    },
    # 历史实验（不同配置）
    {
        'name': 'train_custom_cbam_0130',
        'model': 'YOLOv8m-seg-CBAM',
        'description': 'CBAM (500 epochs, batch=8)',
        'imgsz': 512,
        'epochs': 500,
        'batch': 8
    },
    {
        'name': 'train_custom_cbam_0203',
        'model': 'YOLOv8m-seg-CBAM',
        'description': 'CBAM (640 分辨率，500 epochs)',
        'imgsz': 640,
        'epochs': 500,
        'batch': 8
    },
    {
        'name': 'train_custom_cbam_0204',
        'model': 'YOLOv8m-seg-CBAM',
        'description': 'CBAM (1024 分辨率，400 epochs)',
        'imgsz': 1024,
        'epochs': 400,
        'batch': 4
    },
    {
        'name': 'train_custom_coordatt_0202',
        'model': 'YOLOv8m-seg-CoordAtt',
        'description': 'CoordAtt (500 epochs, batch=8)',
        'imgsz': 512,
        'epochs': 500,
        'batch': 8
    }
]


def read_results_csv(csv_path):
    """
    读取 results.csv 文件并提取 mAP50-95 最高的结果
    
    Args:
        csv_path: results.csv 文件路径
    
    Returns:
        dict: 包含关键指标的字典，如果失败则返回 None
    """
    if not os.path.exists(csv_path):
        logging.warning(f"File not found: {csv_path}")
        return None
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            
            if not rows:
                logging.warning(f"Empty CSV file: {csv_path}")
                return None
            
            # 找到 mAP50-95(M) 最高的那一行（最佳模型）
            best_row = None
            best_mAP = -1
            
            for row in rows:
                try:
                    mAP = float(row.get('metrics/mAP50-95(M)', 0))
                    if mAP > best_mAP:
                        best_mAP = mAP
                        best_row = row
                except (ValueError, TypeError):
                    continue
            
            if best_row is None:
                logging.warning(f"Could not find valid metrics in {csv_path}")
                return None
            
            # 提取关键指标
            metrics = {
                'box_precision': float(best_row.get('metrics/precision(B)', 0)),
                'box_recall': float(best_row.get('metrics/recall(B)', 0)),
                'box_mAP50': float(best_row.get('metrics/mAP50(B)', 0)),
                'box_mAP50-95': float(best_row.get('metrics/mAP50-95(B)', 0)),
                'mask_precision': float(best_row.get('metrics/precision(M)', 0)),
                'mask_recall': float(best_row.get('metrics/recall(M)', 0)),
                'mask_mAP50': float(best_row.get('metrics/mAP50(M)', 0)),
                'mask_mAP50-95': float(best_row.get('metrics/mAP50-95(M)', 0)),
                'best_epoch': rows.index(best_row) + 1  # 记录最佳 epoch
            }
            
            logging.info(f"  Best epoch: {metrics['best_epoch']} with mAP50-95(M) = {best_mAP:.4f}")
            return metrics
    
    except Exception as e:
        logging.error(f"Error reading {csv_path}: {e}")
        return None


def generate_comparison_table(experiments_data):
    """
    生成对比表格
    
    Args:
        experiments_data: 实验数据列表
    """
    print("\n" + "="*140)
    print("📊 COMPREHENSIVE EXPERIMENT RESULTS COMPARISON TABLE")
    print("="*140)
    
    # 打印表头
    header = f"{'Experiment':<30} {'Model':<25} {'ImgSz':<6} {'Epoch':<6} {'Batch':<6} {'Mask P':<8} {'Mask R':<8} {'mAP50':<8} {'mAP50-95':<10} {'Delta':<10}"
    print(header)
    print("-"*140)
    
    # 找出 baseline 作为参考
    baseline_mAP = None
    for exp in experiments_data:
        if 'baseline' in exp['name'].lower() and exp.get('metrics'):
            baseline_mAP = exp['metrics'].get('mask_mAP50-95')
            break
    
    # 打印每个实验的结果
    for exp in experiments_data:
        if exp['metrics'] is None:
            print(f"{exp['name']:<30} {exp['model']:<25} {exp['imgsz']:<6} {exp['epochs']:<6} {exp['batch']:<6} {'ERROR: Results not found':<60}")
            continue
        
        m = exp['metrics']
        mAP = m.get('mask_mAP50-95')
        
        # 计算相对 baseline 的提升
        delta = ""
        if baseline_mAP and mAP and 'baseline' not in exp['name'].lower():
            diff = mAP - baseline_mAP
            if diff > 0:
                delta = f"+{diff:.4f} ↑"
            else:
                delta = f"{diff:.4f} ↓"
        
        row = f"{exp['name']:<30} {exp['model']:<25} {exp['imgsz']:<6} {exp['epochs']:<6} {exp['batch']:<6} "
        row += f"{m.get('mask_precision', 0):<8.4f} "
        row += f"{m.get('mask_recall', 0):<8.4f} "
        row += f"{m.get('mask_mAP50', 0):<8.4f} "
        row += f"{m.get('mask_mAP50-95', 0):<10.4f} "
        row += f"{delta:<10}"
        
        print(row)
    
    print("-"*140)
    print("="*140)
    
    # 输出最佳结果
    valid_results = [e for e in experiments_data if e['metrics'] is not None]
    if valid_results:
        best = max(valid_results, key=lambda x: x['metrics']['mask_mAP50-95'])
        print(f"\n🏆 BEST MODEL: {best['name']} ({best['model']})")
        print(f"   Configuration: imgsz={best['imgsz']}, epochs={best['epochs']}, batch={best['batch']}")
        print(f"   Mask mAP50-95 = {best['metrics']['mask_mAP50-95']:.4f}")
        print(f"   Best Epoch = {best['metrics'].get('best_epoch', 'N/A')}")
        
        if baseline_mAP and 'baseline' not in best['name'].lower():
            improvement = best['metrics']['mask_mAP50-95'] - baseline_mAP
            if improvement > 0:
                print(f"   Improvement vs Baseline: +{improvement:.4f} (+{improvement/baseline_mAP*100:.2f}%)")
            else:
                print(f"   Change vs Baseline: {improvement:.4f} ({improvement/baseline_mAP*100:.2f}%)")
        
        print("="*140 + "\n")
    
    return valid_results


def save_comparison_to_csv(experiments_data, output_path):
    """
    保存对比结果到 CSV 文件
    
    Args:
        experiments_data: 实验数据列表
        output_path: 输出 CSV 文件路径
    """
    valid_results = [e for e in experiments_data if e['metrics'] is not None]
    
    if not valid_results:
        logging.error("No valid results to save")
        return
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['Experiment', 'Model', 'ImgSz', 'Epochs', 'Batch', 
                      'Mask_Precision', 'Mask_Recall', 'Mask_mAP50', 'Mask_mAP50-95', 
                      'Best_Epoch', 'Description']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        writer.writeheader()
        for exp in valid_results:
            m = exp['metrics']
            writer.writerow({
                'Experiment': exp['name'],
                'Model': exp['model'],
                'ImgSz': exp['imgsz'],
                'Epochs': exp['epochs'],
                'Batch': exp['batch'],
                'Mask_Precision': f"{m.get('mask_precision', 0):.4f}",
                'Mask_Recall': f"{m.get('mask_recall', 0):.4f}",
                'Mask_mAP50': f"{m.get('mask_mAP50', 0):.4f}",
                'Mask_mAP50-95': f"{m.get('mask_mAP50-95', 0):.4f}",
                'Best_Epoch': m.get('best_epoch', 'N/A'),
                'Description': exp['description']
            })
    
    logging.info(f"Comparison results saved to: {output_path}")


if __name__ == '__main__':
    logging.info("Loading experiment results...")
    
    # 读取所有实验结果
    experiments_data = []
    for exp in EXPERIMENTS:
        csv_path = os.path.join(RUNS_DIR, exp['name'], 'results.csv')
        metrics = read_results_csv(csv_path)
        
        experiments_data.append({
            'name': exp['name'],
            'model': exp['model'],
            'description': exp['description'],
            'imgsz': exp['imgsz'],
            'epochs': exp.get('epochs', 'N/A'),
            'batch': exp.get('batch', 'N/A'),
            'metrics': metrics
        })
        
        if metrics:
            logging.info(f"✓ Loaded: {exp['name']}")
        else:
            logging.warning(f"✗ Failed: {exp['name']}")
    
    # 生成对比表格
    generate_comparison_table(experiments_data)
    
    # 保存结果到 CSV
    output_csv = os.path.join(RUNS_DIR, 'comparison_results.csv')
    save_comparison_to_csv(experiments_data, output_csv)