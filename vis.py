import cv2
import numpy as np
import os
from pathlib import Path

color_map = {
    0: (0, 0, 0),       # 黑色 (背景)
    1: (0, 0, 255),     # 红色 (胆管)
    2: (0, 255, 0)      # 绿色 (探头)
}

def visualize_mask(mask_path, save_path):
    """可视化单个mask文件"""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f'无法读取: {mask_path}')
        return False
    
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls_id, color in color_map.items():
        color_mask[mask == cls_id] = color

    cv2.imwrite(save_path, color_mask)
    return True

def visualize_all_masks(masks_dir, output_dir):
    """批量可视化所有mask文件"""
    masks_path = Path(masks_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 支持的图片格式
    extensions = ['*.png', '*.jpg', '*.jpeg']
    mask_files = []
    for ext in extensions:
        mask_files.extend(list(masks_path.glob(ext)))
    
    if not mask_files:
        print(f'在 {masks_dir} 中未找到mask文件')
        return
    
    print(f'找到 {len(mask_files)} 个mask文件，开始可视化...')
    
    success_count = 0
    for mask_file in mask_files:
        save_path = output_path / mask_file.name
        if visualize_mask(str(mask_file), str(save_path)):
            success_count += 1
            print(f'已处理: {mask_file.name}')
    
    print(f'\n✅ 可视化完成！')
    print(f'   成功处理: {success_count}/{len(mask_files)} 个文件')
    print(f'   输出目录: {output_path}')

if __name__ == '__main__':
    masks_dir = './unet/data/masks/'
    output_dir = './unet/data/masks_vis/'
    
    visualize_all_masks(masks_dir, output_dir)
