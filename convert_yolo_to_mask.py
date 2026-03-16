import os
import numpy as np
import cv2
from glob import glob

# 输入/输出目录
img_dir = "yoloseg/yolo_data/data1121/traindata/images/train"
mask_dir = "data/masks"
label_dir = "yoloseg/yolo_data/data1121/traindata/labels/train"

os.makedirs(mask_dir, exist_ok=True)

# 类别映射
label_map = {
    0: 1,  # 假设0对应danguan
    1: 2   # 假设1对应tantou
}

def yolo_to_mask(label_path, img_path, mask_path):
    # 读取图像获取尺寸
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    
    # 创建mask
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # 读取YOLO格式标签
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        parts = list(map(float, line.strip().split()))
        cls_id = int(parts[0])
        if cls_id not in label_map:
            continue
        
        # 获取多边形点
        points = []
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                x = int(parts[i] * w)
                y = int(parts[i+1] * h)
                points.append([x, y])
        
        # 填充多边形
        if len(points) >= 3:
            points = np.array(points, dtype=np.int32)
            cv2.fillPoly(mask, [points], color=label_map[cls_id])
    
    # 保存mask
    cv2.imwrite(mask_path, mask)

# 遍历所有标签文件
for label_file in glob(os.path.join(label_dir, "*.txt")):
    base = os.path.splitext(os.path.basename(label_file))[0]
    img_file = os.path.join(img_dir, base + ".jpg")
    mask_file = os.path.join(mask_dir, base + ".png")
    
    if os.path.exists(img_file):
        yolo_to_mask(label_file, img_file, mask_file)
        print(f"✔ Converted {label_file} -> {mask_file}")
    else:
        print(f"✗ Image not found: {img_file}")