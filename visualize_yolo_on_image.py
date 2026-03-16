import os
import numpy as np
import cv2
from pathlib import Path

# 定义输入和输出目录
image_dir = Path(r"yoloseg/yolo_data/images/train")
label_dir = Path(r"yoloseg/yolo_data/labels/train")
output_dir = Path(r"yoloseg/yolo_data/visualized_yolo_overlays")

# 确保输出目录存在
output_dir.mkdir(parents=True, exist_ok=True)

# 类别颜色映射 (您可以根据实际类别和偏好调整颜色)
# 假设 0: 胆管, 1: 探头
# OpenCV 使用 BGR 格式
color_map = {
    0: (0, 0, 255),  # 胆管 - 红色
    1: (0, 255, 0)   # 探头 - 绿色
}

def visualize_yolo_on_image(image_path, label_path, save_path, alpha=0.5):
    # 读取原始图像
    original_image = cv2.imread(str(image_path))
    if original_image is None:
        print(f"Error: Could not read original image from {image_path}")
        return
    
    h, w, _ = original_image.shape

    # 创建一个与原始图像大小相同的透明图层用于绘制多边形
    overlay = original_image.copy()

    # 读取 YOLO 格式的标注文件
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            class_id = int(parts[0])
            points_normalized = np.array([float(p) for p in parts[1:]]).reshape(-1, 2)
            
            # 将归一化的坐标转换为像素坐标
            points = (points_normalized * np.array([w, h])).astype(np.int32)

            if class_id in color_map:
                color = color_map[class_id]
                # 绘制填充的多边形
                cv2.fillPoly(overlay, [points], color=color)
                # 绘制多边形边框
                cv2.polylines(overlay, [points], isClosed=True, color=color, thickness=2)

    # 将绘制好的多边形图层叠加到原始图像上
    output = cv2.addWeighted(overlay, alpha, original_image, 1 - alpha, 0)

    cv2.imwrite(str(save_path), output)
    print(f"✔ Visualized {label_path.name} on {image_path.name} -> {save_path.name}")

def process_all_labels():
    # 遍历标签目录中的所有 txt 文件
    for label_file in label_dir.glob("*.txt"):
        file_stem = label_file.stem

        # 构造对应的图像文件路径 (假设图像是 .jpg 格式)
        image_file = image_dir / f"{file_stem}.jpg"
        
        # 构造输出文件路径
        output_file = output_dir / f"{file_stem}_vis.jpg"

        if not image_file.exists():
            print(f"Warning: Corresponding image {image_file.name} not found for {label_file.name}. Skipping.")
            continue

        visualize_yolo_on_image(image_file, label_file, output_file)

if __name__ == "__main__":
    process_all_labels()