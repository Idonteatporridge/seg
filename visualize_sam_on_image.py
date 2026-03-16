import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

# 定义输入和输出目录
IMAGE_DIR = Path(r"D:/桌面/unet/unet/data/imgs")
SAM_JSON_DIR = Path(r"D:/桌面/unet/unet/data/masks")
OUTPUT_DIR = Path(r"D:/桌面/unet/unet/data/masks/visualized")

# 确保输出目录存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def visualize_sam_on_image(image_path, sam_json_path, output_path, alpha=0.5):
    """
    将SAM标注的掩码叠加到原始图像上，并与原始图像拼接后保存。
    """
    try:
        original_image = Image.open(image_path).convert("RGBA")
    except FileNotFoundError:
        print(f"Error: Original image not found at {image_path}. Skipping.")
        return

    img_width, img_height = original_image.size
    overlay = Image.new('RGBA', original_image.size, (0, 0, 0, 0)) # 透明图层
    draw = ImageDraw.Draw(overlay)

    try:
        with open(sam_json_path, 'r', encoding='utf-8') as f:
            sam_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: SAM JSON not found at {sam_json_path}. Skipping.")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {sam_json_path}. Skipping.")
        return

    # 定义颜色映射，可以根据实际的label进行调整
    # 这里为示例提供了两种label的颜色，您可以根据需要添加更多
    label_colors = {
        "danguan": (255, 0, 0),    # 红色
        "tantou": (0, 255, 0),    # 绿色
        # 添加更多label和颜色
    }
    default_colors = [
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
        (0, 255, 255),  # 青色
        (255, 0, 255)   # 品红色
    ]
    color_idx = 0

    # SAM标注数据位于'shapes'字段中
    shapes = sam_data.get('shapes', [])

    if not shapes:
        print(f"Warning: No shapes (annotations) found in {sam_json_path}. Skipping mask overlay.")

    for shape in shapes:
        if shape.get('shape_type') == 'polygon':
            points = shape.get('points')
            label = shape.get('label')

            if points:
                # 将points列表转换为PIL.ImageDraw.polygon所需的格式
                # points已经是像素坐标，不需要额外转换
                flat_points = [coord for point in points for coord in point]

                # 获取颜色
                current_color = label_colors.get(label, default_colors[color_idx % len(default_colors)])
                color_idx += 1

                # 绘制多边形，填充颜色并设置透明度
                draw.polygon(flat_points, fill=(current_color[0], current_color[1], current_color[2], int(255 * alpha)))

    # 将叠加层与原始图像合并
    combined_image = Image.alpha_composite(original_image, overlay)
    
    # 将原始图像（转换为RGBA）和叠加后的图像拼接
    # 为了拼接，需要确保两张图片都是RGB模式，或者都转换为RGBA
    original_rgb = original_image.convert("RGB")
    combined_rgb = combined_image.convert("RGB")

    # 创建一个新的空白图像，宽度为两张图像宽度之和，高度为图像高度
    concatenated_image = Image.new('RGB', (img_width * 2, img_height))
    concatenated_image.paste(original_rgb, (0, 0))
    concatenated_image.paste(combined_rgb, (img_width, 0))

    # 保存拼接后的图像
    concatenated_image.save(output_path)
    print(f"Saved concatenated image to {output_path}")

def process_all_sam_masks():
    """
    处理所有SAM标注文件并可视化。
    """
    for sam_json_file in SAM_JSON_DIR.glob("*.json"):
        # 假设图像文件名与JSON文件名相同，只是扩展名不同
        # 例如：001.json 对应 001.jpg
        image_name = sam_json_file.stem + ".jpg"  # 或者 .png, .jpeg 等，根据实际情况调整
        image_path = IMAGE_DIR / image_name

        output_file_name = sam_json_file.stem + "_sam_overlay.png"
        output_path = OUTPUT_DIR / output_file_name

        visualize_sam_on_image(image_path, sam_json_file, output_path)

if __name__ == "__main__":
    process_all_sam_masks()