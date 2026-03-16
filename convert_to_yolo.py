import os
import json
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import logging
import shutil

logging.basicConfig(level=logging.INFO)

def mask_to_yolo(json_path, img_path, output_dir, class_map):
    # Load JSON data
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    width = data['imageWidth']
    height = data['imageHeight']
    shapes = data['shapes']
    
    base_name = os.path.basename(json_path).split('.')[0]
    label_file = os.path.join(output_dir, f"{base_name}.txt")
    
    with open(label_file, 'w') as f:
        for shape in shapes:
            label = shape['label']
            if label not in class_map:
                logging.warning(f"Unknown label {label} in {json_path}, skipping")
                continue
            class_id = class_map[label]
            points = shape['points']
            normalized_points = []
            for point in points:
                x_norm = point[0] / width
                y_norm = point[1] / height
                normalized_points.extend([x_norm, y_norm])
            # Write YOLO format: class_id x1 y1 x2 y2 ...
            f.write(f"{class_id} {' '.join(map(str, normalized_points))}\n")
    
    logging.info(f"Converted {json_path} to {label_file}")
    return base_name

def main(img_dir, json_dir, output_dir, val_split=0.1, class_map=None):
    if class_map is None:
        class_map = {'tantou': 0, 'danguan': 1}  # Default class mapping
    
    # Create YOLO directory structure
    os.makedirs(os.path.join(output_dir, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/val'), exist_ok=True)
    
    # Get all JSON files
    json_files = sorted([f for f in os.listdir(json_dir) if f.endswith('.json')])
    
    # Split into train and validation sets
    train_jsons, val_jsons = train_test_split(json_files, test_size=val_split, random_state=42)
    
    for jsons, split in [(train_jsons, 'train'), (val_jsons, 'val')]:
        for json_file in jsons:
            json_path = os.path.join(json_dir, json_file)
            img_file = json_file.replace('.json', '.jpg')  # Adjust if image extension differs
            img_path = os.path.join(img_dir, img_file)
            
            if not os.path.exists(img_path):
                logging.warning(f"Image {img_path} not found for JSON {json_path}")
                continue
            
            # Convert JSON to YOLO TXT
            mask_to_yolo(json_path, img_path, f"{output_dir}/labels/{split}", class_map)
            
            # Copy image to YOLO directory
            dest_img_path = os.path.join(output_dir, f"images/{split}", img_file)
            shutil.copy(img_path, dest_img_path)
            logging.info(f"Copied image {img_path} to {dest_img_path}")

if __name__ == '__main__':
    img_dir = 'D:/桌面/unet/yoloseg/yolo_data/data1121/imgs'
    json_dir = 'D:/桌面/unet/yoloseg/yolo_data/data1121/masks'
    output_dir = 'D:/桌面/unet/yoloseg/yolo_data/data1121/traindata'
    val_split = 0.1
    class_map = {'tantou': 0, 'danguan': 1}
    main(img_dir, json_dir, output_dir, val_split, class_map)