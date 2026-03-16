import os
import json
import numpy as np
import cv2
from glob import glob

# 输入/输出目录
json_dir = "./data/jsons"
img_dir = "./data/imgs"
mask_dir = "./data/masks"

os.makedirs(mask_dir, exist_ok=True)

# 类别映射
label_map = {
    "danguan": 1,
    "tantou": 2
}

def json_to_mask(json_path, mask_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    h, w = data["imageHeight"], data["imageWidth"]
    mask = np.zeros((h, w), dtype=np.uint8)

    for shape in data["shapes"]:
        label = shape["label"]
        if label not in label_map:
            continue
        cls_id = label_map[label]
        points = np.array(shape["points"], dtype=np.int32)
        cv2.fillPoly(mask, [points], color=cls_id)

    cv2.imwrite(mask_path, mask)

# 遍历所有 JSON
for json_file in glob(os.path.join(json_dir, "*.json")):
    base = os.path.splitext(os.path.basename(json_file))[0]
    mask_file = os.path.join(mask_dir, base + ".png")
    json_to_mask(json_file, mask_file)
    print(f"✔ Converted {json_file} -> {mask_file}")
