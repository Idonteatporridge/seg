from ultralytics import YOLO
from PIL import Image
import numpy as np
import logging
import os
import cv2
import glob

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def predict_yolo(model_path, input_dir, save_dir='./predictions_1014/', combine_axis=1):
    """
    Predict segmentation masks for all images in input_dir and save results.
    
    Args:
        model_path (str): Path to the trained YOLO model.
        input_dir (str): Directory containing input images (.jpg or .png).
        save_dir (str): Directory to save predictions.
        combine_axis (int): 0 for vertical concatenation, 1 for horizontal.
    """
    model = YOLO(model_path)
    os.makedirs(save_dir, exist_ok=True)
    
    # 获取输入文件夹中的所有图像（支持 .jpg 和 .png）
    image_extensions = ['*.jpg', '*.png']
    input_images = []
    for ext in image_extensions:
        input_images.extend(glob.glob(os.path.join(input_dir, ext)))
    
    if not input_images:
        logging.error(f"No images found in {input_dir}")
        return
    
    logging.info(f"Found {len(input_images)} images in {input_dir}")
    
    for img_path in input_images:
        base_name = os.path.basename(img_path).split('.')[0]
        
        # 进行预测
        results = model(img_path)
        
        # 保存预测图像（带边界框和掩码）
        pred_save_path = os.path.join(save_dir, f"pred_{base_name}.jpg")
        results[0].save(pred_save_path)
        logging.info(f"Prediction saved to {pred_save_path}")
        
        # 保存像素级掩码（类似 UNet 输出）
        if results[0].masks is not None:
            masks = results[0].masks.data.cpu().numpy()  # (N, H, W)
            pred_mask = np.zeros((masks.shape[1], masks.shape[2]), dtype=np.uint8)
            for i, mask in enumerate(masks):
                cls = int(results[0].boxes.cls[i].item()) + 1  # YOLO 类从 0 开始，映射到 1, 2
                pred_mask[mask > 0] = cls
            mask_path = os.path.join(save_dir, f"{base_name}_mask.png")
            Image.fromarray(pred_mask).save(mask_path)
            # 新增保存txt格式
            txt_mask_path = os.path.join(save_dir, f"{base_name}_mask.txt")
            np.savetxt(txt_mask_path, pred_mask, fmt='%d')
            logging.info(f"TXT mask saved to {txt_mask_path}")
            logging.info(f"Mask saved to {mask_path}")
        
        # 拼接原始图像和预测图像
        orig_img = cv2.imread(img_path)
        pred_img = cv2.imread(pred_save_path)
        if orig_img is None or pred_img is None:
            logging.warning(f"Failed to load images for {base_name}, skipping concatenation")
            continue
        
        # 确保图像尺寸一致（调整预测图像大小以匹配原始图像）
        pred_img = cv2.resize(pred_img, (orig_img.shape[1], orig_img.shape[0]))
        
        # 拼接图像（水平或垂直）
        if combine_axis == 1:  # 水平拼接
            combined_img = np.hstack((orig_img, pred_img))
        else:  # 垂直拼接
            combined_img = np.vstack((orig_img, pred_img))
        
        # 保存拼接图像
        combined_save_path = os.path.join(save_dir, f"pred_{base_name}.jpg")
        cv2.imwrite(combined_save_path, combined_img)
        logging.info(f"Combined image saved to {combined_save_path}")

if __name__ == '__main__':
    model_path = 'D:/桌面/unet/yoloseg/runs/segment/train_0926/weights/best.pt'
    input_dir = "D:/桌面/unet/yoloseg/yolo_data/data02/imgs"  # 输入图像文件夹
    predict_yolo(model_path, input_dir, combine_axis=1)  # 水平拼接

