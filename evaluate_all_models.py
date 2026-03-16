import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from tqdm import tqdm

# 注册自定义注意力模块以便正确加载 YOLO 模型
sys.path.insert(0, './yoloseg/custom_yolo/ultralytics')
from ultralytics.nn.modules.conv import CoordAtt, CBAM

sys.path.append('.')
from unet.unet_model import UNet
from unet.utils.dice_score import dice_coeff, multiclass_dice_coeff

# 数据路径
VAL_IMAGES_DIR = './unet/data/imgs/'
VAL_MASKS_DIR = './unet/data/masks/'

# 模型路径
UNET_MODELS = {
    'UNet (epoch=19)': './unet/checkpoints/checkpoint_epoch19.pth',
    'UNet (epoch=20)': './unet/checkpoints/checkpoint_epoch20.pth',
    'UNet (epoch=21)': './unet/checkpoints/checkpoint_epoch21.pth',
    'UNet (epoch=22)': './unet/checkpoints/checkpoint_epoch22.pth'
}

YOLO_MODELS = {
    'YOLO Baseline': './yoloseg/runs/segment/exp_baseline_512/weights/best.pt',
    'YOLO CBAM': './yoloseg/runs/segment/exp_cbam_512/weights/best.pt',
    'YOLO CoordAtt': './yoloseg/runs/segment/exp_coordatt_512/weights/best.pt',
    'YOLO Custom CBAM 0130': './yoloseg/runs/segment/train_custom_cbam_0130/weights/best.pt',
    'YOLO Custom CBAM 0203': './yoloseg/runs/segment/train_custom_cbam_0203/weights/best.pt',
    'YOLO Custom CBAM 0204': './yoloseg/runs/segment/train_custom_cbam_0204/weights/best.pt',
    'YOLO Custom CoordAtt 0202': './yoloseg/runs/segment/train_custom_coordatt_0202/weights/best.pt',
}


def calculate_unet_dice(model_path, val_images_dir, val_masks_dir, classes=3):
    """计算UNet模型的Dice Score"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    net = UNet(n_channels=3, n_classes=classes, bilinear=False)
    net.to(device=device)
    
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    mask_values = state_dict.pop('mask_values', [0, 1, 2])
    net.load_state_dict(state_dict)
    net.eval()
    
    image_files = [f for f in os.listdir(val_images_dir) if f.endswith('.jpg')]
    
    bile_duct_dice = 0
    probe_dice = 0
    bile_duct_count = 0
    probe_count = 0
    
    print(f'  评估 {len(image_files)} 张图像...')
    
    for img_file in tqdm(image_files, desc='  Processing'):
        img_path = os.path.join(val_images_dir, img_file)
        mask_path = os.path.join(val_masks_dir, os.path.splitext(img_file)[0] + '.png')
        
        if not os.path.exists(mask_path):
            continue
        
        img = Image.open(img_path)
        img = img.resize((512, 512), Image.BICUBIC)
        img_array = np.array(img).transpose(2, 0, 1) / 255.0
        img_tensor = torch.from_numpy(img_array).float().unsqueeze(0).to(device)
        
        true_mask = Image.open(mask_path).resize((512, 512), Image.NEAREST)
        true_mask = np.array(true_mask)
        
        with torch.no_grad():
            output = net(img_tensor).cpu()
            output = F.interpolate(output, (true_mask.shape[0], true_mask.shape[1]), mode='bilinear')
            pred_mask = output.argmax(dim=1).squeeze().numpy()
        
        pred_tensor = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float()
        true_tensor = torch.from_numpy(true_mask).unsqueeze(0).unsqueeze(0).float()
        
        pred_bile = (pred_tensor == 2).float()
        true_bile = (true_tensor == 2).float()
        if true_bile.sum() > 0:
            bile_duct_dice += dice_coeff(pred_bile, true_bile).item()
            bile_duct_count += 1
        
        pred_probe = (pred_tensor == 1).float()
        true_probe = (true_tensor == 1).float()
        if true_probe.sum() > 0:
            probe_dice += dice_coeff(pred_probe, true_probe).item()
            probe_count += 1
    
    avg_bile = bile_duct_dice / bile_duct_count if bile_duct_count > 0 else 0
    avg_probe = probe_dice / probe_count if probe_count > 0 else 0
    
    return {
        'bile_duct': avg_bile,
        'probe': avg_probe,
        'bile_duct_count': bile_duct_count,
        'probe_count': probe_count
    }


def calculate_yolo_dice(model_path, val_images_dir, val_masks_dir):
    """计算 YOLO 模型的 Dice Score"""
    from ultralytics import YOLO
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = YOLO(model_path)
    
    image_files = [f for f in os.listdir(val_images_dir) if f.endswith('.jpg')]
    
    bile_duct_dice = 0
    probe_dice = 0
    bile_duct_count = 0
    probe_count = 0
    
    print(f'  评估 {len(image_files)} 张图像...')
    
    for img_file in tqdm(image_files, desc='  Processing'):
        img_path = os.path.join(val_images_dir, img_file)
        mask_path = os.path.join(val_masks_dir, os.path.splitext(img_file)[0] + '.png')
        
        if not os.path.exists(mask_path):
            continue
        
        true_mask = Image.open(mask_path).resize((512, 512), Image.NEAREST)
        true_mask = np.array(true_mask)
        
        results = model.predict(img_path, imgsz=512, device=device, verbose=False)
        
        pred_mask = np.zeros((512, 512), dtype=np.float32)
        max_probs = np.zeros((512, 512), dtype=np.float32)
        
        for result in results:
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy()
                for mask, cls in zip(masks, classes):
                    class_id = int(cls) + 1  # YOLO: 0=探头→1, 1=胆管→2
                    mask_resized = F.interpolate(
                        torch.from_numpy(mask).unsqueeze(0).unsqueeze(0),
                        size=(512, 512),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze().numpy()
                    mask_binary = (mask_resized > 0.5).astype(np.float32)
                    update_mask = mask_binary > max_probs
                    pred_mask[update_mask] = class_id
                    max_probs[update_mask] = mask_binary[update_mask]
        
        pred_mask = pred_mask.astype(np.uint8)
        
        pred_tensor = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float()
        true_tensor = torch.from_numpy(true_mask).unsqueeze(0).unsqueeze(0).float()
        
        pred_bile = (pred_tensor == 2).float()
        true_bile = (true_tensor == 2).float()
        if true_bile.sum() > 0:
            bile_duct_dice += dice_coeff(pred_bile, true_bile).item()
            bile_duct_count += 1
        
        pred_probe = (pred_tensor == 1).float()
        true_probe = (true_tensor == 1).float()
        if true_probe.sum() > 0:
            probe_dice += dice_coeff(pred_probe, true_probe).item()
            probe_count += 1
    
    avg_bile = bile_duct_dice / bile_duct_count if bile_duct_count > 0 else 0
    avg_probe = probe_dice / probe_count if probe_count > 0 else 0
    
    return {
        'bile_duct': avg_bile,
        'probe': avg_probe,
        'bile_duct_count': bile_duct_count,
        'probe_count': probe_count
    }


def main():
    print('='*70)
    print('模型Dice Score评估')
    print('='*70)
    print(f'数据路径: {VAL_IMAGES_DIR}')
    print()
    
    results = []
    
    print('\n[1/2] 评估 UNet 模型...')
    for name, path in UNET_MODELS.items():
        if os.path.exists(path):
            print(f'\n  {name}:')
            try:
                result = calculate_unet_dice(path, VAL_IMAGES_DIR, VAL_MASKS_DIR)
                results.append(('UNet', name, result))
                print(f'    胆管 Dice: {result["bile_duct"]:.4f} (n={result["bile_duct_count"]})')
                print(f'    探头 Dice: {result["probe"]:.4f} (n={result["probe_count"]})')
            except Exception as e:
                import traceback
                print(f'    错误：{e}')
                print(f'    详细：{traceback.format_exc()}')
        else:
            print(f'\n  {name}: 文件不存在')
    
    print('\n[2/2] 评估 YOLO 模型...')
    for name, path in YOLO_MODELS.items():
        if os.path.exists(path):
            print(f'\n  {name}:')
            try:
                result = calculate_yolo_dice(path, VAL_IMAGES_DIR, VAL_MASKS_DIR)
                results.append(('YOLO', name, result))
                print(f'    胆管 Dice: {result["bile_duct"]:.4f} (n={result["bile_duct_count"]})')
                print(f'    探头 Dice: {result["probe"]:.4f} (n={result["probe_count"]})')
            except Exception as e:
                import traceback
                print(f'    错误：{e}')
                print(f'    详细：{traceback.format_exc()}')
        else:
            print(f'\n  {name}: 文件不存在')
    
    print('\n' + '='*70)
    print('汇总结果')
    print('='*70)
    print(f'{"模型":<30} {"胆管":>10} {"探头":>10}')
    print('-'*70)
    
    for model_type, name, result in sorted(results, key=lambda x: (x[2]['bile_duct'] + x[2]['probe']) / 2, reverse=True):
        print(f'{name:<30} {result["bile_duct"]:>10.4f} {result["probe"]:>10.4f}')
    
    print('\n✅ 评估完成!')


if __name__ == '__main__':
    main()