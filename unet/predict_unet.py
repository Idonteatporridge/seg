import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import sys
import os
# 添加根目录到Python路径
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
from unet.unet_model import UNet
from unet.utils.data_loading import BasicDataset
from unet.utils.dice_score import multiclass_dice_coeff

# 配置
model_path = './unet/checkpoints/checkpoint_epoch5.pth'  # 使用新训练的epoch1
val_images_dir = './unet/data/imgs/'
val_masks_dir = './unet/data/masks/'
out_dir = './unet/unet_predictions/'
classes = 3

# 类别颜色映射 (RGB)
class_colors = {
    0: (0, 0, 0),       # 背景 - 黑色
    1: (255, 0, 0),     # 探头 - 红色
    2: (0, 255, 0),     # 胆管 - 绿色
}

# 创建输出目录
os.makedirs(out_dir, exist_ok=True)

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = UNet(n_channels=3, n_classes=classes, bilinear=False)
net.to(device=device)

state_dict = torch.load(model_path, map_location=device)
mask_values = state_dict.pop('mask_values', [0, 1, 2])
net.load_state_dict(state_dict)
net.eval()
print('Model loaded successfully!')

# 收集验证集图像和掩码
image_files = [f for f in os.listdir(val_images_dir) if f.endswith('.jpg')]
print(f'Found {len(image_files)} validation images')

# 预测并评估
total_dice = 0
total_images = 0

for img_file in image_files:
    # 加载图像和真实掩码
    img_path = os.path.join(val_images_dir, img_file)
    mask_path = os.path.join(val_masks_dir, os.path.splitext(img_file)[0] + '.png')
    
    if not os.path.exists(mask_path):
        print(f'Skipping {img_file}, mask not found')
        continue
    
    # 加载图像
    img = Image.open(img_path)
    
    # 预处理图像
    img_tensor = torch.from_numpy(BasicDataset.preprocess(None, img, 0.5, is_mask=False))
    img_tensor = img_tensor.unsqueeze(0)
    img_tensor = img_tensor.to(device=device, dtype=torch.float32)
    
    # 加载真实掩码
    true_mask = Image.open(mask_path)
    true_mask = np.array(true_mask)
    
    # 预测
    with torch.no_grad():
        output = net(img_tensor).cpu()
        output = F.interpolate(output, (true_mask.shape[0], true_mask.shape[1]), mode='bilinear')
        
        # 调试：打印各类别的logits统计
        ch0 = output[0, 0].mean().item()
        ch1 = output[0, 1].mean().item()
        ch2 = output[0, 2].mean().item()
        
        mask = output.argmax(dim=1).squeeze().numpy()
    
    # 仅在第一张图打印调试信息
    if total_images == 0:
        print(f'[调试] 各类别平均logits: 类别0={ch0:.4f}, 类别1={ch1:.4f}, 类别2={ch2:.4f}')
    
    # 计算Dice score
    pred_mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
    true_mask_tensor = torch.from_numpy(true_mask).unsqueeze(0).unsqueeze(0).float()
    dice = multiclass_dice_coeff(pred_mask, true_mask_tensor, reduce_batch_first=True).item()
    total_dice += dice
    total_images += 1
    
    # 将预测mask转换为彩色图像进行可视化
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for class_id, color in class_colors.items():
        color_mask[mask == class_id] = color
    
    # 保存彩色mask
    out_path = os.path.join(out_dir, f'{os.path.splitext(img_file)[0]}_pred.png')
    pred_img = Image.fromarray(color_mask)
    pred_img.save(out_path)
    
    # 打印预测的类别统计
    unique_classes = np.unique(mask)
    class_stats = ', '.join([f'类别{c}:{(mask==c).sum()}像素' for c in unique_classes])
    print(f'Processed {img_file}, Dice: {dice:.4f}, {class_stats}')

# 计算平均Dice score
if total_images > 0:
    avg_dice = total_dice / total_images
    print(f'\nAverage Dice score: {avg_dice:.4f}')
else:
    print('No images processed')

print('Prediction completed!')