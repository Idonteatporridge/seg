import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import sys
sys.path.append('.')
from unet.unet_model import UNet
from unet.utils.dice_score import dice_coeff, multiclass_dice_coeff

# 1. 创建相同的测试数据
np.random.seed(42)
true_mask = np.random.randint(0, 3, (512, 512))
pred_mask = np.random.randint(0, 3, (512, 512))

# 2. 用UNet的方式计算
pred_tensor = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float()
true_tensor = torch.from_numpy(true_mask).unsqueeze(0).unsqueeze(0).float()
dice1 = multiclass_dice_coeff(pred_tensor, true_tensor, reduce_batch_first=True).item()

# 3. 用YOLO的方式计算 (手动实现)
def manual_dice(pred, true, num_classes=3):
    total_dice = 0
    for cls in range(num_classes):
        pred_binary = (pred == cls).astype(float)
        true_binary = (true == cls).astype(float)
        intersection = (pred_binary * true_binary).sum()
        dice = (2 * intersection) / (pred_binary.sum() + true_binary.sum() + 1e-8)
        total_dice += dice
    return total_dice / num_classes

dice2 = manual_dice(pred_mask, true_mask)

print(f'UNet方式 Dice: {dice1:.4f}')
print(f'手动方式 Dice: {dice2:.4f}')
print(f'差异: {abs(dice1 - dice2):.6f}')

# 4. 测试真实数据
print('\\n=== 真实数据测试 ===')
img_file = '0001.jpg'
img_path = f'./unet/data/imgs/{img_file}'
mask_path = f'./unet/data/masks/{os.path.splitext(img_file)[0]}.png'

# UNet预测
device = torch.device('cpu')
net = UNet(n_channels=3, n_classes=3, bilinear=False).to(device)
sd = torch.load('./unet/checkpoints/checkpoint_epoch10.pth', map_location=device, weights_only=False)
sd.pop('mask_values', None)
net.load_state_dict(sd); net.eval()

img = Image.open(img_path).resize((512, 512), Image.BICUBIC)
img_array = np.array(img).transpose(2, 0, 1) / 255.0
img_tensor = torch.from_numpy(img_array).float().unsqueeze(0).to(device)

with torch.no_grad():
    output = net(img_tensor).cpu()
    unet_mask = output.argmax(dim=1).squeeze().numpy()

true_mask = np.array(Image.open(mask_path).resize((512, 512), Image.NEAREST))

pred_tensor = torch.from_numpy(unet_mask).unsqueeze(0).unsqueeze(0).float()
true_tensor = torch.from_numpy(true_mask).unsqueeze(0).unsqueeze(0).float()
dice_unet = multiclass_dice_coeff(pred_tensor, true_tensor, reduce_batch_first=True).item()

# 手动验证
def manual_dice_single(pred, true):
    dice_total = 0
    for cls in [0, 1, 2]:
        p = (pred == cls).astype(float)
        t = (true == cls).astype(float)
        inter = (p * t).sum()
        dice = (2 * inter) / (p.sum() + t.sum() + 1e-8)
        dice_total += dice
    return dice_total / 3

dice_manual = manual_dice_single(unet_mask, true_mask)

print(f'UNet函数 Dice: {dice_unet:.4f}')
print(f'手动计算 Dice: {dice_manual:.4f}')
print(f'差异: {abs(dice_unet - dice_manual):.6f}')