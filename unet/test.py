
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
sys.path.append('.'); from unet.unet_model import UNet

# 测试一张图
img_file = '0001.jpg'
img_path = f'./unet/data/imgs/{img_file}'
mask_path = f'./unet/data/masks/{os.path.splitext(img_file)[0]}.png'

# 1. UNet预测
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = UNet(n_channels=3, n_classes=3, bilinear=False).to(device)
sd = torch.load('./unet/checkpoints/checkpoint_epoch7.pth', map_location=device, weights_only=False)
sd.pop('mask_values', None)
net.load_state_dict(sd); net.eval()

img = Image.open(img_path).resize((512, 512), Image.BICUBIC)
img_array = np.array(img).transpose(2, 0, 1) / 255.0
img_tensor = torch.from_numpy(img_array).float().unsqueeze(0).to(device)

with torch.no_grad():
    output = net(img_tensor).cpu()
    unet_mask = output.argmax(dim=1).squeeze().numpy()

print('=== UNet预测结果 ===')
print(f'类别: {np.unique(unet_mask)}')
print(f'类别0(背景): {(unet_mask==0).sum()} 像素')
print(f'类别1(探头): {(unet_mask==1).sum()} 像素')
print(f'类别2(胆管): {(unet_mask==2).sum()} 像素')

# 2. YOLO预测
from ultralytics import YOLO
model = YOLO('./yoloseg/runs/segment/exp_baseline_512/weights/best.pt')
results = model.predict(img_path, imgsz=512, verbose=False)

yolo_mask = np.zeros((512, 512), dtype=np.float32)
for result in results:
    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        for mask, cls in zip(masks, classes):
            class_id = int(cls) + 1  # YOLO: 0=探头→1, 1=胆管→2
            mask_resized = F.interpolate(
                torch.from_numpy(mask).unsqueeze(0).unsqueeze(0),
                size=(512, 512), mode='bilinear', align_corners=False
            ).squeeze().numpy()
            yolo_mask[mask_resized > 0.5] = class_id

yolo_mask = yolo_mask.astype(np.uint8)

print('\\n=== YOLO预测结果 ===')
print(f'类别: {np.unique(yolo_mask)}')
print(f'类别0(背景): {(yolo_mask==0).sum()} 像素')
print(f'类别1(探头): {(yolo_mask==1).sum()} 像素')
print(f'类别2(胆管): {(yolo_mask==2).sum()} 像素')

# 3. 真实mask
true_mask = np.array(Image.open(mask_path).resize((512, 512), Image.NEAREST))
print('\\n=== 真实Mask ===')
print(f'类别: {np.unique(true_mask)}')
print(f'类别0(背景): {(true_mask==0).sum()} 像素')
print(f'类别1(探头): {(true_mask==1).sum()} 像素')
print(f'类别2(胆管): {(true_mask==2).sum()} 像素')