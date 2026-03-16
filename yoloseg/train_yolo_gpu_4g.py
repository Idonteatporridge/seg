from ultralytics import YOLO
import logging
import torch

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def train_yolo(model_name='D:/桌面/unet/yoloseg/yolov8m-seg.pt', #默认值
               data_yaml='D:/桌面/unet/yoloseg/datasets.yaml', 
               epochs=400, 
               img_size=512, 
               batch_size=4, 
               device=None):
    # 自动选择设备（优先 CUDA GPU，退回 CPU）
    if device is None:
        if torch.cuda.is_available():
            device = '0'  # 使用第一个 GPU
            logging.info('Using CUDA GPU for training (Lenovo Y7000P with 4GB VRAM)')
        else:
            device = 'cpu'
            logging.info('Using CPU for training')

    # 加载自定义预训练模型
    model = YOLO(model_name)
    
    # 训练（优化后的参数）
    results = model.train(
        data=data_yaml,  # 明确指定数据配置文件
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device=device,
        patience=200,  # 增加到 100，允许更长收敛
        augment=True,
        mosaic=0.8,    # 降低到 0.8，减少噪声
        mixup=0.2,     # 降低到 0.2，改善分类损失
        copy_paste=0.3,
        hsv_h=0.04, hsv_s=0.9, hsv_v=0.7,
        degrees=25.0,
        translate=0.4, shear=5.0,
        lr0=0.0003,    # 降低到 0.0003，稳定收敛
        cls=2.0,       # 降低到 2.0，平衡分类
        optimizer='AdamW',
        cos_lr=True,
        amp=True,      # 保持自动混合精度
        fraction=1.0,  # 使用所有数据
        project='D:/桌面/unet/yoloseg/runs/segment',
        name='train_1121',  # 更新名称，避免覆盖
        exist_ok=True
    )
    
    logging.info(f"Training completed. Best model saved to {results.save_dir}/weights/best.pt")
    return results

if __name__ == '__main__':
    train_yolo(
        model_name='D:/桌面/unet/yoloseg/yolov8m-seg.pt',
        data_yaml='D:/桌面/unet/yoloseg/datasets.yaml',
        epochs=500,
        img_size=512,
        batch_size=6  # 可根据显存调整至 2-6
    )

# from ultralytics import YOLO
# import logging
# import torch
# import nni  # 新增：NNI SDK

# logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# def train_yolo(model_name='D:/桌面/unet/yoloseg/yolov8m-seg.pt', data_yaml='D:/桌面/unet/yoloseg/datasets.yaml', epochs=300, img_size=512, batch_size=4, device=None):
#     # 新增：从 NNI 获取超参数（如果未提供，则使用默认值）
#     try:
#         params = nni.get_next_parameter()  # NNI 会注入参数
#         logging.info(f"NNI 参数: {params}")
#     except:
#         params = {}  # 非 NNI 模式，使用默认
#         logging.info("非 NNI 模式，使用默认参数")

#     # params = {}  # 非 NNI 模式，使用默认
#     # logging.info("非 NNI 模式，使用默认参数")

#     # 自动选择设备（优先 CUDA GPU，退回 CPU）
#     if device is None:
#         if torch.cuda.is_available():
#             device = '0'  # 使用第一个 GPU
#             logging.info('Using CUDA GPU for training (Lenovo Y7000P with 4GB VRAM)')
#         else:
#             device = 'cpu'
#             logging.info('Using CPU for training')

#     # 加载自定义预训练模型
#     model = YOLO(model_name)
    
#     # 训练（使用 NNI 参数替换默认值）
#     results = model.train(
#         data=data_yaml,  # 明确指定数据配置文件
#         epochs=epochs,
#         batch=batch_size,
#         imgsz=img_size,
#         device=device,
#         patience=50,  # 早停耐心
#         augment=True,
#         mosaic=params.get('mosaic', 1.0),  # 从 NNI 获取，或默认 1.0
#         mixup=params.get('mixup', 0.5),   # 从 NNI 获取，或默认 0.5
#         copy_paste=0.3,  # 保持 copy_paste
#         hsv_h=0.04, hsv_s=0.9, hsv_v=0.7,  # 保持颜色抖动
#         degrees=25.0,  # 保持旋转
#         translate=0.4, shear=5.0,  # 保持几何变换
#         lr0=params.get('lr0', 0.0005),  # 从 NNI 获取，或默认 0.0005
#         cls=params.get('cls', 4.0),  # 从 NNI 获取，或默认 4.0（针对 danguan）
#         optimizer='AdamW',  # 保持优化器
#         cos_lr=True,
#         amp=True,  # 保持自动混合精度
#         fraction=1.0,  # 使用所有数据
#         project='D:/桌面/unet/yoloseg/runs/segment',
#         name='train_1015',  # 更新实验名称
#         exist_ok=True
#     )
    
#     # 新增：报告 NNI 结果（使用最佳 mAP50 作为指标）
#     best_map50 = results.results_dict.get('metrics/mAP50(B)', 0.0)  # 提取边界框 mAP50
#     nni.report_final_result(best_map50)  # 报告给 NNI（最大化此值）
    
#     logging.info(f"Training completed. Best model saved to {results.save_dir}/weights/best.pt")
#     return results

# if __name__ == '__main__':
#     train_yolo(
#         model_name='D:/桌面/unet/yoloseg/yolov8m-seg.pt',
#         data_yaml='D:/桌面/unet/yoloseg/datasets.yaml',
#         epochs=300,
#         img_size=512,
#         batch_size=4  # 可根据显存调整至 2-6
#     )