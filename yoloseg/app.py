import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import os
import glob
import io
from skimage.morphology import medial_axis
from skimage.measure import label, regionprops

st.set_page_config(layout="wide")

st.title("胆管分割预测界面")

# --- 模型加载 ---
@st.cache_resource
def load_model(model_path):
    """加载 YOLOv8 模型。"""
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"加载模型失败: {e}")
        return None

# --- 核心预测与处理函数 ---
def predict_and_process(model, image_bytes):
    """
    对单张图片进行预测，并返回结果图像和面积/长度信息。
    """
    original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    results = model(original_image)
    pred_image = Image.fromarray(results[0].plot()[..., ::-1]) # BGR to RGB
    
    # 初始化结果字典，包含面积和长度信息
    results_info = {
        "danguan": {"area": 0, "length": 0}, 
        "tantou": {"area": 0, "width": 0}
    }
    names = results[0].names
    
    if results[0].masks is not None:
        masks = results[0].masks.data.cpu().numpy()
        boxes = results[0].boxes.data.cpu().numpy()
        
        for i, mask in enumerate(masks):
            class_id = int(boxes[i][5])
            class_name = names.get(class_id, 'unknown')
            area = np.sum(mask)
            
            if class_name in results_info:
                results_info[class_name]["area"] += area
                
                # 对每个掩码进行中轴变换
                skel, dist = medial_axis(mask, return_distance=True)
                
                if class_name == "danguan":
                    # 计算胆管长度（中轴的总像素数）
                    length = np.sum(skel) * 1.0  # 折线长度经验系数
                    results_info[class_name]["length"] += length
                elif class_name == "tantou":
                    # 计算探头平均宽度
                    if np.any(skel):
                        avg_width = (dist[skel] * 2).mean()
                        results_info[class_name]["width"] = avg_width

    return original_image, pred_image, results_info

# --- Streamlit 界面布局 ---
with st.sidebar:
    st.header("设置")
    model_path = st.text_input(
        "模型路径", 
        'D:/桌面/unet/yoloseg/runs/segment/train_1121/weights/best.pt'
    )
    
    model = load_model(model_path)
    
    if model:
        st.success("模型加载成功！")
        # 显示类别信息
        st.write("**模型类别:**")
        st.write(model.names)
    else:
        st.stop()

    st.divider()
    
    # 选择处理模式
    process_mode = st.radio("选择处理模式", ("处理单张图片", "处理文件夹"))

# --- 单张图片处理模式 ---
if process_mode == "处理单张图片":
    st.header("上传图片进行预测")
    uploaded_file = st.file_uploader("选择一张图片...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        
        with st.spinner('正在预测中...'):
            original_image, pred_image, results_info = predict_and_process(model, image_bytes)
        
        st.success("预测完成！")
        
        # 左右分栏显示图片
        col1, col2 = st.columns(2)
        with col1:
            st.image(original_image, caption="原始图像",use_container_width=True)
        with col2:
            st.image(pred_image, caption="预测结果", use_container_width=True)
        
        st.divider()
        
        # 下方显示计算结果 (像素)
        st.subheader("测量计算结果 (像素)")
        col_area1, col_area2 = st.columns(2)
        col_area1.metric("探头 (tantou) 面积", f"{int(results_info['tantou']['area'])}")
        if results_info['tantou']['width'] > 0:
            col_area1.metric("探头 (tantou) 平均宽度", f"{results_info['tantou']['width']:.2f}")
        
        col_area2.metric("胆管 (danguan) 面积", f"{int(results_info['danguan']['area'])}")
        if results_info['danguan']['length'] > 0:
            col_area2.metric("胆管 (danguan) 长度", f"{results_info['danguan']['length']:.2f}")

# --- 文件夹处理模式 ---
elif process_mode == "处理文件夹":
    st.header("输入文件夹路径进行批量预测")
    folder_path = st.text_input("输入包含图片的文件夹路径", "D:/桌面/unet/yoloseg/yolo_data/data1121/imgs")

    # 初始化 session state
    if 'processing_started' not in st.session_state:
        st.session_state.processing_started = False

    if st.button("开始批量处理"):
        if os.path.isdir(folder_path):
            image_extensions = ['*.jpg', '*.png', '*.jpeg']
            image_paths = []
            for ext in image_extensions:
                image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
            
            if not image_paths:
                st.warning("在指定文件夹中未找到任何图片文件。")
                st.session_state.processing_started = False
            else:
                st.info(f"找到 {len(image_paths)} 张图片。")
                st.session_state.image_paths = image_paths
                st.session_state.page_num = 0
                st.session_state.processing_started = True
        else:
            st.error("请输入一个有效的文件夹路径。")
            st.session_state.processing_started = False

    if st.session_state.processing_started and 'image_paths' in st.session_state and st.session_state.image_paths:
        items_per_page = 3
        total_pages = (len(st.session_state.image_paths) + items_per_page - 1) // items_per_page
        
        # 确保页码在有效范围内
        if 'page_num' not in st.session_state:
            st.session_state.page_num = 0

        col_nav1, col_nav2, col_nav3 = st.columns([1, 2, 1])
        if col_nav1.button('上一页'):
            if st.session_state.page_num > 0:
                st.session_state.page_num -= 1
        if col_nav3.button('下一页'):
            if st.session_state.page_num < total_pages - 1:
                st.session_state.page_num += 1
        
        col_nav2.write(f"页码: {st.session_state.page_num + 1} / {total_pages}")
        
        start_index = st.session_state.page_num * items_per_page
        end_index = start_index + items_per_page
        current_page_images = st.session_state.image_paths[start_index:end_index]
        
        with st.spinner(f"正在处理第 {st.session_state.page_num + 1} 页的图片..."):
            for img_path in current_page_images:
                with open(img_path, 'rb') as f:
                    image_bytes = f.read()
                
                original_image, pred_image, results_info = predict_and_process(model, image_bytes)
                
                st.subheader(f"结果: {os.path.basename(img_path)}")
                col1, col2 = st.columns(2)
                with col1:
                    st.image(original_image, caption="原始图像", width=400)
                with col2:
                    st.image(pred_image, caption="预测结果", width=400)
                
                st.metric("探头 (tantou) 面积", f"{int(results_info['tantou']['area'])} 像素")
                if results_info['tantou']['width'] > 0:
                    st.metric("探头 (tantou) 平均宽度", f"{results_info['tantou']['width']:.2f} 像素")
                
                st.metric("胆管 (danguan) 面积", f"{int(results_info['danguan']['area'])} 像素")
                if results_info['danguan']['length'] > 0:
                    st.metric("胆管 (danguan) 长度", f"{results_info['danguan']['length']:.2f} 像素")
                st.divider()