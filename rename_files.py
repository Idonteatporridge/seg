# rename_files.py
import os
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def rename_files_with_prefix(directory_path, prefix="x", file_extension=".jpg"):
    """
    在指定目录中的所有指定扩展名的文件前添加前缀
    
    Args:
        directory_path: 包含文件的目录路径
        prefix: 要添加的前缀字符串
        file_extension: 要处理的文件扩展名
    """
    # 检查目录是否存在
    if not os.path.exists(directory_path):
        logging.error(f"目录不存在: {directory_path}")
        return
    
    # 获取目录中的所有文件
    files = os.listdir(directory_path)
    
    # 过滤出jpg文件
    jpg_files = [f for f in files if f.lower().endswith(file_extension)]
    
    if not jpg_files:
        logging.info(f"目录中没有找到{file_extension}文件")
        return
    
    logging.info(f"找到 {len(jpg_files)} 个{file_extension}文件，准备重命名...")
    
    # 重命名文件
    renamed_count = 0
    for filename in jpg_files:
        # 检查是否已经有前缀
        if filename.startswith(prefix):
            logging.info(f"文件 {filename} 已经包含前缀 '{prefix}'，跳过")
            continue
        
        # 构造新的文件名
        new_filename = f"{prefix}{filename}"
        
        # 构造完整路径
        old_path = os.path.join(directory_path, filename)
        new_path = os.path.join(directory_path, new_filename)
        
        try:
            # 重命名文件
            os.rename(old_path, new_path)
            renamed_count += 1
            logging.info(f"重命名: {filename} -> {new_filename}")
        except Exception as e:
            logging.error(f"重命名 {filename} 时出错: {str(e)}")
    
    logging.info(f"重命名完成，成功重命名 {renamed_count} 个文件")

if __name__ == "__main__":
    # 要处理的目录路径
    target_directory = r"D:\桌面\胆管狭窄第四批2025-11-8\imgs"
    
    # 调用函数进行重命名
    rename_files_with_prefix(target_directory, prefix="x", file_extension=".jpg")
