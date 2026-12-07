import os
import cv2
import numpy as np
import scipy.io as scio
import re
import h5py


# --- 1. 工具函数：自然排序 ---
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


# --- 2. 工具函数：生成 RGGB Bayer 映射矩阵 ---
def get_rgb2raw(h, w):
    r, g1, g2, b = np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]]), np.array(
        [[0, 0], [0, 1]])
    rgb2raw = np.zeros([3, h, w])
    rgb2raw[0, :, :] = np.tile(r, (h // 2, w // 2))
    rgb2raw[1, :, :] = np.tile(g1, (h // 2, w // 2)) + np.tile(g2, (h // 2, w // 2))
    rgb2raw[2, :, :] = np.tile(b, (h // 2, w // 2))
    return rgb2raw


# --- 3. 工具函数：加载掩膜 ---
def load_mask(mask_path):
    try:
        data = scio.loadmat(mask_path)
        return data['mask'] if 'mask' in data else data['mask_bayer']
    except (NotImplementedError, KeyError):
        with h5py.File(mask_path, 'r') as f:
            key = 'mask' if 'mask' in f else 'mask_bayer'
            mask = np.array(f[key])
            if mask.ndim == 3 and mask.shape[0] < mask.shape[1]:
                mask = mask.transpose(1, 2, 0)
            return mask


# --- 核心转换逻辑 ---
def convert_to_16frame_sci_dataset(img_dir, mask, rgb2raw, save_path, cr=8):
    # 函数功能：将连续RGB视频帧 → 仿真生成【彩色视频SCI数据集】
    # 输入：图片文件夹、SCI掩码、rgb2raw(Bayer模板)、保存路径、压缩比cr=8
    # 输出：.mat格式SCI数据集（包含：拜尔测量值、原始视频、掩码）

    # ------------------- 1. 读取并排序图片 -------------------
    # 读取文件夹里所有图片，只保留png/jpg/jpeg，并按自然顺序排序（如 frame1, frame2...）
    img_names = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))], key=natural_sort_key)

    # 每组数据固定处理 16 帧连续视频
    total_frames_per_block = 16
    # 计算能完整分成多少组（每组16帧）
    num_blocks = len(img_names) // total_frames_per_block

    # 如果图片数量不足16帧，无法组成一组，直接跳过
    if num_blocks == 0:
        print(f"跳过：{img_dir} 中图片数量不足 16 张")
        return

    # 只保留能完整分组的图片，丢弃多余的不足16帧的部分
    img_names = img_names[:num_blocks * total_frames_per_block]
    # 获取掩码的高和宽（所有图像会统一resize到这个尺寸）
    h, w, _ = mask.shape

    # 定义3个列表，用于保存最终要存入.mat文件的所有数据
    all_meas_snapshots = []       # 保存所有【拜尔测量值】（SCI核心输入）
    all_orig_frames = []          # 保存所有【原始RGB真值帧】
    all_orig_bayer_frames = []    # 保存所有【Bayer格式真值帧】

    # ------------------- 2. 逐组处理16帧视频 -------------------
    # 遍历每一组16帧视频
    for b in range(num_blocks):
        # 初始化一张空的【拜尔测量值】图，用于叠加8帧视频生成最终测量图
        meas_snapshot = np.zeros((h, w), dtype=np.float32)
        # 保存当前组16帧转成的Bayer图像
        block_imgs_bayer = []

        # ------------------- 3. 处理当前组的16帧视频 -------------------
        # 遍历组内16帧图像，全部转为Bayer格式并保存真值
        for i in range(total_frames_per_block):
            # 获取当前帧的路径
            img_path = os.path.join(img_dir, img_names[b * total_frames_per_block + i])
            # OpenCV读取图像（OpenCV默认读入是BGR格式）
            img_bgr = cv2.imread(img_path)
            # 如果读取失败，跳过
            if img_bgr is None: continue

            # 将图像resize到掩码的大小（保证尺寸一致）
            img_bgr = cv2.resize(img_bgr, (w, h))
            # BGR 转 RGB（因为深度学习/仿真通常用RGB格式）
            img_rgb_uint8 = img_bgr[:, :, ::-1]
            # 把这一帧原始RGB图像存入真值列表
            all_orig_frames.append(img_rgb_uint8)

            # ------------------- 关键步骤：RGB → Bayer 马赛克 -------------------
            # 转为浮点型并归一化到 [0,1]
            img_rgb_float = img_rgb_uint8.astype(np.float32) / 255.0
            # 使用 rgb2raw 模板，将3通道RGB → 单通道Bayer图像（模拟相机传感器采集）
            img_bayer_float = np.sum(img_rgb_float.transpose(2, 0, 1) * rgb2raw, axis=0)

            # 将转换后的Bayer帧加入当前组列表
            block_imgs_bayer.append(img_bayer_float)
            # 同时保存Bayer真值（用于验证/训练）
            all_orig_bayer_frames.append((img_bayer_float * 255).astype(np.uint8))

        # ------------------- 4. 核心：生成拜尔测量值（SCI 前向成像） -------------------
        # 压缩比 cr=8：从16帧里选 8 帧，用8个掩码叠加成1张测量值
        # 选取规则：取第 0,2,4,6,8,10,12,14 帧（共8帧）
        for m_idx in range(cr):
            # 计算要编码的视频帧索引：0,2,4...14
            img_idx_to_encode = m_idx * 2
            # 核心公式：测量值 = 掩码1*帧1 + 掩码2*帧2 + ... + 掩码8*帧8
            meas_snapshot += mask[:, :, m_idx] * block_imgs_bayer[img_idx_to_encode]

        # 把生成好的这张拜尔测量值加入总列表
        all_meas_snapshots.append(meas_snapshot)

    # ------------------- 5. 保存为.mat数据集 -------------------
    # 构造要保存的字典，包含SCI重建需要的所有数据
    save_dict = {
        'Bayer_mode': np.array([[82, 71, 71, 66]], dtype=np.uint8),  # 记录是RGGB格式（ASCII码 R G G B）
        'mask_bayer': mask.astype(np.float32),                      # 用于编码的8个掩码
        'meas_bayer': np.stack(all_meas_snapshots, axis=-1).astype(np.float32),  # 最重要：拜尔测量值
        'orig': np.stack(all_orig_frames, axis=-1).astype(np.uint8),              # 原始RGB视频真值
        'orig_bayer': np.stack(all_orig_bayer_frames, axis=-1).astype(np.uint8)   # Bayer格式视频真值
    }

    # 使用scipy保存为.mat文件（MATLAB格式，方便深度学习加载）
    scio.savemat(save_path, save_dict)
    # 打印保存成功信息
    print(f"成功保存: {save_path} (包含 {num_blocks} 组 16帧数据)")


# --- 4. 主执行逻辑 ---
if __name__ == "__main__":
    # 配置区
    PARENT_IMG_DIR = r'D:\postGraduate\code\project\STFormer-init\dataset\bs_ergb\1_TEST'
    MASK_PATH = '../test_datasets/mask/bsMask8.mat'

    # 预加载
    full_mask = load_mask(MASK_PATH)
    h, w, CR = full_mask.shape  # CR 应为 8
    common_rgb2raw = get_rgb2raw(h, w)

    # 遍历子目录
    sub_dirs = [d for d in os.listdir(PARENT_IMG_DIR) if os.path.isdir(os.path.join(PARENT_IMG_DIR, d))]

    for sub_name in sub_dirs:
        target_img_dir = os.path.join(PARENT_IMG_DIR, sub_name, 'images')

        if os.path.exists(target_img_dir):
            # 创建层级目录：PARENT_IMG_DIR/场景名/sci
            final_save_dir = os.path.join(PARENT_IMG_DIR, sub_name, 'sci')
            os.makedirs(final_save_dir, exist_ok=True)

            # 拼接保存路径：文件名同子目录名
            save_path = os.path.join(final_save_dir, f"{sub_name}.mat")

            print(f"\n正在处理场景: {sub_name}")
            try:
                convert_to_16frame_sci_dataset(target_img_dir, full_mask, common_rgb2raw, save_path, cr=CR)
            except Exception as e:
                print(f"处理 {sub_name} 出错: {e}")
        else:
            print(f"跳过：{sub_name} 下未找到 images 文件夹")

    print(f"\n任务结束。所有 SCI 文件已存入各场景的 sci 文件夹: {PARENT_IMG_DIR}")
