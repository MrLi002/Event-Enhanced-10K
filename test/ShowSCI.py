import scipy.io as scio
import matplotlib.pyplot as plt
import os
import h5py
import numpy as np

plt.switch_backend('TkAgg')
plt.rcParams["axes.unicode_minus"] = False


def robust_load_mat(mat_file_path):
    """鲁棒性加载：自动识别 v7.2 和 v7.3"""
    try:
        return scio.loadmat(mat_file_path)
    except NotImplementedError:
        print("-> 检测到 v7.3 格式，正在使用 h5py 解析...")
        data = {}
        with h5py.File(mat_file_path, 'r') as f:
            for k, v in f.items():
                # 排除系统内置变量
                if k in ['#refs#', '#subsystem#']: continue
                # h5py 读取后转置以匹配 Python 习惯
                arr = np.array(v)
                if arr.ndim >= 2:
                    arr = arr.T
                data[k] = arr
        return data


def inspect_and_display_mat(path):
    if not os.path.exists(path):
        print(f"错误：找不到文件 {path}")
        return

    data = robust_load_mat(path)

    print(f"\n{'=' * 20} 文件成员报告 {'=' * 20}")
    print(f"文件: {os.path.basename(path)}")

    # 1. 打印所有变量的信息
    for key, value in data.items():
        if key.startswith('__'): continue  # 跳过元数据
        v_shape = value.shape if hasattr(value, 'shape') else "N/A"
        v_type = type(value)
        print(f"变量名: {key:<15} | 形状: {str(v_shape):<15} | 类型: {v_type}")

    print(f"{'=' * 50}\n")

    # 2. 尝试可视化所有可能的图像变量
    # 定义我们感兴趣的可视化目标键名
    target_keys = ['meas_bayer']

    for key in data.keys():
        if key not in target_keys: continue

        val = data[key]
        if not isinstance(val, np.ndarray) or val.ndim < 2: continue

        # 处理维度
        # 如果是 (H, W)
        if val.ndim == 2:
            plt.figure(figsize=(6, 6))
            plt.imshow(val, cmap='gray')
            plt.title(f"Variable: {key} (2D Image)")
            plt.axis('off')

        # 如果是 (H, W, C) 或 (C, H, W) 等
        elif val.ndim == 3:
            # 针对 SCI 特性：如果第三维很小，说明是 Snapshot；如果很大，可能是时间轴
            h, w, c = val.shape
            num_show = min(c, 5)  # 最多展示前 5 张
            fig, axes = plt.subplots(1, num_show, figsize=(num_show * 4, 4))
            if num_show == 1: axes = [axes]

            for i in range(num_show):
                axes[i].imshow(val[:, :, i], cmap='gray')
                axes[i].set_title(f"{key} - Slice {i + 1}")
                axes[i].axis('off')
            plt.suptitle(f"Variable: {key} (3D Volume, Showing first {num_show})")

        # 如果是 (3, F, H, W) - 彩色真值视频格式
        elif val.ndim == 4:
            # 展示第一帧的彩色效果 (取前三通道)
            # 注意：这里假设维度是 [3, F, H, W]
            frame = val[:, 0, :, :].transpose(1, 2, 0)  # 转为 [H, W, 3]
            # 简单归一化显示
            if frame.max() > 1: frame = frame / 255.0
            plt.figure(figsize=(6, 6))
            plt.imshow(frame)
            plt.title(f"Variable: {key} (First Color Frame)")
            plt.axis('off')

    plt.show()


if __name__ == "__main__":
    # 测试你的 Beauty_bayer.mat
    path = r'../dataset/bs_ergb/3_TRAINING/acquarium_01/sci/acquarium_01.mat'
    inspect_and_display_mat(path)


'''
文件: Beauty_bayer.mat
变量名: Bayer_mode      | 形状: (1, 4)          | 类型: <class 'numpy.ndarray'>
变量名: mask_bayer      | 形状: (512, 512, 8)   | 类型: <class 'numpy.ndarray'>
变量名: meas_bayer      | 形状: (512, 512, 4)   | 类型: <class 'numpy.ndarray'>
变量名: orig            | 形状: (512, 512, 3, 32) | 类型: <class 'numpy.ndarray'>
变量名: orig_bayer      | 形状: (512, 512, 32)  | 类型: <class 'numpy.ndarray'>

文件: mydataset.mat
变量名: meas_bayer      | 形状: (512, 512, 4)   | 类型: <class 'numpy.ndarray'>


文件: acquarium_01.mat
变量名: Bayer_mode      | 形状: (1, 4)          | 类型: <class 'numpy.ndarray'>
变量名: mask_bayer      | 形状: (624, 970, 8)   | 类型: <class 'numpy.ndarray'>
变量名: meas_bayer      | 形状: (624, 970, 5)   | 类型: <class 'numpy.ndarray'>
变量名: orig            | 形状: (624, 970, 3, 80) | 类型: <class 'numpy.ndarray'>
变量名: orig_bayer      | 形状: (624, 970, 80)  | 类型: <class 'numpy.ndarray'>
'''