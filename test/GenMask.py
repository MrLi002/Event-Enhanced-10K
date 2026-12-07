import numpy as np
import scipy.io as sio
import os


def generate_and_save_mask(H, W, Cr=8, save_dir='../test_datasets/mask', filename='bsMask8_ori'):
    """
    生成随机二值掩膜并保存为 .mat 文件
    Args:
        H (int): 掩膜高度
        W (int): 掩膜宽度
        Cr (int): 压缩率 (帧数)
        save_dir (str): 存放目录
        filename (str): 文件名
    """
    # 1. 确保目录存在
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print(f"创建目录: {save_dir}")

    # 2. 生成随机二值掩膜 (0 或 1)
    # 根据 common practice，形状通常为 (H, W, Cr)
    mask = np.random.randint(0, 2, (H, W, Cr)).astype(np.float32)

    # 打印掩膜信息，确认规格
    print(f"生成掩膜规格:")
    print(f"- 形状: {mask.shape}")
    print(f"- 数据类型: {mask.dtype}")
    print(f"- 非零元素占比: {np.mean(mask) * 100:.2f}%")

    # 3. 保存为 .mat 文件
    # 在 .mat 文件中，变量名设为 'mask'，这是代码库加载时的默认键名
    save_path = os.path.join(save_dir, f"{filename}.mat")
    sio.savemat(save_path, {'mask': mask})

    print(f"掩膜已成功保存至: {save_path}")


if __name__ == "__main__":
    # 在主函数中定义 H 和 W
    H = 625
    W = 970
    Cr = 8  # 默认压缩率

    generate_and_save_mask(H, W, Cr)