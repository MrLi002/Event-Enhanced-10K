import scipy.io as sio
import numpy as np
import os


def check_mask_specs(mask_path: str) -> None:
    """
    读取.mat格式的mask文件，输出其完整规格信息
    Args:
        mask_path: mask文件路径（test_datasets/mask/random_mask.mat）
    """
    # 1. 检查文件是否存在
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask文件不存在：{mask_path}")

    # 2. 读取.mat文件
    try:
        mat_data = sio.loadmat(mask_path)
        print("=" * 50)
        print("1. .mat文件内的所有键值：")
        for key in mat_data.keys():
            # 过滤mat文件自带的默认键（如__header__、__version__、__globals__）
            if not key.startswith("__"):
                print(f"   - 有效键：{key}")
                mask_data = mat_data[key]  # 提取mask核心数据
            else:
                print(f"   - 系统键：{key} (忽略)")
        print("=" * 50)

        # 3. 输出mask核心规格
        print("2. Mask核心规格：")
        print(f"   - 数据类型：{mask_data.dtype}")
        print(
            f"   - 形状（维度）：{mask_data.shape} (H={mask_data.shape[0]}, W={mask_data.shape[1]}，若有通道则C={mask_data.shape[2] if len(mask_data.shape) > 2 else 1})")
        print(f"   - 维度数：{len(mask_data.shape)}D")
        print(f"   - 数据范围：最小值={np.min(mask_data)}, 最大值={np.max(mask_data)}")
        print(f"   - 唯一值：{np.unique(mask_data)} (mask常见值为0/1，0表示遮挡，1表示有效)")
        print(f"   - 非零元素占比：{(np.count_nonzero(mask_data) / mask_data.size) * 100:.2f}%")
        print(f"   - 是否为二值mask：{np.all(np.isin(mask_data, [0, 1]))}")
        print("=" * 50)

        # 4. 可选：输出前几行前几列的具体值（便于直观查看）
        print("3. Mask前10x10区域的值（示例）：")
        h_slice = slice(0, min(10, mask_data.shape[0]))
        w_slice = slice(0, min(10, mask_data.shape[1]))
        print(mask_data[h_slice, w_slice])

        # 假设 mask_data 的 shape 为 (624, 970, 8)
        # 在通道维度 (axis=2) 上求最大值（等效于逻辑或）
        combined = np.max(mask_data, axis=2)

        # 判断是否全为 1
        is_fully_transparent = np.all(combined == 1.0)

        # 计算透光率百分比
        transparency_rate = np.mean(combined) * 100

        print(f"是否全透: {is_fully_transparent}")
        print(f"实际合成透光率: {transparency_rate:.2f}%")

    except Exception as e:
        raise RuntimeError(f"读取/解析mask文件失败：{str(e)}")


if __name__ == "__main__":
    # 配置mask文件路径
    mask_file_path = r"D:\postGraduate\code\test\Event-init6\test_datasets\mask\bsMask8.mat"
    # mask_file_path = "../test_datasets/mask/mid_color_mask.mat"
    # mask_file_path = "D:\\postGraduate\\code\\project\\STFormer-main\\test_datasets\\mask\\random_mask.mat"

    # 执行mask规格检查
    try:
        check_mask_specs(mask_file_path)
        print("\n✅ Mask规格检查完成！")
    except Exception as e:
        print(f"\n❌ 错误：{str(e)}")


'''
1. .mat文件内的所有键值：
   - 系统键：__header__ (忽略)
   - 系统键：__version__ (忽略)
   - 系统键：__globals__ (忽略)
   - 有效键：mask
==================================================
2. Mask核心规格：
   - 数据类型：float32
   - 形状（维度）：(624, 970, 8) (H=624, W=970，若有通道则C=8)
   - 维度数：3D
   - 数据范围：最小值=0.0, 最大值=1.0
   - 唯一值：[0. 1.] (mask常见值为0/1，0表示遮挡，1表示有效)
   - 非零元素占比：50.00%
   - 是否为二值mask：True
'''