import numpy as np
import cv2
import os

# 定义 BS_ERGB 数据集的标准尺寸
FRAME_WIDTH = 970
FRAME_HEIGHT = 625


def convert_and_fix_event_pixels(data, upper_limit, fix_overflows=True):
    """
    按照你提供的逻辑修复坐标：处理32倍缩放和16位溢出
    """
    data = data.astype(np.int32)
    # 查找超过 32 倍上限的值（溢出点）
    overflow_indices = np.where(data > upper_limit * 32)
    num_overflows = overflow_indices[0].shape[0]

    if fix_overflows and num_overflows > 0:
        # 还原 16 位无符号数溢出导致的错误
        data[overflow_indices] = data[overflow_indices] - 65536

    # 缩回真实像素单位并取整
    data = data / 32.0
    data = np.rint(data).astype(np.int16)

    # 限制在图像边界内
    data = np.clip(data, 0, upper_limit)
    return data


def visualize_npz_events(file_path):
    # 1. 加载 .npz 文件
    if not os.path.exists(file_path):
        print(f"错误：找不到文件 {file_path}")
        return

    data = np.load(file_path)

    # 检查键名，确保兼容性
    x_raw = data['x']
    y_raw = data['y']
    p = data['polarity']  # 假设极性存为 'p'，如果是 'polarity' 请自行修改

    # 2. 执行修复逻辑
    # 这里的 upper_limit 分别对应 宽-1 和 高-1
    x_fixed = convert_and_fix_event_pixels(x_raw, FRAME_WIDTH - 1)
    y_fixed = convert_and_fix_event_pixels(y_raw, FRAME_HEIGHT - 1)

    # 3. 创建画布 (BGR格式，初始化为黑色或灰色)
    # 使用灰色背景 [128, 128, 128] 可以让红色和蓝色更显眼
    vis_img = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 40, dtype=np.uint8)

    # 4. 按照极性进行画图
    # 1 为蓝色 (BGR: [255, 0, 0])
    # 0 为红色 (BGR: [0, 0, 255])

    # 优化绘制：使用掩码批量操作提高速度
    mask_1 = (p == 1)
    mask_0 = (p == 0)

    # 绘制极性为 1 的点 (蓝色)
    vis_img[y_fixed[mask_1], x_fixed[mask_1]] = [255, 0, 0]
    # 绘制极性为 0 的点 (红色)
    vis_img[y_fixed[mask_0], x_fixed[mask_0]] = [0, 0, 255]

    # 5. 展示结果
    print(f"正在展示文件: {os.path.basename(file_path)}")
    print(f"总计事件数: {len(p)}")
    print("操作说明：按下键盘【任意键】关闭窗口。")

    cv2.imshow('BS-ERGB Fixed Events (1:Blue, 0:Red)', vis_img)
    cv2.waitKey(0)  # 手动关闭
    cv2.destroyAllWindows()


# --- 运行测试 ---
# 替换为你实际的 .npz 文件路径
test_npz = r'H:\LJH\bs_ergb\1_TEST\pen_03\events\000045.npz'
visualize_npz_events(test_npz)