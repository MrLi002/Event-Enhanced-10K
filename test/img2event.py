import numpy as np
import cv2
import os


def images_to_events(img1, img2, threshold=0.2):
    """
    将两张图片转换为模拟事件
    img1, img2: 输入的灰度图 (0-255)
    threshold: 激活阈值 C (对数空间)
    """
    eps = 1e-3
    f1 = img1.astype(np.float32) / 255.0 + eps
    f2 = img2.astype(np.float32) / 255.0 + eps

    log_f1 = np.log(f1)
    log_f2 = np.log(f2)
    delta_log = log_f2 - log_f1

    pos_mask = delta_log >= threshold
    neg_mask = delta_log <= -threshold

    pos_y, pos_x = np.where(pos_mask)
    neg_y, neg_x = np.where(neg_mask)

    # 合并结果 (x, y, p)
    events_pos = np.column_stack((pos_x, pos_y, np.ones_like(pos_x)))
    events_neg = np.column_stack((neg_x, neg_y, np.zeros_like(neg_x))) # 极性由 -np.ones 改为 np.zeros，即为 0
    events = np.vstack((events_pos, events_neg))

    return events, delta_log


# --- 配置路径 ---
img_a_path = r'H:\LJH\bs_ergb\1_TEST\street_crossing_08\images\000347.png'
img_b_path = r'H:\LJH\bs_ergb\1_TEST\street_crossing_08\images\000348.png'
save_dir = r'H:\LJH\temp\street_crossing_08\event_sim'

# 1. 确保保存目录存在
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
    print(f"创建目录: {save_dir}")

# 加载图片
img_a = cv2.imread(img_a_path, cv2.IMREAD_GRAYSCALE)
img_b = cv2.imread(img_b_path, cv2.IMREAD_GRAYSCALE)

if img_a is not None and img_b is not None:
    # 2. 生成模拟事件
    event_list, _ = images_to_events(img_a, img_b, threshold=0.15)

    # 3. 准备保存的数据格式 (x, y, p, t)
    # 提取文件名（不含后缀），如 '000011'
    base_name = os.path.splitext(os.path.basename(img_a_path))[0]
    save_path = os.path.join(save_dir, f"{base_name}.npz")

    # 分解数组
    x = event_list[:, 0].astype(np.float32)
    y = event_list[:, 1].astype(np.float32)
    p = event_list[:, 2].astype(np.int8)
    # 由于是两帧之间生成的，模拟一个 dummy 时间戳（全为 0 或线性分布）
    # 这里设为全 0 以保持数据结构完整
    t = np.zeros_like(x, dtype=np.float64)

    # 4. 存为 .npz 文件
    # 使用 savez_compressed 可以显著减小文件体积
    np.savez_compressed(save_path, x=x, y=y, p=p, t=t)
    print(f"成功保存事件数据至: {save_path}")
    print(f"事件数量: {len(x)}")

    # --- 可视化检查 ---
    height, width = img_a.shape
    vis_img = np.full((height, width, 3), 128, dtype=np.uint8)
    for i in range(len(x)):
        ix, iy, ip = int(x[i]), int(y[i]), int(p[i])
        if ip == 1:
            vis_img[iy, ix] = [0, 0, 255]
        else:
            vis_img[iy, ix] = [255, 0, 0]

    cv2.imshow('Simulated Events Check', vis_img)
    cv2.waitKey(0)  # 等待用户按键关闭
    cv2.destroyAllWindows()
else:
    print("错误：无法读取图片，请检查路径。")