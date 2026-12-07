import numpy as np
import os
from tqdm import tqdm


def process_event_bilinear_stream(npz_path, n, width=970, height=625):
    """
    将事件流进行双线性插值处理，并将结果重构为 4N x 4 的事件列表
    """
    with np.load(npz_path) as data:
        # 1. 加载并缩放坐标 [cite: 83, 213]
        x_raw = data['x']
        y_raw = data['y']
        t_raw = data['timestamp'] if 'timestamp' in data else data['t']
        p_raw = data['polarity'] if 'polarity' in data else data['p']

        x_float = x_raw / n
        y_float = y_raw / n

        # 2. 边界过滤：为 4 邻域预留空间
        mask = (x_float >= 0) & (x_float < width - 1) & (y_float >= 0) & (y_float < height - 1)

        xf = x_float[mask]
        yf = y_float[mask]
        tf = t_raw[mask]
        pf = p_raw[mask].astype(np.float32)  # 转为浮点以计算权重

        # 3. 计算 4 邻域坐标和双线性权重 [cite: 94, 147]
        x0 = np.floor(xf).astype(np.uint16)
        y0 = np.floor(yf).astype(np.uint16)
        x1 = x0 + 1
        y1 = y0 + 1

        dx = xf - x0
        dy = yf - y0

        w00 = (1 - dx) * (1 - dy)
        w10 = dx * (1 - dy)
        w01 = (1 - dx) * dy
        w11 = dx * dy

        # 4. 事件拆分：1 个事件变为 4 个加权事件
        # 拼接坐标
        x_out = np.concatenate([x0, x1, x0, x1])
        y_out = np.concatenate([y0, y0, y1, y1])
        # 拼接时间戳（保持不变）
        t_out = np.concatenate([tf, tf, tf, tf])
        # 拼接极性（应用权重）
        p_out = np.concatenate([pf * w00, pf * w10, pf * w01, pf * w11])

    # 返回符合 N x 4 格式的四个数组 (此时长度为原来的 4 倍)
    return x_out, y_out, t_out.astype(np.uint32), p_out


# --- 批量处理逻辑 ---
# 根据你的描述，file_path 为数据集根目录
file_path = r'D:\postGraduate\code\project\STFormer-init\dataset\bs_ergb\3_TRAINING'
n_scale = 32  # 缩放因子

# 遍历子文件夹 (如 acquarium_01 等)
sub_folders = [f for f in os.listdir(file_path) if os.path.isdir(os.path.join(file_path, f))]

for sub_name in sub_folders:
    # 跳过目标根目录 'events'
    if sub_name == 'events':
        continue

    src_events_dir = os.path.join(file_path, sub_name, 'events')

    # 检查子文件夹下是否存在 events 目录
    if not os.path.exists(src_events_dir):
        continue

    # 定义目标路径：file_path/events/子文件夹名/events/
    target_dir = os.path.join(file_path, 'events', sub_name, 'events')
    os.makedirs(target_dir, exist_ok=True)

    print(f"\n正在重构事件序列: {sub_name}")

    # 获取目录下所有 npz 文件
    npz_files = [f for f in os.listdir(src_events_dir) if f.endswith('.npz')]

    for filename in tqdm(npz_files, desc="重构进度"):
        input_file = os.path.join(src_events_dir, filename)
        output_file = os.path.join(target_dir, filename)

        try:
            # 1. 处理事件流坐标
            x, y, timestamp, polarity = process_event_bilinear_stream(input_file, n_scale)

            # 2. 以指定的键名 ['x', 'y', 'timestamp', 'polarity'] 保存
            # 使用 savez_compressed 以节省磁盘空间
            np.savez_compressed(
                output_file,
                x=x,
                y=y,
                timestamp=timestamp,
                polarity=polarity
            )

        except Exception as e:
            print(f"处理文件 {filename} 时发生错误: {e}")

print("\n所有序列重构完成！")