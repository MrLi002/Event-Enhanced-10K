import os.path

import cv2
import numpy as np

from cacti.utils.event import representation, unet, event  # 导入相关模块



if __name__ == '__main__':

    # ====================== 你的事件文件路径 ======================
    # event_path = r"H:\LJH\bs_ergb\1_TEST\basket_09\events\000033.npz"
    event_path = r'D:\postGraduate\dataset\bsergb\acquarium_04\events\000000.npz'
    # event_path = r"H:\LJH\bs_ergb\1_TEST\basket_09\events\000020.npz"
    # event_path = r"H:\LJH\bs_ergb\1_TEST\basket_09\events\000035.npz"

    # ====================读取原数据
    # 加载 npz 文件
    data = np.load(event_path, allow_pickle=True)

    # 查看包含哪些键
    print("Keys:", data.files)

    # 使用生成器表达式在文件键名中依次匹配 "t", "ts", "timestamp"，找到第一个匹配项并返回
    t_key = next((k for k in ["t", "ts", "timestamp"] if k in data.files), None)

    # 2. 动态探测极性（p）的键名
    # 同上，在文件中寻找代表极性的键名，如 "p", "ps" 或 "polarity"
    p_key = next((k for k in ["p", "ps", "polarity"] if k in data.files), None)

    # 读取数据
    x = data["x"]
    y = data["y"]
    t = data[t_key]
    p = data[p_key]

    # 输出表头
    print(f"{'x':<10}{'y':<10}{'t':<18}{'p':<6}")
    print("-" * 50)

    # 输出前10条事件
    num = min(50, len(x))
    for i in range(num):
        print(f"{x[i]:<10}{y[i]:<10}{t[i]:<18}{p[i]:<6}")








    # ====================读取处理后的数据
    e=event.EventSequence.from_npz_files([event_path],image_height=625, image_width=970)
    print("e.shape():",e.shape())

    print(e.is_self_consistent())
    # 1. 提取前 10 行数据
    raw_data = e._features[:10]

    # 2. 打印表头 (设置与下方数据相同的对齐宽度)
    # < 左对齐, 10 宽度
    print(f"\n{'x':<10} {'y':<10} {'t':<15} {'p':<5}")
    print("-" * 45)

    # 3. 循环打印并对齐
    for row in raw_data:
        x = int(row[0])
        y = int(row[1])
        t = round(row[2], 1)
        p = int(row[3])

        # 使用 f-string 格式化：
        # :<10 表示左对齐，占 10 个字符位
        # :<15.1f 表示浮点数左对齐，占 15 位，保留 1 位小数
        print(f"{x:<10} {y:<10} {t:<15.1f} {p:<5}")


    # 统计x/y的极值和范围
    x_min, x_max = e.min_x(), e.max_x()
    y_min, y_max = e.min_y(), e.max_y()
    x_range = x_max  - x_min
    y_range = y_max - y_min

    print(f"x范围：[{x_min:.0f}, {x_max:.0f}]，跨度：{x_range:.0f}")
    print(f"y范围：[{y_min:.0f}, {y_max:.0f}]，跨度：{y_range:.0f}")


