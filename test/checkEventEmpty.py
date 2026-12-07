import os
import numpy as np
from tqdm import tqdm


def check_event_files(parent_dir):
    """
    查询父目录下所有子目录中 events 文件夹内的 .npz 文件是否含有数据
    """
    empty_files = []
    total_files = 0

    # 遍历父目录下的所有子目录
    sub_dirs = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]

    print(f"正在扫描父目录: {parent_dir}")

    for sub_dir in tqdm(sub_dirs, desc="处理子目录"):
        event_dir = os.path.join(parent_dir, sub_dir, "events")

        if not os.path.exists(event_dir):
            # print(f"跳过：{sub_dir} 中不存在 events 文件夹")
            continue

        # 获取所有 .npz 文件
        event_files = [f for f in os.listdir(event_dir) if f.endswith('.npz')]

        for f_name in event_files:
            total_files += 1
            file_path = os.path.join(event_dir, f_name)

            try:
                # 加载 npz 文件
                data = np.load(file_path)

                # 通常事件数据存储在名为 'event' 或 'events' 的键中
                # 如果不确定键名，可以检查 data.files
                first_key = data.files[0] if len(data.files) > 0 else None

                if first_key is None:
                    empty_files.append((file_path, "没有键值对"))
                    continue

                events = data[first_key]

                # 检查数据行数是否为 0
                if events.shape[0] == 0:
                    empty_files.append((file_path, "事件数量为 0"))

            except Exception as e:
                empty_files.append((file_path, f"无法读取文件: {str(e)}"))

    # 输出统计结果
    print("\n" + "=" * 50)
    print(f"扫描完成！总计检查文件数: {total_files}")

    if len(empty_files) > 0:
        print(f"发现异常/空文件数: {len(empty_files)}")
        print("-" * 50)
        for path, reason in empty_files:
            print(f"异常文件: {path} | 原因: {reason}")
    else:
        print("未发现空文件，所有 .npz 文件均含有数据。")
    print("=" * 50)


if __name__ == "__main__":
    # 请将此处替换为您的数据集父目录路径
    # 例如：r'D:\datasets\davis_data'
    DATA_PARENT_DIR = r'H:\LJH\bs_ergb\1_TEST'

    if os.path.exists(DATA_PARENT_DIR):
        check_event_files(DATA_PARENT_DIR)
    else:
        print("错误：指定的父目录路径不存在。")