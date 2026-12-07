import os
import glob
import numpy as np


def convert_polarity(root):
    """
    V2E的结果中p的极性是-1和1，需要将其转换为0和1
    遍历 root 下所有子目录中的 events/*.npz
    将极性 p 中所有 -1 修改为 0
    """

    # 遍历所有一级子目录
    for subdir in os.listdir(root):
        subdir_path = os.path.join(root, subdir)
        # print(subdir_path)

        if not os.path.isdir(subdir_path):
            continue

        events_dir = os.path.join(subdir_path, "events")
        if not os.path.isdir(events_dir):
            continue

        npz_files = glob.glob(os.path.join(events_dir, "*.npz"))

        for event_path in npz_files:

            data = np.load(event_path, allow_pickle=True)

            # 自动寻找极性键
            p_key = next(
                (k for k in ["p", "ps", "polarity"] if k in data.files),
                None
            )

            if p_key is None:
                print(f"跳过 {event_path}，未找到极性键")
                continue

            # 将所有数据读出来
            save_dict = {}

            for key in data.files:
                save_dict[key] = data[key]

            # 修改极性
            save_dict[p_key] = np.where(save_dict[p_key] == -1, 0, save_dict[p_key])

            # 覆盖保存
            np.savez_compressed(event_path, **save_dict)

            print(f"Processed: {event_path}")


if __name__ == "__main__":
    root = r"D:\杂\Event-init2\dataset\3_TRAINING"
    convert_polarity(root)