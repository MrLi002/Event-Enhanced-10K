import os
import shutil


def move_to_events(root):
    """
    在 root 下每个一级子文件夹中创建 events 文件夹，
    并将该子文件夹下所有文件/文件夹移动到 events 中。

    目录结构：

    root/
    ├── node1/
    │   ├── a.txt
    │   ├── b.npy
    │   └── c/
    ├── node2/
    │   ├── d.png
    │   └── e/

    执行后：

    root/
    ├── node1/
    │   └── events/
    │       ├── a.txt
    │       ├── b.npy
    │       └── c/
    ├── node2/
    │   └── events/
    │       ├── d.png
    │       └── e/
    """

    # 遍历 root 下所有一级目录
    for node in os.listdir(root):
        node_path = os.path.join(root, node)

        # 只处理文件夹
        if not os.path.isdir(node_path):
            continue

        events_path = os.path.join(node_path, "events")

        # 创建 events 文件夹
        os.makedirs(events_path, exist_ok=True)

        # 遍历 node 下所有内容
        for item in os.listdir(node_path):

            # 跳过 events 自己
            if item == "events":
                continue

            src = os.path.join(node_path, item)
            dst = os.path.join(events_path, item)

            print(f"Move: {src} -> {dst}")
            shutil.move(src, dst)


if __name__ == "__main__":
    root = r"/home/hjp/桌面/SJH/finally/events_fps25"
    move_to_events(root)