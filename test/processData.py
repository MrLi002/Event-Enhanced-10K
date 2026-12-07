import shutil
from pathlib import Path


def organize_event_enhanced_dataset(base_path):
    """
    整理数据集结构，将事件和图片对齐，统一存放在 base_path/data 文件夹内，
    并重命名文件：仅保留原文件名的后六位。

    示例:
    0000000000.npz -> 000000.npz
    00000000.png   -> 000000.png
    """
    root = Path(base_path)
    event_src_root = root / "events_fps25"
    image_src_root = root / "output_fps25"
    data_root = root / "data"

    if not event_src_root.exists() or not image_src_root.exists():
        print("错误：找不到指定的源文件夹 'events_fps25' 或 'output_fps25'。")
        return

    scenes = [d.name for d in event_src_root.iterdir() if d.is_dir()]

    for scene in scenes:
        print(f"正在整理场景并重命名文件: {scene}...")

        target_event_dir = data_root / scene / "events"
        target_image_dir = data_root / scene / "images"

        target_event_dir.mkdir(parents=True, exist_ok=True)
        target_image_dir.mkdir(parents=True, exist_ok=True)

        # --- 处理事件文件 ---
        curr_event_src = event_src_root / scene
        if curr_event_src.exists():
            for ev_file in curr_event_src.glob("*"):
                if ev_file.is_file():
                    # ev_file.stem 获取不带后缀的文件名
                    # 取后六位，再拼回原始后缀 .npz
                    new_name = ev_file.stem[-6:] + ev_file.suffix
                    shutil.move(str(ev_file), str(target_event_dir / new_name))

        # --- 处理图片文件 ---
        curr_image_src = image_src_root / scene / "imgs"
        if curr_image_src.exists():
            for img_file in curr_image_src.glob("*"):
                if img_file.is_file():
                    # img_file.stem 获取不带后缀的文件名
                    # 取后六位，再拼回原始后缀 .png
                    new_name = img_file.stem[-6:] + img_file.suffix
                    shutil.move(str(img_file), str(target_image_dir / new_name))
        else:
            print(f"警告：场景 {scene} 缺失图片源目录 {curr_image_src}")

    print(f"\n整理与重命名完成！所有数据已存放在: {data_root}")


if __name__ == "__main__":
    # 替换为你的数据集实际路径
    DATASET_PATH = "./your_data_path"
    organize_event_enhanced_dataset(DATASET_PATH)