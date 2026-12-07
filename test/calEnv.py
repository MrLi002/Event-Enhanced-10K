from pathlib import Path
from typing import Dict, List, Set


def extract_scene_name(directory_name: str) -> str:
    """
    从子目录名称中提取场景名称。

    例如：
        classroom_01       -> classroom
        indoor_room_02     -> indoor_room
        outdoor_street_10  -> outdoor_street

    默认最后一个下划线后的内容是无关编号。
    """
    if "_" not in directory_name:
        # 没有下划线时，将完整目录名作为场景名。
        return directory_name

    scene_name, _ = directory_name.rsplit("_", 1)
    return scene_name


def collect_scenes(root_path: str) -> Dict[str, List[str]]:
    """
    遍历根目录下的一级子目录，按照场景名称进行分组。

    返回格式：
    {
        "scene1": ["scene1_01", "scene1_02"],
        "scene2": ["scene2_01"]
    }
    """
    root = Path(root_path)

    if not root.exists():
        raise FileNotFoundError(f"路径不存在：{root}")

    if not root.is_dir():
        raise NotADirectoryError(f"传入路径不是目录：{root}")

    scene_groups: Dict[str, List[str]] = {}

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue

        scene_name = extract_scene_name(child.name)

        if not scene_name:
            print(f"警告：无法解析目录名称，已跳过：{child.name}")
            continue

        scene_groups.setdefault(scene_name, []).append(child.name)

    return scene_groups


def compare_train_test_scenes(train_root: str, test_root: str) -> None:
    """
    统计并比较训练集和测试集中的场景。
    """
    train_scene_groups = collect_scenes(train_root)
    test_scene_groups = collect_scenes(test_root)

    train_scenes: Set[str] = set(train_scene_groups)
    test_scenes: Set[str] = set(test_scene_groups)

    # 训练集和测试集共有的场景。
    common_scenes = train_scenes & test_scenes

    # 仅存在于训练集中的场景。
    train_only_scenes = train_scenes - test_scenes

    # 仅存在于测试集中的场景。
    test_only_scenes = test_scenes - train_scenes

    print("=" * 60)
    print("场景统计结果")
    print("=" * 60)

    print(f"训练集子目录数量：{sum(map(len, train_scene_groups.values()))}")
    print(f"训练集场景种类数：{len(train_scenes)}")

    print(f"测试集子目录数量：{sum(map(len, test_scene_groups.values()))}")
    print(f"测试集场景种类数：{len(test_scenes)}")

    print(f"训练集与测试集重合场景数：{len(common_scenes)}")

    print("\n训练集包含的场景：")
    for scene in sorted(train_scenes):
        directories = train_scene_groups[scene]
        print(f"  {scene}: {len(directories)} 个目录")

    print("\n测试集包含的场景：")
    for scene in sorted(test_scenes):
        directories = test_scene_groups[scene]
        print(f"  {scene}: {len(directories)} 个目录")

    print("\n训练集和测试集重合的场景：")
    if common_scenes:
        for scene in sorted(common_scenes):
            print(
                f"  {scene}: "
                f"训练集 {len(train_scene_groups[scene])} 个目录，"
                f"测试集 {len(test_scene_groups[scene])} 个目录"
            )
    else:
        print("  没有重合场景")

    print("\n仅训练集包含的场景：")
    if train_only_scenes:
        for scene in sorted(train_only_scenes):
            print(f"  {scene}")
    else:
        print("  无")

    print("\n仅测试集包含的场景：")
    if test_only_scenes:
        for scene in sorted(test_only_scenes):
            print(f"  {scene}")
    else:
        print("  无")


if __name__ == "__main__":
    # 修改为实际训练集和测试集地址。
    train_dataset_root = r"H:\LJH\bs_ergb\3_TRAINING"
    test_dataset_root = r"H:\LJH\bs_ergb\1_TEST"

    compare_train_test_scenes(
        train_root=train_dataset_root,
        test_root=test_dataset_root,
    )