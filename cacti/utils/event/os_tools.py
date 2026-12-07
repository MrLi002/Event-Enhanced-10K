import glob
import os

def make_glob_filename_iterator(file_template):
    # 使用 glob 库根据提供的路径模板（如 *.npz）匹配所有符合条件的文件路径。
    # sorted 函数确保返回的文件路径列表是按名称字母/数字顺序排列的。
    return sorted(glob.glob(file_template))

def find_leaf_folders(root_folder):
    """
    寻找并返回所有“叶子节点”文件夹的列表。
    “叶子节点”定义为：非隐藏且内部不包含其他非隐藏子文件夹的文件夹。
    """
    leaf_folders = []
    # 使用 os.walk 递归遍历根目录下所有的文件夹、子文件夹。
    for sequence_folder, child_folders, _ in os.walk(root_folder):
        # 如果当前文件夹是以 "." 开头的隐藏目录，则跳过不处理。
        if os.path.basename(sequence_folder)[0] == ".":
            continue
        # 过滤掉子文件夹列表中的隐藏目录，确保不统计隐藏文件夹。
        child_folders = [
            child_folder for child_folder in child_folders if child_folder[0] != "."
        ]
        # 如果过滤后当前文件夹没有子文件夹了，说明它是最深层的“叶子”，将其加入列表。
        if not child_folders:
            leaf_folders.append(sequence_folder)
    return leaf_folders


def find_files_by_template(folder, file_template, is_recursive=False):
    """
    返回与模板匹配的文件列表。
    可以指定是否开启递归模式搜索所有子文件夹。
    """
    if is_recursive:
        # 如果是递归模式，使用 '**' 匹配符和 recursive=True 查找无限层级的子文件夹。
        return sorted(glob.glob(os.path.join(folder, '**', file_template), recursive=True))
    # 如果非递归，仅在当前文件夹下进行匹配。
    return sorted(glob.glob(os.path.join(folder, file_template)))


def make_filename_iterator(filename_template):
    """
    返回一个基于索引递增的文件名生成器（Iterator）。
    参数 filename_template：包含索引格式化的完整路径，例如 '/path/to/file/{:d}.npz'。
    """
    index = 0
    # 将当前的索引（0, 1, 2...）填入模板中。
    filename = filename_template.format(index)
    # 只要该索引对应的文件在磁盘上存在，就进入循环。
    while os.path.isfile(filename):
        # 将当前存在的文件路径产出（yield）。
        yield filename
        # 索引自增 1，继续检查下一个序号的文件。
        index += 1
        filename = filename_template.format(index)


def list_to_file(filename, lst):
    """将列表中的每一项作为文件的一行进行保存。"""
    # 处理列表元素：除了最后一项，其他项都在末尾统一加上换行符 "\n"，并去除原有的重复换行。
    lst = [item.rstrip("\n") + "\n" for item in lst[:-1]] + [lst[-1].rstrip("\n")]
    # 以写入模式（"w"）打开文件。
    with open(filename, "w") as f:
        # 将处理好的字符串列表一次性写入文件。
        f.writelines(lst)


def file_to_list(filename):
    """读取文件的每一行并存入列表，同时去除行尾的换行符。"""
    with open(filename) as f:
        # 遍历文件的每一行，使用 rstrip("\n") 去掉换行符。
        examples_list = [line.rstrip("\n") for line in f.readlines()]
    return examples_list
