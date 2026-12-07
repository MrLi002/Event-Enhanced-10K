import os

import cv2
import numpy as np
import tqdm
import torch as th
from PIL import Image

from . import os_tools, unet, representation  # , visualization_tools

TIMESTAMP_COLUMN = 2
X_COLUMN = 0
Y_COLUMN = 1
POLARITY_COLUMN = 3


def save_events(events, file):
    """Save events to ".npy" file.
    # 函数定义：将事件数据保存到指定文件中（注：注释写的是.npy，但实际代码存的是.npz）。

    In the "events" array columns correspond to: x, y, timestamp, polarity.
    # 文档说明：输入的 events 数组列顺序必须固定为：x坐标, y坐标, 时间戳, 极性。

    We store:
    (1) x,y coordinates with uint16 precision.
    # 存储策略1：将 x, y 坐标转换为 16 位无符号整数（uint16），最大支持 65535 的分辨率。
    (2) timestamp with float32 precision.
    # 存储策略2：时间戳使用 32 位浮点数（float32）存储，平衡精度与空间。
    (3) polarity with binary precision, by converting it to {0,1} representation.
    # 存储策略3：极性转换为二进制表示（0 或 1），并以布尔值（bool）存储以极大节省空间。

    """
    # 检查 x 坐标列是否越界：必须在 uint16 的表示范围 [0, 65535] 内
    if (0 > events[:, X_COLUMN]).any() or (events[:, X_COLUMN] > 2 ** 16 - 1).any():
        raise ValueError("Coordinates should be in [0; 2**16-1].")

    # 检查 y 坐标列是否越界：同样必须在 uint16 的表示范围 [0, 65535] 内
    if (0 > events[:, Y_COLUMN]).any() or (events[:, Y_COLUMN] > 2 ** 16 - 1).any():
        raise ValueError("Coordinates should be in [0; 2**16-1].")

    # 检查极性列的值是否合法：必须是 -1（亮度变暗）或 1（亮度变亮）
    if ((events[:, POLARITY_COLUMN] != -1) & (events[:, POLARITY_COLUMN] != 1)).any():
        raise ValueError("Polarity should be in {-1,1}.")

    # 深度拷贝一份事件数据，避免修改原始输入数组
    events = np.copy(events)

    # 将二维数组按列水平切割成四个独立的列向量：x, y, timestamp, polarity
    x, y, timestamp, polarity = np.hsplit(events, events.shape[1])

    # 将极性从 {-1, 1} 映射到 {0, 1}：公式为 ((-1)+1)/2 = 0, ((1)+1)/2 = 1
    # polarity = (polarity + 1) / 2

    # 使用 savez 函数保存为压缩的 numpy 字典格式
    np.savez(
        file,
        x=x.astype(np.uint16),  # 将 x 强转为 uint16 类型存储
        y=y.astype(np.uint16),  # 将 y 强转为 uint16 类型存储
        timestamp=timestamp.astype(np.float32),  # 将时间戳转为 float32 类型存储
        polarity=polarity.astype(np.bool),  # 将 0/1 映射转为布尔值存储（最节省空间）
    )

# 在 timelens/common/events.py 文件末尾修改/添加以下函数
def flip_events_horizontally(event_sequence):
    """水平翻转事件坐标"""
    # 调用类内部已有的方法，避免属性名拼写错误
    event_sequence.flip_horizontally()

def flip_events_vertically(event_sequence):
    """垂直翻转事件坐标"""
    # 调用类内部已有的方法，避免属性名拼写错误
    event_sequence.flip_vertically()


def load_events(file):
    """
    加载 ".npz" 格式的事件文件。
    支持多种键名（t/timestamp, p/polarity），并自动处理极性转换。
    """
    # 使用 numpy 的 load 函数打开磁盘上的 .npz 压缩包；allow_pickle=True 允许加载复杂的对象
    tmp = np.load(file, allow_pickle=True)

    # 1. 动态探测时间戳（t）的键名
    # 使用生成器表达式在文件键名中依次匹配 "t", "ts", "timestamp"，找到第一个匹配项并返回
    t_key = next((k for k in ["t", "ts", "timestamp"] if k in tmp), None)

    # 2. 动态探测极性（p）的键名
    # 同上，在文件中寻找代表极性的键名，如 "p", "ps" 或 "polarity"
    p_key = next((k for k in ["p", "ps", "polarity"] if k in tmp), None)

    # 3. 安全检查：如果缺少核心字段（时间或极性），抛出错误
    # 如果找不到对应的时间键或极性键，则提示文件格式不兼容并打印出该文件实际拥有的所有键名
    if t_key is None or p_key is None:
        raise KeyError(
            f"文件 {file} 格式不兼容。\n"
            f"需要：x, y, (t 或 timestamp), (p 或 polarity)\n"
            f"实际包含的键：{list(tmp.keys())}"
        )

    # 4. 提取数据并进行类型转换与变形
    # 提取 x 坐标并转为 64 位浮点数，同时强行展平为一维数组（-1 代表自动计算长度）
    x = tmp["x"].astype(np.float64).reshape((-1,))
    # 提取 y 坐标并转为 64 位浮点数，同时展平为一维数组
    y = tmp["y"].astype(np.float64).reshape((-1,))
    # 提取探测到的时间戳数据并转为 64 位浮点数，展平为一维数组
    timestamp = tmp[t_key].astype(np.float64).reshape((-1,))
    # 提取探测到的极性数据，转为 32 位浮点数并展平，同时将 {0, 1} 范围映射到 {-1, 1}
    # 计算逻辑：0 * 2 - 1 = -1; 1 * 2 - 1 = 1
    # polarity = tmp[p_key].astype(np.float32).reshape((-1,))
    polarity = tmp[p_key].astype(np.float32).reshape((-1,)) * 2 - 1

    # x = (2 * 970 * x) // 62000  # Since the authors did not provide necessary information about scaling these numbers are carefully detemined by others.
    # y = (630 * y) // 20460

    x=x//32
    y=y//32

    # w=970
    # h=625
    # x = x / (19968 * w / h) * (w - 1)
    # y = y / 19968 * (h - 1)

    # 6. 将四个一维数组在最后一个维度（列方向）堆叠在一起
    # 最终生成一个形状为 [N, 4] 的二维矩阵，每一行代表一个事件 (x, y, t, p)
    events = np.stack((x, y, timestamp, polarity), axis=-1)

    # 返回构建好的事件矩阵
    return events


class EventJITSequenceIterator(object):
    """JIT loading"""
    # 类定义：这是一个“即时加载”的事件序列迭代器。
    # 它的作用是：只有在真正需要某个文件的数据时，才去磁盘读取。

    def __init__(self, filenames):
        # 构造函数：初始化时接收一个包含多个文件路径的列表（filenames）。
        self.filenames = filenames
        # 将文件路径列表保存在实例属性中，方便后续读取。

    def __len__(self):
        # 定义长度：返回该迭代器管理的文件总数。
        # 使得你可以直接调用 len(iterator) 来获取文件数量。
        return len(self.filenames)

    def __getitem__(self, index):
        # 定义索引访问：支持像列表一样使用 iterator[index] 取值。
        # 当你访问某个索引时，它会实时调用 load_events 函数去读取对应的 .npz 文件。
        return load_events(self.filenames[index])

    def __iter__(self):
        # 定义迭代行为：支持在 for 循环中使用（例如：for events in iterator:）。
        for filename in self.filenames:
            # 遍历文件路径列表。
            features = load_events(filename)
            # 实时从磁盘读取当前循环到的文件内容。
            yield features
            # 使用 yield 关键字将读取到的数据“产出”，使其成为一个生成器。
            # 这样做的好处是：处理完当前文件后，内存可以被释放，再去读下一个。


class EventJITSequence(object):
    """JIT File Sequential Reader"""

    # 类定义：即时文件顺序读取器。专门用于处理被分割成多个文件的事件序列。

    def __init__(self, filenames, height, width):
        # 构造函数：接收文件路径列表、图像高度和宽度。
        self._evseq = EventJITSequenceIterator(filenames)
        # 初始化内部迭代器，负责从磁盘按需加载单个文件。
        self._image_height = height
        # 记录传感器的像素高度。
        self._image_width = width
        # 记录传感器的像素宽度。

    def make_sequential_iterator(self, timestamps):
        # 核心方法：根据传入的一组时间戳，生成一个产生连续 EventSequence 对象的迭代器。
        ev_seq_iter = iter(self._evseq)
        # 获取底层文件的迭代器。
        curbuf = next(ev_seq_iter)
        # 从磁盘加载第一个文件的数据到缓冲区 curbuf 中。

        # 遍历相邻的时间戳对（[T0, T1], [T1, T2]...），提取每个时间段内的事件。
        for start_timestamp, end_timestamp in zip(timestamps[:-1], timestamps[1:]):
            events = []
            # 创建临时列表，用于存放属于当前时间段的所有事件片段。

            # 寻找起始事件：如果当前缓冲区为空或其最后一条数据的时间仍小于索要的开始时间。
            while not len(curbuf) or curbuf[-1, 2] < start_timestamp:
                curbuf = next(ev_seq_iter)
                # 跳过该文件，加载下一个文件。

            # 在当前缓冲区中定位开始时间的确切索引位置（使用二分查找）。
            start_index = np.searchsorted(curbuf[:, 2], start_timestamp, side='right')
            # 将该缓冲区中从起始索引到末尾的数据加入 events 列表。
            events.append(curbuf[start_index:])
            # 缓冲区已部分消耗，加载下一个文件以寻找结束时间。
            curbuf = next(ev_seq_iter)

            # 寻找结束事件：如果当前文件的时间还没覆盖到所需的结束时间。
            while not len(curbuf) or curbuf[-1, 2] < end_timestamp:
                events.append(curbuf)
                # 将整个文件的事件都存入列表。
                curbuf = next(ev_seq_iter)
                # 继续加载下一个文件。

            # 在当前缓冲区中定位结束时间的确切索引。
            end_index = np.searchsorted(curbuf[:, 2], end_timestamp, side='right')
            # 将该缓冲区中从开头到结束索引的数据存入列表。
            events.append(curbuf[:end_index])
            # 重要：保留该缓冲区中剩余的数据（供下一个时间段提取使用）。
            curbuf = curbuf[end_index:]

            # 将收集到的所有事件片段合并成一个完整的 [N, 4] 矩阵。
            features = np.concatenate(events)

            # 产出一个封装好的 EventSequence 对象，代表这个完整的时间窗口。
            yield EventSequence(
                features=features,
                image_height=self._image_height,
                image_width=self._image_width,
                start_time=start_timestamp,
                end_time=end_timestamp,
            )

    @classmethod
    def from_folder(
            cls, folder, image_height, image_width, event_file_template="{:06d}.npz"
    ):
        # 类方法：便捷地从文件夹路径直接创建 EventJITSequence 实例。
        # 使用 glob 模式根据模板（如 000000.npz）生成文件路径迭代器。
        filename_iterator = os_tools.make_glob_filename_iterator(
            os.path.join(folder, event_file_template)
        )
        # 将迭代器转换为列表。
        filenames = [filename for filename in filename_iterator]
        # 调用构造函数并返回实例。
        return cls(filenames, image_height, image_width)


class EventSequence(object):
    """按从旧到新的顺序存储事件序列。"""

    def __init__(
        self, features, image_height, image_width, start_time=None, end_time=None
    ):
        """
        构造函数。
        Args:
            features: [N, 4] 的 numpy 数组，列分别为 (x, y, timestamp, polarity)。
            image_height, image_width: 传感器分辨率（高度和宽度）。
            start_time, end_time: 该序列的开始和结束时间。若不提供，则从事件中推断。
        """
        self._features = features  # 存储核心事件矩阵
        self._image_width = image_width  # 记录传感器宽度
        self._image_height = image_height  # 记录传感器高度
        # 如果未指定开始时间，则取第一条事件的时间戳\
        # 安全获取开始时间（空事件时返回 0.0）
        if start_time is not None:
            self._start_time = start_time
        else:
            self._start_time = features[0, TIMESTAMP_COLUMN] if features.shape[0] > 0 else 0.0

        # 安全获取结束时间（空事件时返回 0.0）
        if end_time is not None:
            self._end_time = end_time
        else:
            self._end_time = features[-1, TIMESTAMP_COLUMN] if features.shape[0] > 0 else 0.0

    def __len__(self):
        # 返回序列中事件的总数（矩阵的行数）
        return self._features.shape[0]

    def is_self_consistent(self):
        # 自检函数：验证坐标是否越界、时间是否递增、极性是否合法以及时间是否在声明范围内
        return (
            self.are_spatial_coordinates_within_range()
            and self.are_timestamps_ascending()
            and self.are_polarities_one_and_minus_one()
            and self.are_timestamps_within_range()
        )

    def are_spatial_coordinates_within_range(self):
        # 验证所有事件的 x, y 坐标是否在 [0, width) 和 [0, height) 之间
        x = self._features[:, X_COLUMN]
        y = self._features[:, Y_COLUMN]
        return np.all((x >= 0) & (x < self._image_width)) and np.all(
            (y >= 0) & (y < self._image_height)
        )

    def are_timestamps_ascending(self):
        # 验证时间戳是否是单调递增的（后一个减前一个大于等于0）
        timestamp = self._features[:, TIMESTAMP_COLUMN]
        return np.all((timestamp[1:] - timestamp[:-1]) >= 0)

    def are_timestamps_within_range(self):
        # 验证所有事件的时间戳是否都在 [start_time, end_time] 范围内
        timestamp = self._features[:, TIMESTAMP_COLUMN]
        return np.all((timestamp <= self.end_time()) & (timestamp >= self.start_time()))

    def are_polarities_one_and_minus_one(self):
        # 验证极性是否严格为 -1 或 1
        polarity = self._features[:, POLARITY_COLUMN]
        return np.all((polarity == -1) | (polarity == 1))

    def flip_horizontally(self):
        """水平翻转事件序列（适配Flip组件）"""
        if len(self._features) == 0:
            return self.copy()

        new_features = self._features.copy()
        # 水平翻转x坐标：new_x = 原宽度 - 1 - 原x
        new_features[:, X_COLUMN] = self._image_width - 1 - new_features[:, X_COLUMN]
        return EventSequence(
            features=new_features,
            image_height=self._image_height,
            image_width=self._image_width,
            start_time=self._start_time,
            end_time=self._end_time
        )

    def flip_vertically(self):
        """垂直翻转事件序列（适配Flip组件）"""
        if len(self._features) == 0:
            return self.copy()

        new_features = self._features.copy()
        # 垂直翻转y坐标：new_y = 原高度 - 1 - 原y
        new_features[:, Y_COLUMN] = (
            self._image_height - 1 - new_features[:, Y_COLUMN]
        )
        return EventSequence(
            features=new_features,
            image_height=self._image_height,
            image_width=self._image_width,
            start_time=self._start_time,
            end_time=self._end_time
        )

    # def rotate(self, angle, center):
    #     """
    #     旋转事件序列（适配RandomRotation组件）
    #     Args:
    #         angle: 旋转角度（度数，顺时针为正）
    #         center: 旋转中心坐标 (cx, cy)
    #     Returns:
    #         旋转后的EventSequence实例
    #     """
    #     if len(self._features) == 0:
    #         return self.copy()
    #
    #     new_features = self._features.copy()
    #     cx, cy = center
    #     rad = np.radians(angle)  # 转换为弧度
    #
    #     # 1. 将事件坐标转换为以中心为原点的坐标系
    #     x_centered = new_features[:, X_COLUMN] - cx
    #     y_centered = new_features[:, Y_COLUMN] - cy
    #
    #     # 2. 旋转公式：x' = x*cosθ - y*sinθ; y' = x*sinθ + y*cosθ
    #     new_x_centered = x_centered * np.cos(rad) - y_centered * np.sin(rad)
    #     new_y_centered = x_centered * np.sin(rad) + y_centered * np.cos(rad)
    #
    #     # 3. 转换回原坐标系并取整
    #     new_features[:, X_COLUMN] = np.round(new_x_centered + cx).astype(np.int32)
    #     new_features[:, Y_COLUMN] = np.round(new_y_centered + cy).astype(np.int32)
    #
    #     # 4. 过滤越界事件
    #     valid_mask = (
    #             (new_features[:, X_COLUMN] >= 0) &
    #             (new_features[:, X_COLUMN] < self._image_width) &
    #             (new_features[:, Y_COLUMN] >= 0) &
    #             (new_features[:, Y_COLUMN] < self._image_height)
    #     )
    #     new_features = new_features[valid_mask]
    #
    #     return EventSequence(
    #         features=new_features,
    #         image_height=self._image_height,
    #         image_width=self._image_width,
    #         start_time=self._start_time,
    #         end_time=self._end_time
    #     )

    def rotate(self, angle, center):
        """
        使用与 cv2.warpAffine 完全相同的仿射矩阵旋转事件坐标。

        Args:
            angle: 传给 cv2.getRotationMatrix2D 的旋转角度
            center: 旋转中心 (cx, cy)

        Returns:
            旋转后的 EventSequence
        """
        if len(self._features) == 0:
            return self.copy()

        new_features = self._features.copy()

        # 与图像旋转使用完全相同的矩阵
        matrix = cv2.getRotationMatrix2D(
            center=center,
            angle=angle,
            scale=1.0
        )

        # 提取事件坐标
        x = new_features[:, X_COLUMN].astype(np.float32)
        y = new_features[:, Y_COLUMN].astype(np.float32)

        # 构造齐次坐标 [x, y, 1]
        points = np.stack(
            [x, y, np.ones_like(x)],
            axis=1
        )

        # 应用与图像相同的仿射变换
        rotated_points = points @ matrix.T

        new_features[:, X_COLUMN] = np.round(
            rotated_points[:, 0]
        ).astype(np.int32)

        new_features[:, Y_COLUMN] = np.round(
            rotated_points[:, 1]
        ).astype(np.int32)

        # 过滤旋转后超出图像范围的事件
        valid_mask = (
                (new_features[:, X_COLUMN] >= 0)
                & (new_features[:, X_COLUMN] < self._image_width)
                & (new_features[:, Y_COLUMN] >= 0)
                & (new_features[:, Y_COLUMN] < self._image_height)
        )

        new_features = new_features[valid_mask]

        return EventSequence(
            features=new_features,
            image_height=self._image_height,
            image_width=self._image_width,
            start_time=self._start_time,
            end_time=self._end_time
        )

    def single_event_to_img(self, target_width=970, target_height=625):
        """
        将EventSequence中的事件转换为事件图像（和官方坐标换算逻辑完全一致）
        Args:
            target_width: 输出图像宽度（默认970）
            target_height: 输出图像高度（默认625）
        Returns:
            np.ndarray: [target_height, target_width] 的灰度图像（0=黑，255=白事件点）
        """
        # 1. 空事件序列直接返回全黑图像
        if len(self._features) == 0:
            return np.zeros((target_height, target_width), dtype=np.uint8)

        # 2. 提取原始x/y坐标（从_features中取对应列）
        x_converted = self._features[:, X_COLUMN].astype(np.int32)
        y_converted = self._features[:, Y_COLUMN].astype(np.int32)

        # 4. 过滤有效坐标（避免越界）
        mask = (
                (x_converted >= 0) & (x_converted < target_width) &
                (y_converted >= 0) & (y_converted < target_height)
        )
        x_valid = x_converted[mask]
        y_valid = y_converted[mask]

        # 5. 创建黑色背景图像，事件点设为白色
        event_img = np.zeros((target_height, target_width), dtype=np.uint8)
        event_img[y_valid, x_valid] = 255  # 直接打点（y是行，x是列）

        return event_img

    def single_event_to_rgb_img(self, target_width=970, target_height=625):
        """
        将EventSequence中的事件转换为彩色事件图像
        极性为 1 的事件显示为红色，极性为 -1 的事件显示为蓝色
        Args:
            target_width: 输出图像宽度
            target_height: 输出图像高度
        Returns:
            np.ndarray: [target_height, target_width, 3] 的 RGB 图像
        """
        # 1. 空事件序列直接返回全黑图像
        if len(self._features) == 0:
            return np.zeros((target_height, target_width, 3), dtype=np.uint8)

        # 2. 提取原始坐标和极性
        x_coords = self._features[:, X_COLUMN].astype(np.int32)
        y_coords = self._features[:, Y_COLUMN].astype(np.int32)
        polarities = self._features[:, POLARITY_COLUMN]

        # 3. 创建黑色背景图像 (H, W, C)
        rgb_img = np.zeros((target_height, target_width, 3), dtype=np.uint8)

        # 4. 过滤有效坐标并区分极性
        # 基础坐标掩码（防止越界）
        valid_mask = (x_coords >= 0) & (x_coords < target_width) & \
                     (y_coords >= 0) & (y_coords < target_height)

        # 极性掩码
        pos_mask = valid_mask & (polarities == 1)
        neg_mask = valid_mask & (polarities == -1)

        # 5. 染色
        # 红色 (R=255, G=0, B=0)
        rgb_img[y_coords[pos_mask], x_coords[pos_mask]] = [255, 0, 0]

        # 蓝色 (R=0, G=0, B=255)
        rgb_img[y_coords[neg_mask], x_coords[neg_mask]] = [0, 0, 255]

        return rgb_img

    def merge(self, other):
        """
        合并两个 EventSequence 实例，返回一个新的 EventSequence 实例。
        要求：两个序列的分辨率必须一致。
        """
        if not isinstance(other, EventSequence):
            raise ValueError("只能与另一个 EventSequence 对象合并")

        if self._image_height != other._image_height or self._image_width != other._image_width:
            raise ValueError("传感器分辨率不匹配，无法合并")

        # 1. 合并特征数组
        # 考虑到事件通常是按时间顺序存储的，我们直接拼接
        # 如果 self 的最后一条事件晚于 other 的第一条，可能需要排序
        combined_features = np.concatenate([self._features, other._features], axis=0)

        # 3. 计算新的开始和结束时间
        new_start = min(self._start_time, other._start_time)
        new_end = max(self._end_time, other._end_time)

        # 4. 返回一个新的 EventSequence 实例
        return EventSequence(
            features=combined_features,
            image_height=self._image_height,
            image_width=self._image_width,
            start_time=new_start,
            end_time=new_end
        )

    def reverse(self):
        """
        反转事件流的时间方向。
        时间戳会被倒置，极性也会取反（变暗变亮对调）。
        """
        if len(self._features) == 0:
            return self.copy()
        # 1. 翻转时间戳数值：新t = 结束时间 - 旧t
        self._features[:, TIMESTAMP_COLUMN] = (
            self._end_time - self._features[:, TIMESTAMP_COLUMN]
        )
        # 2. 极性取反
        self._features[:, POLARITY_COLUMN] = -self._features[:, POLARITY_COLUMN]
        # 3. 更新序列的开始和结束时间
        self._start_time, self._end_time = 0, self._end_time - self._start_time
        # 4. 因为矩阵原本按旧时间升序，反转数值后需用 flipud 将行顺序彻底颠倒
        self._features = np.copy(np.flipud(self._features))

    def reversed(self):
        # 原版本：没有非原地反转接口，只能调用 reverse() 改动原对象。
        # TODO:修改原因：插帧 V2 事件需要反向，但原事件对象可能还会被增强流程或其它分支复用；
        # 因此新增 reversed()，先 copy 再 reverse，避免副作用。
        event_sequence = self.copy()
        event_sequence.reverse()
        return event_sequence

    def duration(self):
        # 返回序列持续的总时长
        return self._end_time - self._start_time

    def start_time(self):
        # 返回开始时间
        return self._start_time

    def end_time(self):
        # 返回结束时间
        return self._end_time

    def min_timestamp(self):
        # 返回矩阵中最小的时间戳
        return self._features[:, TIMESTAMP_COLUMN].min()

    def max_timestamp(self):
        # 返回矩阵中最大的时间戳
        return self._features[:, TIMESTAMP_COLUMN].max()

    def shape(self):
        """返回事件序列的形状（事件数量, 4）"""
        return self._features.shape

    def min_x(self):
        # 返回矩阵中最小的x坐标
        return self._features[:, X_COLUMN].min()

    def max_x(self):
        # 返回矩阵中最大的x坐标
        return self._features[:, X_COLUMN].max()

    def min_y(self):
        # 返回矩阵中最小的y坐标
        return self._features[:, Y_COLUMN].min()

    def max_y(self):
        # 返回矩阵中最大的y坐标
        return self._features[:, Y_COLUMN].max()

    def filter_by_polarity(self, polarity, make_deep_copy=True):
        # 根据极性过滤（例如只取 ON 事件）
        mask = self._features[:, POLARITY_COLUMN] == polarity
        return self.filter_by_mask(mask, make_deep_copy)

    def copy(self):
        # 深拷贝当前对象
        return EventSequence(
            features=np.copy(self._features),
            image_height=self._image_height,
            image_width=self._image_width,
            start_time=self._start_time,
            end_time=self._end_time,
        )

    def filter_by_mask(self, mask, make_deep_copy=True):
        # 根据布尔掩码过滤事件并返回新的 EventSequence
        if make_deep_copy:
            return EventSequence(
                features=np.copy(self._features[mask]),
                image_height=self._image_height,
                image_width=self._image_width,
                start_time=self._start_time,
                end_time=self._end_time,
            )
        else:
            return EventSequence(
                features=self._features[mask],
                image_height=self._image_height,
                image_width=self._image_width,
                start_time=self._start_time,
                end_time=self._end_time,
            )

    def filter_by_timestamp(self, start_time, duration, make_deep_copy=True):
        """
        根据时间区间 [start_time, start_time + duration) 过滤事件。
        """
        end_time = start_time + duration
        # 创建掩码：寻找在该时间段内的事件
        mask = (start_time <= self._features[:, TIMESTAMP_COLUMN]) & (
            end_time > self._features[:, TIMESTAMP_COLUMN]
        )

        event_sequence = self.filter_by_mask(mask, make_deep_copy)
        # 更新新序列的边界时间
        event_sequence._start_time = start_time
        event_sequence._end_time = start_time + duration
        return event_sequence

    def _advance_index_to_timestamp(self, timestamp, start_index=0):
        """辅助方法：从 start_index 开始，寻找第一个时间戳大于等于指定值的索引。"""
        index = start_index
        while index < len(self):
            if self._features[index, TIMESTAMP_COLUMN] >= timestamp:
                return index
            index += 1
        return index

    def split_in_two(self, timestamp):
        """在指定时间戳位置将一串序列切分为前后两串。"""
        if not (self.start_time() <= timestamp <= self.end_time()):
            raise ValueError(
                '"timestamps" 必须在序列的开始和结束时间之间。'
            )
        first_sequence_duration = timestamp - self.start_time()
        second_sequence_duration = self.end_time() - timestamp
        # 分别调用时间过滤方法得到两个子序列
        first_sequence = self.filter_by_timestamp(
            self.start_time(), first_sequence_duration
        )
        second_sequence = self.filter_by_timestamp(timestamp, second_sequence_duration)
        return first_sequence, second_sequence

    def make_iterator_over_splits(self, number_of_splits):
        """
        生成器：将序列均匀地进行多次“二分切分”并产出。
        常用于数据增强或分段处理。
        """
        start_time = self.start_time()
        end_time = self.end_time()
        # 在起止时间内均匀生成分割点
        split_timestamps = np.linspace(start_time, end_time, number_of_splits + 2)[1:-1]

        for split_timestamp in split_timestamps:
            left_events, right_events = self.split_in_two(split_timestamp)
            yield left_events, right_events

    def make_sequential_iterator(self, timestamps):
        """
        顺序迭代器：根据传入的时间点列表，将序列切分为一系列连续的时间片段。
        例如：[t0, t1, t2] 会产出 t0->t1 段和 t1->t2 段。
        """
        if len(timestamps) < 2:
            raise ValueError("至少需要两个时间戳点才能切分")
        start_timestamp = timestamps[0]
        # 寻找起始位置的索引
        start_index = self._advance_index_to_timestamp(start_timestamp)

        for end_timestamp in timestamps[1:]:
            # 从当前的起始索引向后寻找结束位置索引
            end_index = self._advance_index_to_timestamp(end_timestamp, start_index)
            # 产出这一小段事件序列
            yield EventSequence(
                features=np.copy(self._features[start_index:end_index, :]),
                image_height=self._image_height,
                image_width=self._image_width,
                start_time=start_timestamp,
                end_time=end_timestamp,
            )
            # 更新下一段的起始点
            start_index = end_index
            start_timestamp = end_timestamp

    def to_folder(self, folder, timestamps, event_file_template="{:06d}"):
        """
        将当前的事件序列按时间点切分后，分别保存到文件夹中的 npz 文件里。
        """
        event_iterator = self.make_sequential_iterator(timestamps)
        for sequence_index, sequence in enumerate(event_iterator):
            # 生成带编号的文件名
            filename = os.path.join(folder, event_file_template.format(sequence_index))
            # 调用外部 save_events 函数保存数据
            save_events(sequence._features, filename)

    def crop(self, start_x, start_y, width, height):
        """
        根据空间范围截取事件点，但保持所有事件的原始属性 (x, y, p, t) 不变。

        Args:
            start_x (int): 截取窗口左上角起始 X 坐标
            start_y (int): 截取窗口左上角起始 Y 坐标
            width (int): 截取窗口的宽度
            height (int): 截取窗口的高度

        Returns:
            EventSequence: 仅包含指定区域内事件的新序列对象
        """
        # 1. 提取坐标列 (假设 features 列索引 0 为 x, 1 为 y)
        x_coords = self._features[:, 0]
        y_coords = self._features[:, 1]

        # 2. 构建筛选掩模 (不包含边界上限)
        # 逻辑：start_x <= x < start_x + width 且 start_y <= y < start_y + height
        spatial_mask = (x_coords >= start_x) & (x_coords < start_x + width) & \
                       (y_coords >= start_y) & (y_coords < start_y + height)

        # 3. 筛选特征矩阵 (保持 x, y, p, t 原值)
        # 使用 .copy() 确保返回的是独立的数据副本，避免引用问题
        cropped_features = self._features[spatial_mask].copy()
        if cropped_features.shape[0] > 0:
            cropped_features[:, X_COLUMN] -= start_x
            cropped_features[:, Y_COLUMN] -= start_y

        # 4. 返回新对象
        # 注意：此时 image_height 和 image_width 设置为裁剪后的尺寸
        return EventSequence(
            features=cropped_features,
            image_height=height,
            image_width=width,
            start_time=self.start_time(),
            end_time=self.end_time()
        )

    def scale_event_seq(self, scale):
        seq = self.copy()  # 避免修改原始事件序列
        seq._features[:, 0] = seq._features[:, 0] * scale  # 缩放 x 坐标
        seq._features[:, 1] = seq._features[:, 1] * scale  # 缩放 y 坐标
        return seq

    @classmethod
    def from_folder(
        cls, folder, image_height, image_width, event_file_template="*.npz"
    ):
        """类方法：从指定文件夹加载所有符合模板的 npz 文件并合并。"""
        # 查找所有匹配的文件路径
        filename_iterator = os_tools.make_glob_filename_iterator(
            os.path.join(folder, event_file_template)
        )
        filenames = [filename for filename in filename_iterator]

        # 调用 from_npz_files 完成具体读取逻辑
        return cls.from_npz_files(filenames, image_height, image_width)

    @classmethod
    def combine(cls, event_sequences):
        """
        将多个 EventSequence 对象物理合并为一个连续序列。
        """
        if not event_sequences:
            return None

        # 1. 提取所有序列的 _features 矩阵 [N, 4]
        # 假设特征列顺序为 (x, y, timestamp, polarity)
        all_features = [seq._features for seq in event_sequences]

        # 2. 在行维度上进行拼接
        combined_features = np.concatenate(all_features, axis=0)

        # 3. 获取传感器分辨率（假设列表内所有序列分辨率一致）
        h = event_sequences[0]._image_height
        w = event_sequences[0]._image_width

        # 4. 按照时间戳列（第 2 列，索引为 2）进行重新排序，确保时间线性
        # 这对于后续生成 Voxel Grid 极其重要，否则插帧会模糊
        TIMESTAMP_COLUMN = 2
        sort_indices = np.argsort(combined_features[:, TIMESTAMP_COLUMN])
        sorted_features = combined_features[sort_indices]

        # 5. 返回新的类实例
        return cls(sorted_features, h, w)

    @classmethod
    def from_npz_files(
        cls,
        list_of_filenames,
        image_height,
        image_width,
        start_time=None,
        end_time=None,
    ):
        """类方法：从给定的文件名列表读取事件并合并为一个长序列。"""
        if len(list_of_filenames) > 1:
            features_list = []
            # 遍历文件并展示进度条
            for f in tqdm.tqdm(list_of_filenames):
                features_list += [load_events(f)]  # 载入单个文件的事件数据
            # 将所有文件的事件矩阵按行拼接（垂直拼接）
            features = np.concatenate(features_list)
        else:
            # 只有一个文件则直接载入
            features = load_events(list_of_filenames[0])

        # 返回初始化后的 EventSequence 对象
        return EventSequence(features, image_height, image_width, start_time, end_time)

    @classmethod
    def split_by_cr(
            cls,
            cr,
            template,
            fold,
            image_height,
            image_width ):
        ans = []
        # 1. 查找目录下所有符合模板的事件文件
        event_files = os_tools.find_files_by_template(fold, template)
        event_num = len(event_files)

        # 2. 计算分组后的组数 (N/cr) [cite: 260]
        event_voxel_num = int(event_num / cr)

        # 初始化特征提取网络 [cite: 245, 267]
        unet_model = unet.UNet(inChannels=5, outChannels=32, ends_with_relu=True)

        for i in range(event_voxel_num):
            # 3. 获取当前组的文件并合并数据
            start_idx = i * cr
            end_idx = (i + 1) * cr
            current_group_files = event_files[start_idx:end_idx]

            all_events_in_group = []
            for file_path in current_group_files:
                data = load_events(file_path)
                # 根据你之前的测试，如果 ev 是数组则直接用，如果是 npz 则取 'events'
                all_events_in_group.append(data)

            merged_features = np.concatenate(all_events_in_group, axis=0)

            # 4. 封装成 to_voxel_grid 要求的对象格式
            # 这里的 height 和 width 应根据你的 DVS 分辨率修改（论文中 DVS 为 480x640） [cite: 163]
            temp_seq = EventSequence(merged_features, image_height, image_width)

            # 5. 调用你提供的函数【同时】转为一个体素网格
            # 该函数内部会进行双线性插值并返回 [5, H, W] 的张量 [cite: 243, 270]
            voxel = representation.to_voxel_grid(temp_seq, nb_of_time_bins=5)

            # 6. 提取特征并存入列表 [cite: 239, 264]
            input_tensor = voxel.unsqueeze(0)  # 变为 [1, 5, H, W]
            with th.no_grad():
                event_feature = unet_model(input_tensor)  # [1, 32, H, W]

            ans.append(event_feature)

        return ans


