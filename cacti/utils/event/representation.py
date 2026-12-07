import torch as th

from . import event

def _split_coordinate(c):
    c = c.float()
    left_c = c.floor()
    right_weight = c - left_c
    left_c = left_c.int()
    right_c = left_c + 1
    return left_c, right_c, right_weight

def _to_lin_idx(t, x, y, W, H, B):
    mask = (0 <= x) & (0 <= y) & (0 <= t) & (x <= W-1) & (y <= H-1) & (t <= B-1)
    lin_idx = x.long() + y.long() * W + t.long() * W * H
    return lin_idx, mask


def to_voxel_grid(event_sequence, nb_of_time_bins=5, remapping_maps=None):
    """
    将事件流转换为体素网格表示。
    参数：
        event_sequence: 事件序列对象，包含事件特征(x, y, t, p)及图像尺寸。
        nb_of_time_bins: 时间维度上划分的 bin（桶）数量，即体素的通道数。
        remapping_maps: 可选的坐标重映射表（用于畸变校正等）。
    """

    # 在内存中创建一个全 0 的三维张量，形状为 [时间维度, 高度, 宽度]
    voxel_grid = th.zeros(nb_of_time_bins,
                          event_sequence._image_height,
                          event_sequence._image_width,
                          dtype=th.float32,
                          device='cpu')

    # 将三维张量拉平为一维视图，方便后续使用线性索引（Linear Index）快速写入数据
    voxel_grid_flat = voxel_grid.flatten()

    # 获取该事件序列的总持续时间（用于时间归一化）
    duration = event_sequence.duration()
    # 获取序列的起始时间戳
    start_timestamp = event_sequence.start_time()
    # 将 numpy 格式的事件特征转换为 PyTorch 张量
    features = th.from_numpy(event_sequence._features)

    # 提取所有事件的 x 坐标
    x = features[:, event.X_COLUMN]
    # 提取所有事件的 y 坐标
    y = features[:, event.Y_COLUMN]
    # 提取极性 p，并转换为浮点型（通常为 +1 或 -1）
    polarity = features[:, event.POLARITY_COLUMN].float()

    # --- 时间维度归一化 ---
    # 将原始时间戳映射到 [0, nb_of_time_bins - 1] 的浮点数范围内
    t = (features[:, event.TIMESTAMP_COLUMN] - start_timestamp) * (nb_of_time_bins - 1) / duration
    t = t.float()

    # 如果提供了重映射表，则根据表中的映射关系更新 x 和 y 坐标
    if remapping_maps is not None:
        remapping_maps = th.from_numpy(remapping_maps)
        x, y = remapping_maps[:, y, x]

    # --- 三线性插值准备 ---
    # 计算每个事件在时间、空间上左侧（向下取整）和右侧（左侧+1）的邻近索引
    left_t, right_t = t.floor(), t.floor() + 1
    left_x, right_x = x.floor(), x.floor() + 1
    left_y, right_y = y.floor(), y.floor() + 1

    # 遍历 3D 空间中相邻的 8 个点（2x2x2 的立方体顶点）
    for lim_x in [left_x, right_x]:
        for lim_y in [left_y, right_y]:
            for lim_t in [left_t, right_t]:
                # 边界检查：确保插值的目标索引在体素网格的合法范围 [0, H-1, 0, W-1, 0, bins-1] 内
                mask = (0 <= lim_x) & (0 <= lim_y) & (0 <= lim_t) & \
                       (lim_x <= event_sequence._image_width - 1) & \
                       (lim_y <= event_sequence._image_height - 1) & \
                       (lim_t <= nb_of_time_bins - 1)

                # 将三维坐标 (x, y, t) 转换为拉平后的一维线性索引
                # 索引计算公式：x + y * Width + t * Width * Height
                lin_idx = lim_x.long() \
                          + lim_y.long() * event_sequence._image_width \
                          + lim_t.long() * event_sequence._image_width * event_sequence._image_height

                # 计算权重：基于事件真实位置与 8 个顶点之间的距离
                # 距离越近，分配到的极性权重越大（符合线性插值逻辑）
                weight = polarity * (1 - (lim_x - x).abs()) * (1 - (lim_y - y).abs()) * (1 - (lim_t - t).abs())

                # 使用原子加法（index_add_），将计算好的权重根据索引累加到平坦化的网格中
                # 这一步是整个函数最耗时的部分
                voxel_grid_flat.index_add_(dim=0, index=lin_idx[mask], source=weight[mask].float())

    # 返回填充完毕的三维体素网格
    return voxel_grid


def to_voxel_grid_2d(event_sequence, nb_of_time_bins=5, remapping_maps=None):
    """
    将事件转换为体素网格。

    时间维度采用硬分配：
        event -> 一个固定time bin

    空间维度采用双线性插值：
        (x,y) -> 四邻域

    输出:
        [T,H,W]
    """

    voxel_grid = th.zeros(
        nb_of_time_bins,
        event_sequence._image_height,
        event_sequence._image_width,
        dtype=th.float32,
        device='cpu'
    )

    voxel_grid_flat = voxel_grid.flatten()

    duration = event_sequence.duration()
    start_timestamp = event_sequence.start_time()

    features = th.from_numpy(event_sequence._features)

    x = features[:, event.X_COLUMN]
    y = features[:, event.Y_COLUMN]

    polarity = features[:, event.POLARITY_COLUMN].float()

    # ==============================
    # 时间归一化
    # ==============================

    t = (
                features[:, event.TIMESTAMP_COLUMN]
                - start_timestamp
        ) * nb_of_time_bins / duration

    # 直接取bin
    t_bin = th.floor(t).long()

    # 防止越界
    t_bin = th.clamp(
        t_bin,
        0,
        nb_of_time_bins - 1
    )

    # ==============================
    # 空间双线性插值
    # ==============================

    left_x = x.floor()
    right_x = left_x + 1

    left_y = y.floor()
    right_y = left_y + 1

    for lim_x in [left_x, right_x]:

        for lim_y in [left_y, right_y]:
            mask = (
                    (lim_x >= 0)
                    &
                    (lim_y >= 0)
                    &
                    (lim_x < event_sequence._image_width)
                    &
                    (lim_y < event_sequence._image_height)
            )

            # 三维索引:
            # t*H*W + y*W+x

            lin_idx = (
                    lim_x.long()
                    +
                    lim_y.long()
                    *
                    event_sequence._image_width
                    +
                    t_bin
                    *
                    event_sequence._image_width
                    *
                    event_sequence._image_height
            )

            # 双线性权重
            weight = polarity * (
                    1 - (lim_x - x).abs()
            ) * (
                             1 - (lim_y - y).abs()
                     )

            voxel_grid_flat.index_add_(
                0,
                lin_idx[mask],
                weight[mask]
            )

    return voxel_grid