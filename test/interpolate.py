import torch as th
from torch import nn
from torchvision import transforms
from PIL import Image
from cacti.utils.event import representation, unet, event
import matplotlib.pyplot as plt
import numpy as np

plt.switch_backend('TkAgg')


def image_to_tensor(image_path):
    # 1. 打开图片
    # 使用 Image.open() 读取图片地址
    img = Image.open(image_path).convert('RGB')  # 确保转换为 RGB 三通道 [cite: 125]

    # 2. 定义转换操作
    # transforms.ToTensor() 会自动完成：
    # - 维度重排：从 (H, W, C) 变为 (C, H, W)
    # - 数值归一化：从 [0, 255] 缩放到 [0.0, 1.0]
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    # 3. 执行转换
    img_tensor = transform(img)

    # 4. 增加批次维度 (可选)
    # 神经网络通常期望输入为 (B, C, H, W)，B 为批次大小 [cite: 224]
    img_tensor = img_tensor.unsqueeze(0)

    return img_tensor


def _pack(example):
    """将图像张量和事件体素网格打包，作为融合网络的输入。"""
    return th.cat([
        # 1. 左侧（之前）帧的事件体素网格 (Voxel Grid)
        example['before']['voxel_grid'],
        # 2. 左侧原始图像的张量 (RGB Image)
        example['before']['rgb_image_tensor'],
        # 3. 右侧（之后）帧的事件体素网格
        example['after']['voxel_grid'],
        # 4. 右侧原始图像的张量
        example['after']['rgb_image_tensor']
    ], dim=1)  # 在通道维度（dim=1）上拼接这些特征


class Fusion(nn.Module):
    """定义 Fusion 模块类，继承自 nn.Module。"""

    def __init__(self):
        super(Fusion, self).__init__()
        # 初始化融合网络。输入通道数为 16 (2*3个颜色通道 + 2*5个事件通道)，输出为 3 (生成的 RGB 图像)
        # 这里使用改进版的 UNet 架构
        self.fusion_network = unet.UNet(2 * 3 + 2 * 8, 3, False)

    def run_fusion(self, example):
        """执行融合逻辑：将打包后的数据送入网络并返回生成的中间帧。"""
        return self.fusion_network(_pack(example))

    def from_legacy_checkpoint(self, checkpoint_filename):
        """从预训练的检查点文件中加载模型权重。"""
        checkpoint = th.load(checkpoint_filename)
        self.load_state_dict(checkpoint["networks"])

    def run_and_pack_to_example(self, example):
        """运行融合计算，并将生成的图像存入数据字典的 'fusion' 键下。"""
        example['middle']['fusion'] = self.run_fusion(example)

    def forward(self, example):
        """定义前向传播接口，直接调用运行融合的函数。"""
        return self.run_fusion(example)


def show_tensor_image(tensor):
    """
    将模型生成的张量转换为图片并显示
    """
    # 1. 移除批次维度并转为 CPU 上的 numpy 数组
    img = tensor.detach().cpu().squeeze(0).numpy()

    # 2. 从 [C, H, W] 转换为 [H, W, C]
    img = np.transpose(img, (1, 2, 0))

    # 3. 裁剪数值到 [0, 1] 范围（防止由于模型溢出导致的显示异常）
    img = np.clip(img, 0, 1)

    # 4. 使用 matplotlib 显示
    plt.imshow(img)
    plt.axis('off')  # 隐藏坐标轴
    plt.title("Interpolated 10K FPS Frame")
    plt.show()


if __name__ == '__main__':
    lpic_path=r"H:\LJH\bs_ergb\1_TEST\pen_03\images\000028.png"
    rpic_path=r"H:\LJH\bs_ergb\1_TEST\pen_03\images\000030.png"
    levent_path=r"H:\LJH\bs_ergb\1_TEST\pen_03\events\000028.npz"
    revent_path=r"H:\LJH\bs_ergb\1_TEST\pen_03\events\000029.npz"
    lpic_path=image_to_tensor(lpic_path)
    rpic_path=image_to_tensor(rpic_path)
    levent=event.EventSequence.from_npz_files([levent_path],625,970)
    revent=event.EventSequence.from_npz_files([revent_path],625,970)
    levent=representation.to_voxel_grid(levent,8)
    revent=representation.to_voxel_grid(revent,8)
    levent = levent.unsqueeze(0)
    revent = revent.unsqueeze(0)
    # 确保键名与 _pack 函数匹配
    example = {
        "before": {
            "rgb_image_tensor": lpic_path,
            "voxel_grid": levent
        },
        "after": {
            "rgb_image_tensor": rpic_path,
            "voxel_grid": revent
        },
        "middle": {}  # 用于存放结果
    }

    # 1. 实例化模型
    model = Fusion()

    # 2. 如果有预训练权重，加载权重
    # model.from_legacy_checkpoint("path_to_your_checkpoint.pth")

    # 3. 将模型设为评估模式
    model.eval()

    # 4. 执行融合
    with th.no_grad():
        interpolated_frame = model(example)

    # 5. interpolated_frame 即为生成的 10K FPS 插值中间帧 [cite: 8]
    print(f"生成的插值帧形状: {interpolated_frame.shape}")
    show_tensor_image(interpolated_frame)
