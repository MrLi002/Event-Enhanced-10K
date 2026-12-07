import torch as th
import torch.nn.functional as F
from . import size_adapter
from torch import nn


class up(nn.Module):
    def __init__(self, inChannels, outChannels):
        super(up, self).__init__()
        # 第一个卷积层：改变通道数，保持特征图尺寸
        self.conv1 = nn.Conv2d(inChannels, outChannels, 3, stride=1, padding=1)
        # 第二个卷积层：处理拼接后的特征图（通道数为 2 * outChannels）
        self.conv2 = nn.Conv2d(2 * outChannels, outChannels, 3, stride=1, padding=1)

    def forward(self, x, skpCn):
        # 使用双线性插值将特征图的长宽放大 2 倍
        x = F.interpolate(x, scale_factor=2, mode="bilinear")
        # 通过第一层卷积并进行 LeakyReLU 激活
        x = F.leaky_relu(self.conv1(x), negative_slope=0.1)
        # 将上采样后的特征 x 与跳跃连接 skpCn 在通道维度（维度 1）进行拼接，再通过第二层卷积
        x = F.leaky_relu(self.conv2(th.cat((x, skpCn), 1)), negative_slope=0.1)
        return x


class down(nn.Module):
    def __init__(self, inChannels, outChannels, filterSize):
        super(down, self).__init__()
        # 第一层卷积：根据传入的 filterSize 自动计算 padding 以保持尺寸
        self.conv1 = nn.Conv2d(
            inChannels,
            outChannels,
            filterSize,
            stride=1,
            padding=int((filterSize - 1) / 2),
        )
        # 第二层卷积
        self.conv2 = nn.Conv2d(
            outChannels,
            outChannels,
            filterSize,
            stride=1,
            padding=int((filterSize - 1) / 2),
        )

    def forward(self, x):
        # 先进行 2x2 的平均池化，将长宽缩小为一半
        x = F.avg_pool2d(x, 2)
        # 连续进行两次卷积和激活
        x = F.leaky_relu(self.conv1(x), negative_slope=0.1)
        x = F.leaky_relu(self.conv2(x), negative_slope=0.1)
        return x


class UNet(nn.Module):
    """
    修改版 UNet。
    区别：1) 最后输出层可选是否使用 ReLU。
         2) 使用 SizeAdapter 模块，确保输入尺寸即使不是 32 的倍数也能正常运行。
    """

    def __init__(self, inChannels, outChannels, ends_with_relu=True):
        super(UNet, self).__init__()
        self._ends_with_relu = ends_with_relu
        # 初始化尺寸适配器，确保内部张量长宽能被 32 整除
        self._size_adapter = size_adapter.SizeAdapter(minimum_size=32)

        # 初始特征提取层（使用较大的 7x7 卷积核）
        self.conv1 = nn.Conv2d(inChannels, 32, 7, stride=1, padding=3)
        self.conv2 = nn.Conv2d(32, 32, 7, stride=1, padding=3)

        # 定义 5 层下采样（编码器部分）
        self.down1 = down(32, 64, 5)  # 32 -> 64 通道
        self.down2 = down(64, 128, 3)  # 64 -> 128
        self.down3 = down(128, 256, 3)  # 128 -> 256
        self.down4 = down(256, 512, 3)  # 256 -> 512
        self.down5 = down(512, 512, 3)  # 512 -> 512

        # 定义 5 层上采样（解码器部分）
        self.up1 = up(512, 512)
        self.up2 = up(512, 256)
        self.up3 = up(256, 128)
        self.up4 = up(128, 64)
        self.up5 = up(64, 32)

        # 最终输出卷积层
        self.conv3 = nn.Conv2d(32, outChannels, 3, stride=1, padding=1)

    def forward(self, x):
        # 1. 预处理：如果图像尺寸不合适，进行填充（Padding）
        x = self._size_adapter.pad(x)

        # 2. 编码过程（提取各级跳跃连接特征 s1 ~ s5）
        x = F.leaky_relu(self.conv1(x), negative_slope=0.1)
        s1 = F.leaky_relu(self.conv2(x), negative_slope=0.1)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        s5 = self.down4(s4)
        x = self.down5(s5)  # 底部最深层特征

        # 3. 解码过程（逐级上采样并融合跳跃连接）
        x = self.up1(x, s5)
        x = self.up2(x, s4)
        x = self.up3(x, s3)
        x = self.up4(x, s2)
        x = self.up5(x, s1)

        # 4. 输出层处理
        if self._ends_with_relu == True:
            x = F.leaky_relu(self.conv3(x), negative_slope=0.1)
        else:
            x = self.conv3(x)

        # 5. 后处理：将填充后的图像裁剪回原始输入尺寸
        x = self._size_adapter.unpad(x)
        return x