import torch
import torch.nn as nn
import torch.nn.functional as F
from cacti.utils.loss_builder import LOSSES


@LOSSES.register_module
class FourierLoss(nn.Module):
    """
    傅里叶频谱损失函数
    支持输入:
        [B, C, H, W]
        [B, C, T, H, W]

    推荐用法:
        loss = mse_loss(pred, gt) + 0.01 * fourier_loss(pred, gt)
    """

    def __init__(
        self,
        amp_weight=1.0,
        phase_weight=0.05,
        use_log_amp=True,
        reduction='mean',
    ):
        super(FourierLoss, self).__init__()

        self.amp_weight = amp_weight
        self.phase_weight = phase_weight
        self.use_log_amp = use_log_amp
        self.reduction = reduction

    def forward(self, pred, target):
        assert pred.shape == target.shape, \
            f"pred 和 target 形状不一致: {pred.shape} vs {target.shape}"

        # 支持 [B, C, T, H, W]
        # 将时间维合并到 batch 维，逐帧计算 2D FFT
        if pred.dim() == 5:
            b, c, t, h, w = pred.shape
            pred = pred.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            target = target.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        elif pred.dim() != 4:
            raise ValueError(
                f"FourierLoss 只支持 [B,C,H,W] 或 [B,C,T,H,W]，当前输入为 {pred.shape}"
            )

        # 2D FFT
        pred_fft = torch.fft.rfft2(pred, dim=(-2, -1), norm='ortho')
        target_fft = torch.fft.rfft2(target, dim=(-2, -1), norm='ortho')

        # 幅度谱
        pred_amp = torch.abs(pred_fft)
        target_amp = torch.abs(target_fft)

        if self.use_log_amp:
            pred_amp = torch.log1p(pred_amp)
            target_amp = torch.log1p(target_amp)

        amp_loss = torch.abs(pred_amp - target_amp)

        # 相位谱：用 1 - cos(diff) 避免 pi 和 -pi 的周期问题
        if self.phase_weight > 0:
            pred_phase = torch.angle(pred_fft)
            target_phase = torch.angle(target_fft)

            phase_diff = pred_phase - target_phase
            phase_loss = 1.0 - torch.cos(phase_diff)
        else:
            phase_loss = 0.0

        loss = self.amp_weight * amp_loss

        if self.phase_weight > 0:
            loss = loss + self.phase_weight * phase_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"不支持的 reduction: {self.reduction}")