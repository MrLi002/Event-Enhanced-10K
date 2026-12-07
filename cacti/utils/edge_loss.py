import torch
import torch.nn as nn
import torch.nn.functional as F
from cacti.utils.loss_builder import LOSSES


_reduction_modes = ['none', 'mean', 'sum']

@LOSSES.register_module
class EdgeLoss(nn.Module):
    def __init__(self, loss_weight=1.0, criterion='l2', reduction='mean'):
        super(EdgeLoss, self).__init__()

        if reduction not in _reduction_modes:
            raise ValueError(
                f'Unsupported reduction mode: {reduction}. '
                f'Supported ones are: {_reduction_modes}'
            )

        if criterion == 'l1':
            self.criterion = nn.L1Loss(reduction=reduction)
        elif criterion == 'l2':
            self.criterion = nn.MSELoss(reduction=reduction)
        else:
            raise NotImplementedError('Unsupported criterion loss')

        k = torch.tensor([[0.05, 0.25, 0.40, 0.25, 0.05]])

        kernel = torch.matmul(k.t(), k)          # [5, 5]
        kernel = kernel.unsqueeze(0)             # [1, 5, 5]
        kernel = kernel.repeat(3, 1, 1, 1)       # [3, 1, 5, 5]

        self.register_buffer('kernel', kernel)

        self.weight = loss_weight

    def conv_gauss(self, img):
        n_channels, _, kw, kh = self.kernel.shape

        img = F.pad(
            img,
            (kw // 2, kh // 2, kw // 2, kh // 2),
            mode='replicate'
        )

        return F.conv2d(
            img,
            self.kernel,
            groups=n_channels
        )

    def laplacian_kernel(self, current):
        filtered = self.conv_gauss(current)

        down = filtered[:, :, ::2, ::2]

        new_filter = torch.zeros_like(filtered)
        new_filter[:, :, ::2, ::2] = down * 4

        filtered = self.conv_gauss(new_filter)

        diff = current - filtered

        return diff

    def forward(self, x, y):
        loss = self.criterion(
            self.laplacian_kernel(x),
            self.laplacian_kernel(y)
        )

        return loss * self.weight