import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from functools import lru_cache, reduce
from operator import mul

try:
    from timm.layers import trunc_normal_
except ImportError:
    from timm.models.layers import trunc_normal_

from cacti.utils.utils import A, At
from cacti.utils.event import unet
from .builder import MODELS


class GRFFNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.part1 = nn.Sequential(
            nn.Conv3d(dim, dim, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim, dim, 3, padding=1),
        )
        self.part2 = nn.Sequential(
            nn.Conv3d(dim, dim, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim, dim, 3, padding=1),
        )

    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=1)
        y1 = x1 + self.part1(x1)
        x2 = x2 + y1
        y2 = x2 + self.part2(x2)
        return torch.cat([y1, y2], dim=1)


def window_partition(x, window_size):
    b, d, h, w, c = x.shape
    x = x.view(
        b,
        d // window_size[0], window_size[0],
        h // window_size[1], window_size[1],
        w // window_size[2], window_size[2],
        c,
    )
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(
        -1, reduce(mul, window_size), c
    )


def window_reverse(windows, window_size, b, d, h, w):
    x = windows.view(
        b,
        d // window_size[0],
        h // window_size[1],
        w // window_size[2],
        window_size[0],
        window_size[1],
        window_size[2],
        -1,
    )
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(b, d, h, w, -1)


def get_window_size(x_size, window_size, shift_size=None):
    use_window_size = list(window_size)
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0
    if shift_size is None:
        return tuple(use_window_size)
    return tuple(use_window_size), tuple(use_shift_size)


class TimeAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, qk_scale=None, frames=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.window_size = [frames, 1, 1]
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * frames - 1), num_heads)
        )

        coords_d = torch.arange(frames)
        coords_h = torch.arange(1)
        coords_w = torch.arange(1)
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += frames - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, (dim // 2) * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim // 2, dim)
        self.softmax = nn.Softmax(dim=-1)
        trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x):
        b, n, c = x.shape
        c_half = c // 2
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c_half // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index[:n, :n].reshape(-1)
        ].reshape(n, n, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = self.softmax(attn + relative_position_bias.unsqueeze(0))
        x = (attn @ v).transpose(1, 2).reshape(b, n, c_half)
        return self.proj(x)


class SpaceAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=False, qk_scale=None):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        table_size = (
            (2 * window_size[0] - 1)
            * (2 * window_size[1] - 1)
            * (2 * window_size[2] - 1)
        )
        self.relative_position_bias_table = nn.Parameter(torch.zeros(table_size, num_heads))

        coords_d = torch.arange(window_size[0])
        coords_h = torch.arange(window_size[1])
        coords_w = torch.arange(window_size[2])
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 2] += window_size[2] - 1
        relative_coords[:, :, 0] *= (2 * window_size[1] - 1) * (2 * window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * window_size[2] - 1)
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)
        trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x, mask=None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index[:n, :n].reshape(-1)
        ].reshape(n, n, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(b // nW, nW, self.num_heads, n, n)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)

        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class STFormerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size=(2, 7, 7), shift_size=(0, 0, 0),
                 qkv_bias=True, qk_scale=None, norm_layer=nn.LayerNorm, frames=8):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        assert 0 <= shift_size[0] < window_size[0]
        assert 0 <= shift_size[1] < window_size[1]
        assert 0 <= shift_size[2] < window_size[2]

        self.norm1 = norm_layer(dim)
        self.attn = SpaceAttention(dim, window_size, num_heads, qkv_bias, qk_scale)
        self.norm2 = norm_layer(dim)
        self.ff = GRFFNet(dim // 2)
        self.time_attn = TimeAttention(dim, num_heads, qkv_bias, qk_scale, frames)

    def st_attention(self, x, mask_matrix):
        b, d, h, w, c = x.shape
        window_size, shift_size = get_window_size((d, h, w), self.window_size, self.shift_size)

        x = self.norm1(x)
        pad_d1 = (window_size[0] - d % window_size[0]) % window_size[0]
        pad_b = (window_size[1] - h % window_size[1]) % window_size[1]
        pad_r = (window_size[2] - w % window_size[2]) % window_size[2]
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, pad_d1))
        _, dp, hp, wp, _ = x.shape

        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, window_size)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, *(window_size + (c,)))
        shifted_x = window_reverse(attn_windows, window_size, b, dp, hp, wp)

        if any(i > 0 for i in shift_size):
            space_x = torch.roll(shifted_x, shifts=shift_size, dims=(1, 2, 3))
        else:
            space_x = shifted_x

        time_x = rearrange(x, "b d h w c -> (b h w) d c")
        time_x = self.time_attn(time_x)
        time_x = rearrange(time_x, "(b h w) d c -> b d h w c", h=hp, w=wp)

        x = time_x + space_x
        if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
            x = x[:, :d, :h, :w, :].contiguous()
        return x

    def forward(self, x, mask_matrix):
        x = x + self.st_attention(x, mask_matrix)
        ff_x = self.norm2(x)
        ff_x = rearrange(ff_x, "b d h w c -> b c d h w")
        ff_x = self.ff(ff_x)
        ff_x = rearrange(ff_x, "b c d h w -> b d h w c")
        return x + ff_x


@lru_cache()
def compute_mask(d, h, w, window_size, shift_size, device):
    img_mask = torch.zeros((1, d, h, w, 1), device=device)
    cnt = 0
    for ds in (slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None)):
        for hs in (slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None)):
            for ws in (slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None)):
                img_mask[:, ds, hs, ws, :] = cnt
                cnt += 1
    mask_windows = window_partition(img_mask, window_size).squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    return attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))


class STFormerLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size=(1, 7, 7), mlp_ratio=4.,
                 qkv_bias=False, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False, frames=8):
        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(i // 2 for i in window_size)
        self.blocks = nn.ModuleList([
            STFormerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=(0, 0, 0) if i % 2 == 0 else self.shift_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                norm_layer=norm_layer,
                frames=frames,
            )
            for i in range(depth)
        ])

    def forward(self, x):
        b, c, d, h, w = x.shape
        window_size, shift_size = get_window_size((d, h, w), self.window_size, self.shift_size)
        x = rearrange(x, "b c d h w -> b d h w c")
        dp = int(np.ceil(d / window_size[0])) * window_size[0]
        hp = int(np.ceil(h / window_size[1])) * window_size[1]
        wp = int(np.ceil(w / window_size[2])) * window_size[2]
        attn_mask = compute_mask(dp, hp, wp, window_size, shift_size, x.device)
        for block in self.blocks:
            x = block(x, attn_mask)
        return rearrange(x.view(b, d, h, w, -1), "b d h w c -> b c d h w")


@MODELS.register_module
class STFormer(nn.Module):
    def __init__(self, color_channels, units, dim=64, frames=8, num_bins=5):
        super().__init__()
        self.color_channels = color_channels
        self.frames = frames
        self.num_bins = num_bins
        hidden_dim = dim * 4

        self.main_frame_token_gen = self._make_token_gen(1, dim)
        self.main_event_token_gen = self._make_token_gen(num_bins, dim)
        self.it_before_event_token_gen = self._make_token_gen(num_bins, dim)
        self.it_after_event_token_gen = self._make_token_gen(num_bins, dim)

        self.it_fusion_gate = nn.Sequential(
            nn.Conv3d(hidden_dim * 2, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                padding=1,
                groups=hidden_dim,
            ),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=1),
            nn.Sigmoid(),
        )

        self.main_frame_output = self._make_output_head(hidden_dim, dim, color_channels)
        self.it_frame_output = self._make_output_head(hidden_dim, dim, color_channels)

        self.layers = nn.ModuleList([
            STFormerLayer(
                dim=hidden_dim,
                depth=2,
                mlp_ratio=2.,
                num_heads=4,
                window_size=(1, 7, 7),
                qkv_bias=True,
                qk_scale=None,
                frames=frames,
            )
            for _ in range(units)
        ])
        self.it_layers = nn.ModuleList([
            STFormerLayer(
                dim=hidden_dim,
                depth=2,
                mlp_ratio=2.,
                num_heads=4,
                window_size=(1, 7, 7),
                qkv_bias=True,
                qk_scale=None,
                frames=frames,
            )
            for _ in range(2)
        ])

    @staticmethod
    def _make_token_gen(in_channels, dim):
        return nn.Sequential(
            nn.Conv3d(in_channels, dim, kernel_size=5, stride=1, padding=2),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim, dim * 2, kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim * 2, dim * 4, kernel_size=3, stride=(1, 2, 2), padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim * 4, dim * 4, kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
        )

    @staticmethod
    def _make_output_head(hidden_dim, dim, color_channels):
        return nn.Sequential(
            nn.ConvTranspose3d(
                hidden_dim,
                dim * 2,
                kernel_size=(1, 3, 3),
                stride=(1, 2, 2),
                padding=(0, 1, 1),
                output_padding=(0, 1, 1),
            ),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim * 2, dim, kernel_size=1, stride=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(dim, color_channels, kernel_size=3, stride=1, padding=1),
        )

    def bayer_init(self, y, Phi, Phi_s):
        bayer = [[0, 0], [0, 1], [1, 0], [1, 1]]
        b, f, h, w = Phi.shape
        y_bayer = torch.zeros(b, 1, h // 2, w // 2, 4, device=y.device, dtype=y.dtype)
        Phi_bayer = torch.zeros(b, f, h // 2, w // 2, 4, device=Phi.device, dtype=Phi.dtype)
        Phi_s_bayer = torch.zeros(b, 1, h // 2, w // 2, 4, device=Phi_s.device, dtype=Phi_s.dtype)

        for ib, ba in enumerate(bayer):
            y_bayer[..., ib] = y[:, :, ba[0]::2, ba[1]::2]
            Phi_bayer[..., ib] = Phi[:, :, ba[0]::2, ba[1]::2]
            Phi_s_bayer[..., ib] = Phi_s[:, :, ba[0]::2, ba[1]::2]

        y_bayer = rearrange(y_bayer, "b f h w ba -> (b ba) f h w")
        Phi_bayer = rearrange(Phi_bayer, "b f h w ba -> (b ba) f h w")
        Phi_s_bayer = rearrange(Phi_s_bayer, "b f h w ba -> (b ba) f h w")

        x = At(y_bayer, Phi_bayer)
        yb = A(x, Phi_bayer)
        x = x + At(torch.div(y_bayer - yb, Phi_s_bayer), Phi_bayer)

        x = rearrange(x, "(b ba) f h w -> b f h w ba", b=b)
        x_bayer = torch.zeros(b, f, h, w, device=y.device, dtype=x.dtype)
        for ib, ba in enumerate(bayer):
            x_bayer[:, :, ba[0]::2, ba[1]::2] = x[..., ib]
        return x_bayer.unsqueeze(1)

    def _prepare_main_events(self, events):
        if events.dim() == 4:
            events = events.unsqueeze(2)
        if events.dim() != 5:
            raise ValueError(f"main events must be [B,F,Bin,H,W], got {tuple(events.shape)}")
        return events.permute(0, 2, 1, 3, 4).contiguous()

    def _prepare_it_events(self, events):
        if events.dim() == 5:
            events = events.unsqueeze(3)
        if events.dim() != 6:
            raise ValueError(f"interpolation events must be [B,2,F,Bin,H,W], got {tuple(events.shape)}")
        _, directions, _, _, _, _ = events.shape
        if directions != 2:
            raise ValueError(f"interpolation events direction dimension must be 2, got {directions}")
        before_events = events[:, 0].permute(0, 2, 1, 3, 4).contiguous()
        after_events = events[:, 1].permute(0, 2, 1, 3, 4).contiguous()
        return before_events, after_events

    def _fuse_interpolation_tokens(self, main_token, before_token, after_token):
        if main_token.shape != before_token.shape or main_token.shape != after_token.shape:
            raise ValueError(
                "main/before-event/after-event token shapes differ: "
                f"main={tuple(main_token.shape)}, "
                f"before={tuple(before_token.shape)}, "
                f"after={tuple(after_token.shape)}"
            )

        frame_count = main_token.shape[2]
        if frame_count == 0:
            raise ValueError("interpolation fusion requires at least one main-frame token")

        # The final interpolation position has no following main frame, so it
        # is reconstructed from the preceding main frame and forward events.
        last_token = main_token[:, :, -1:] + before_token[:, :, -1:]
        if frame_count == 1:
            return last_token

        left_token = main_token[:, :, :-1] + before_token[:, :, :-1]
        right_token = main_token[:, :, 1:] + after_token[:, :, :-1]
        gate = self.it_fusion_gate(torch.cat([left_token, right_token], dim=1))
        middle_token = gate * left_token + (1.0 - gate) * right_token
        return torch.cat([middle_token, last_token], dim=2)

    def forward(self, y, events_split_by_cr_voxel, events_split_by_it_voxel, Phi, Phi_s, branch="all",):
        if branch not in {"main", "all"}:
            raise ValueError(f"branch must be 'main' or 'all', got {branch!r}")
        if self.color_channels == 3:
            x = self.bayer_init(y, Phi, Phi_s)
        else:
            x = At(y, Phi)
            yb = A(x, Phi)
            x = x + At((y - yb) / Phi_s, Phi)
            x = x.unsqueeze(1)

        main_frame_token = self.main_frame_token_gen(x)
        main_events = self._prepare_main_events(events_split_by_cr_voxel)
        main_event_token = self.main_event_token_gen(main_events)
        if main_frame_token.shape != main_event_token.shape:
            raise ValueError(
                f"main frame/event token shapes differ: frame={tuple(main_frame_token.shape)}, "
                f"event={tuple(main_event_token.shape)}"
            )

        main_out = main_frame_token + main_event_token
        for layer in self.layers:
            main_out = layer(main_out)

        main_rgb = self.main_frame_output(main_out)
        if branch == "main":
            if self.color_channels != 3:
                main_rgb = main_rgb.squeeze(1)
            return [main_rgb]

        before_events, after_events = self._prepare_it_events(
            events_split_by_it_voxel
        )
        before_token = self.it_before_event_token_gen(before_events)
        after_token = self.it_after_event_token_gen(after_events)
        it_out = self._fuse_interpolation_tokens(
            main_out, before_token, after_token
        )
        for layer in self.it_layers:
            it_out = layer(it_out)

        it_out = self.it_frame_output(it_out)
        final_out = torch.stack([main_rgb, it_out], dim=3).flatten(2, 3)

        if self.color_channels != 3:
            final_out = final_out.squeeze(1)
        return [final_out]