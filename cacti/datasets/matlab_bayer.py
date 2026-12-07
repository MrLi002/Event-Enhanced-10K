import os
import os.path as osp

import h5py
import numpy as np
import scipy.io as scio
import torch
from torch.utils.data import Dataset

from ..utils.event import event as ev
from ..utils.event import representation
from .builder import DATASETS


@DATASETS.register_module
class MatlabBayerData(Dataset):
    """MATLAB Bayer simulation dataset used by the event-enhanced SCI experiment.

    Each sample directory is expected to contain:
        sequence/sci/*.mat      with variable ``orig`` storing RGB frames
        sequence/events/*.npz   one event file between each adjacent frame

    Returned event tensors follow the convention discussed in the model:
        ev_cr: [G, 8, num_bins, H, W]
        ev_it: [G, 2, 8, num_bins, H, W]
    """

    def __init__(self, data_root, *args, **kwargs):
        self.data_root = data_root
        self.mask = kwargs["mask"]
        self.num_bins = kwargs.get("num_bins", 5)
        self.cr, self.mask_h, self.mask_w = self.mask.shape
        self.total_frames = self.cr * 2
        self.data_samples = []

        if not osp.isdir(data_root):
            raise FileNotFoundError(f"data_root does not exist: {data_root}")

        for sequence_name in sorted(os.listdir(data_root)):
            sequence_path = osp.join(data_root, sequence_name)
            if not osp.isdir(sequence_path):
                continue

            sci_dir = osp.join(sequence_path, "sci")
            events_dir = osp.join(sequence_path, "events")
            if not (osp.isdir(sci_dir) and osp.isdir(events_dir)):
                continue

            sci_files = sorted(f for f in os.listdir(sci_dir) if f.endswith(".mat"))
            event_filenames = sorted(f for f in os.listdir(events_dir) if f.endswith(".npz"))
            if not sci_files or len(event_filenames) < self.total_frames - 1:
                continue

            self.data_samples.append({
                "img": osp.join(sci_dir, sci_files[0]),
                "event_dir": events_dir,
                "event_filenames": event_filenames,
            })

        self.rgb2raw = self._build_bayer_map()

    def _build_bayer_map(self):
        r = np.array([[1, 0], [0, 0]], dtype=np.float32)
        g1 = np.array([[0, 1], [0, 0]], dtype=np.float32)
        g2 = np.array([[0, 0], [1, 0]], dtype=np.float32)
        b = np.array([[0, 0], [0, 1]], dtype=np.float32)

        rgb2raw = np.zeros((3, self.mask_h, self.mask_w), dtype=np.float32)
        rgb2raw[0] = np.tile(r, (self.mask_h // 2, self.mask_w // 2))
        rgb2raw[1] = np.tile(g1, (self.mask_h // 2, self.mask_w // 2)) + np.tile(
            g2, (self.mask_h // 2, self.mask_w // 2)
        )
        rgb2raw[2] = np.tile(b, (self.mask_h // 2, self.mask_w // 2))
        return rgb2raw

    def _load_frames(self, sci_path):
        try:
            with h5py.File(sci_path, "r") as f:
                pic = f["orig"][()]
        except OSError:
            pic = scio.loadmat(sci_path)["orig"].transpose(3, 2, 0, 1)

        pic = pic.astype(np.float32) / 255.0
        if pic.ndim != 4:
            raise ValueError(f"Expected orig to be 4-D, got {pic.shape} from {sci_path}")
        if pic.shape[1] != 3:
            raise ValueError(f"Expected RGB frames [N,3,H,W], got {pic.shape} from {sci_path}")
        if pic.shape[2:] != (self.mask_h, self.mask_w):
            raise ValueError(
                f"Frame size {pic.shape[2:]} does not match mask {(self.mask_h, self.mask_w)}"
            )
        return pic

    def _load_single_event(self, path):
        return ev.EventSequence.from_npz_files([path], self.mask_h, self.mask_w)

    def _build_cr_voxel(self, event_paths):
        events = [self._load_single_event(p) for p in event_paths]
        merged = []
        for i in range(0, len(events), 2):
            if i + 1 < len(events):
                merged.append(events[i].merge(events[i + 1]))
            else:
                merged.append(events[i])
        return torch.stack(
            [representation.to_voxel_grid(seq, self.num_bins) for seq in merged], dim=0
        )

    def _build_it_voxel(self, event_paths):
        v1_paths = event_paths[0::2]
        v2_paths = event_paths[1::2]

        v1 = torch.stack(
            [representation.to_voxel_grid(self._load_single_event(p), self.num_bins) for p in v1_paths],
            dim=0,
        )
        v2_raw = torch.stack(
            [representation.to_voxel_grid(self._load_single_event(p).reversed(), self.num_bins) for p in v2_paths],
            dim=0,
        )
        zero_padding = torch.zeros(
            (self.cr - v2_raw.shape[0], self.num_bins, self.mask_h, self.mask_w),
            dtype=v2_raw.dtype,
            device=v2_raw.device,
        )
        v2 = torch.cat([v2_raw, zero_padding], dim=0)
        return torch.stack([v1, v2], dim=0)

    def __getitem__(self, index):
        sample = self.data_samples[index]
        pic = self._load_frames(sample["img"])
        event_dir = sample["event_dir"]
        event_filenames = sample["event_filenames"]

        num_groups = pic.shape[0] // self.total_frames
        # Event file k represents the interval between frame k and frame k + 1.
        # Consecutive 16-frame groups therefore start their events at
        # 0, 16, 32, ...; the boundary event between two groups is skipped.
        required_events = num_groups * self.total_frames - 1
        if num_groups == 0:
            raise ValueError(f"Not enough frames in {sample['img']}: got {pic.shape[0]}")
        if len(event_filenames) < required_events:
            raise ValueError(
                f"Not enough event files in {event_dir}: need {required_events}, got {len(event_filenames)}"
            )

        all_meas, all_gt, all_ev_cr, all_ev_it = [], [], [], []
        for group_idx in range(num_groups):
            start_f = group_idx * self.total_frames
            group_pic = pic[start_f:start_f + self.total_frames]
            pic_raw = np.sum(group_pic * self.rgb2raw[None, :, :, :], axis=1).astype(np.float32)

            meas = np.zeros((self.mask_h, self.mask_w), dtype=np.float32)
            for i in range(self.cr):
                meas += self.mask[i] * pic_raw[i * 2]

            # Keep the event window aligned with the first frame of this group.
            # For example, frames 16..31 use events 16..30, not 15..29.
            start_ev = start_f
            event_paths = [
                osp.join(event_dir, event_filenames[i])
                for i in range(start_ev, start_ev + self.total_frames - 1)
            ]

            all_meas.append(meas)
            all_gt.append(pic_raw)
            all_ev_cr.append(self._build_cr_voxel(event_paths))
            all_ev_it.append(self._build_it_voxel(event_paths))

        return (
            np.stack(all_meas, axis=0).astype(np.float32),
            np.stack(all_gt, axis=0).astype(np.float32),
            torch.stack(all_ev_cr, dim=0),
            torch.stack(all_ev_it, dim=0),
        )

    def __len__(self):
        return len(self.data_samples)

