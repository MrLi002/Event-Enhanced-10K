import os
import os.path as osp

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.event import event as ev
from ..utils.event import representation
from .builder import DATASETS
from .pipelines import Compose
from .pipelines.builder import build_pipeline


@DATASETS.register_module
class DavisBayerData(Dataset):
    """DAVIS Bayer simulation dataset for event-enhanced SCI training.

    The dataset builds 16-frame windows with 15 adjacent event files. The SCI
    branch uses the events merged pairwise into 8 temporal positions, while the
    interpolation branch keeps forward V1 events and reversed V2 events as two
    separate directions.
    """

    def __init__(self, data_root, *args, **kwargs):
        self.data_dir = data_root
        self.mask = kwargs["mask"]
        self.num_bins = kwargs.get("num_bins", 5)
        self.ratio, self.mask_h, self.mask_w = self.mask.shape
        self.total_frames = self.ratio * 2
        self.jump = kwargs.get("jump", 1)
        self.pipeline = Compose(kwargs["pipeline"])
        self.gene_meas = build_pipeline(kwargs["gene_meas"])
        self.data_files = []

        if not osp.isdir(data_root):
            raise FileNotFoundError(f"data_root does not exist: {data_root}")

        self.rgb2raw = self._build_bayer_map()
        self._collect_files(data_root)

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

    @staticmethod
    def _generate_patch_starts(length, patch_size):
        """Generate regular starts and append one edge-aligned patch.

        The regular grid uses ``patch_size`` as its stride. When its final
        patch does not reach the image boundary, one additional start is
        placed at ``length - patch_size`` so that no right/bottom pixels are
        discarded.
        """
        if length < patch_size:
            return []

        starts = list(range(0, length - patch_size + 1, patch_size))
        edge_start = length - patch_size
        if starts[-1] != edge_start:
            starts.append(edge_start)
        return starts

    def _collect_files(self, data_root):
        for sequence_name in sorted(os.listdir(data_root)):
            sequence_path = osp.join(data_root, sequence_name)
            image_dir = osp.join(sequence_path, "images")
            event_dir = osp.join(sequence_path, "events")
            if not osp.isdir(image_dir) or not osp.isdir(event_dir):
                continue

            image_filenames = sorted(f for f in os.listdir(image_dir) if f.endswith(".png"))
            event_filenames = sorted(f for f in os.listdir(event_dir) if f.endswith(".npz"))
            if not image_filenames:
                continue
            first_image_path = osp.join(image_dir, image_filenames[0])
            first_img = cv2.imread(first_image_path, cv2.IMREAD_COLOR)
            if first_img is None:
                raise FileNotFoundError(f"Failed to read image: {first_image_path}")
            image_h, image_w = first_img.shape[:2]
            if image_h < self.mask_h or image_w < self.mask_w:
                continue
            # Use a regular non-overlapping grid, then add one patch aligned
            # with the right/bottom edge when a remainder exists. The last
            # patch may overlap its neighbour, but every source pixel is
            # covered by at least one patch.
            top_starts = self._generate_patch_starts(image_h, self.mask_h)
            left_starts = self._generate_patch_starts(image_w, self.mask_w)
            patch_origins = [
                (top, left)
                for top in top_starts
                for left in left_starts
            ]
            max_start = min(
                len(image_filenames) - self.total_frames,
                len(event_filenames) - (self.total_frames - 1),
            )
            if max_start < 0:
                continue

            for start_idx in range(0, max_start + 1, self.jump):
                img_paths = [
                    osp.join(image_dir, image_filenames[i])
                    for i in range(start_idx, start_idx + self.total_frames)
                ]
                evt_paths = [
                    osp.join(event_dir, event_filenames[i])
                    for i in range(start_idx, start_idx + self.total_frames - 1)
                ]
                for top, left in patch_origins:
                    self.data_files.append((img_paths, evt_paths, top, left))

    @staticmethod
    def _merge_pairwise(event_list):
        merged = []
        for i in range(0, len(event_list), 2):
            if i + 1 < len(event_list):
                merged.append(event_list[i].merge(event_list[i + 1]))
            else:
                merged.append(event_list[i])
        return merged

    def _to_voxel_stack(self, event_list):
        return torch.stack(
            [representation.to_voxel_grid(seq, self.num_bins) for seq in event_list], dim=0
        )

    def __getitem__(self, index):
        img_paths, evt_paths, patch_top, patch_left = self.data_files[index]

        raw_imgs = []
        for path in img_paths:
            img = cv2.imread(path)
            if img is None:
                raise FileNotFoundError(f"Failed to read image: {path}")
            raw_imgs.append(img)

        h_orig, w_orig = raw_imgs[0].shape[:2]
        for path, img in zip(img_paths, raw_imgs):
            if img.shape[:2] != (h_orig, w_orig):
                raise ValueError(
                    f"All frames in one sample must have the same size; "
                    f"expected {(h_orig, w_orig)}, got {img.shape[:2]} for {path}"
                )
        # 每个事件文件只读取一次
        events = [
            ev.EventSequence.from_npz_files([p], h_orig, w_orig)
            for p in evt_paths
        ]

        # 主分支事件：相邻两段事件合并
        ev_all = self._merge_pairwise(events)

        # 子分支前向事件：直接复用已经读取的对象
        ev_v1 = events[0::2]

        # 子分支反向事件：reversed()内部会先复制，不会修改events中的原对象
        ev_v2 = [
            e.reversed()
            for e in events[1::2]
        ]

        # Crop this grid patch using identical coordinates for frames and all
        # event branches, then apply spatial augmentation to the patch.
        patch_imgs = [
            img[
            patch_top:patch_top + self.mask_h,
            patch_left:patch_left + self.mask_w,
            ]
            for img in raw_imgs
        ]

        patch_ev_all = [
            e.crop(
                patch_left,
                patch_top,
                self.mask_w,
                self.mask_h,
            )
            for e in ev_all
        ]

        patch_ev_v1 = [
            e.crop(
                patch_left,
                patch_top,
                self.mask_w,
                self.mask_h,
            )
            for e in ev_v1
        ]

        patch_ev_v2 = [
            e.crop(
                patch_left,
                patch_top,
                self.mask_w,
                self.mask_h,
            )
            for e in ev_v2
        ]

        data_dict = self.pipeline({
            "imgs": patch_imgs,
            "ev_all": patch_ev_all,
            "ev_v1": patch_ev_v1,
            "ev_v2": patch_ev_v2,
        })
        imgs = data_dict["imgs"]
        ev_all = data_dict["ev_all"]
        ev_v1 = data_dict["ev_v1"]
        ev_v2 = data_dict["ev_v2"]

        ev_all_voxel = self._to_voxel_stack(ev_all)
        v1_voxel = self._to_voxel_stack(ev_v1)
        v2_voxel_raw = self._to_voxel_stack(ev_v2)
        _, _, h_cur, w_cur = v2_voxel_raw.shape
        zero_padding = torch.zeros(
            (self.ratio - v2_voxel_raw.shape[0], self.num_bins, h_cur, w_cur),
            dtype=v2_voxel_raw.dtype,
            device=v2_voxel_raw.device,
        )
        v2_voxel = torch.cat([v2_voxel_raw, zero_padding], dim=0)
        events_split_by_it_voxel = torch.stack([v1_voxel, v2_voxel], dim=0)

        encoding_imgs = [imgs[i] for i in range(0, self.total_frames, 2)]
        _, meas = self.gene_meas(encoding_imgs, self.mask, self.rgb2raw)

        gt_frames = []
        for img in imgs:
            img_tensor = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)
            gt_frames.append(img_tensor[::-1, :, :])
        gt = np.stack(gt_frames, axis=1)

        return gt, meas, ev_all_voxel, events_split_by_it_voxel

    def __len__(self):
        return len(self.data_files)