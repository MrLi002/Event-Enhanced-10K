import json
import os
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .builder import DATASETS


@DATASETS.register_module
class CachedDavisBayerData(Dataset):
    """Read precomputed RGB frames and event voxels for SCI training.

    Every cache file stores an unaugmented 16-frame RGB tensor plus the
    main/interpolation event voxels. Spatial augmentation is applied to all
    three tensors together, and the Bayer SCI measurement is generated from
    the augmented RGB frames with the current training mask.
    """

    def __init__(self, cache_root, *args, **kwargs):
        self.cache_root = cache_root
        self.mask = kwargs["mask"]
        self.pipeline = kwargs.get("pipeline", [])
        self.num_bins = kwargs.get("num_bins", 5)
        self.ratio, self.mask_h, self.mask_w = self.mask.shape
        self.total_frames = self.ratio * 2

        if self.mask_h % 2 or self.mask_w % 2:
            raise ValueError(
                f"Bayer cache training requires even spatial sizes, got "
                f"{(self.mask_h, self.mask_w)}"
            )
        if not osp.isdir(cache_root):
            raise FileNotFoundError(
                f"cache_root does not exist: {cache_root}. "
                "Run tools/preprocess_davis.py before training."
            )

        self.cache_files = sorted(
            osp.join(cache_root, name)
            for name in os.listdir(cache_root)
            if name.startswith("sample_") and name.endswith(".pt")
        )
        if not self.cache_files:
            raise FileNotFoundError(
                f"No sample_*.pt cache files found in {cache_root}. "
                "Run tools/preprocess_davis.py before training."
            )

        self.mask_tensor = torch.from_numpy(self.mask).float()
        self.rgb2raw_tensor = self._build_bayer_map()
        self._validate_pipeline()
        self._validate_metadata()
        self._validate_sample(self._load_cache(self.cache_files[0]), self.cache_files[0])

    def _build_bayer_map(self):
        rgb2raw = torch.zeros(3, self.mask_h, self.mask_w, dtype=torch.float32)
        rgb2raw[0, 0::2, 0::2] = 1.0
        rgb2raw[1, 0::2, 1::2] = 1.0
        rgb2raw[1, 1::2, 0::2] = 1.0
        rgb2raw[2, 1::2, 1::2] = 1.0
        return rgb2raw

    def _validate_pipeline(self):
        supported = {"RandomRotation", "Flip", "RandomCrop"}
        for transform in self.pipeline:
            transform_type = transform["type"]
            if transform_type not in supported:
                raise ValueError(
                    f"CachedDavisBayerData does not support pipeline transform "
                    f"{transform_type!r}. Supported transforms: {sorted(supported)}"
                )
            if transform_type == "RandomCrop":
                crop_h = transform["crop_h"]
                crop_w = transform["crop_w"]
                if (crop_h, crop_w) != (self.mask_h, self.mask_w):
                    raise ValueError(
                        "Cached RandomCrop must equal the mask size; generate a "
                        "new cache when changing the training crop size."
                    )

    def _validate_metadata(self):
        metadata_path = osp.join(self.cache_root, "metadata.json")
        if not osp.isfile(metadata_path):
            return
        with open(metadata_path, "r", encoding="utf-8") as stream:
            metadata = json.load(stream)

        expected = {
            "num_bins": self.num_bins,
            "ratio": self.ratio,
            "total_frames": self.total_frames,
            "height": self.mask_h,
            "width": self.mask_w,
        }
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if mismatches:
            details = ", ".join(
                f"{key}: cache={actual}, config={expected_value}"
                for key, (actual, expected_value) in mismatches.items()
            )
            raise ValueError(f"Cache metadata does not match the config: {details}")
        if metadata.get("num_samples") != len(self.cache_files):
            raise ValueError(
                "Cache is incomplete: metadata expects "
                f"{metadata.get('num_samples')} samples, found {len(self.cache_files)}"
            )

    @staticmethod
    def _load_cache(path):
        return torch.load(path, map_location="cpu")

    def _validate_sample(self, data, path):
        required = {"gt", "ev_cr", "ev_it"}
        missing = required - set(data)
        if missing:
            raise KeyError(f"Cache file {path} is missing keys: {sorted(missing)}")

        expected_shapes = {
            "gt": (3, self.total_frames, self.mask_h, self.mask_w),
            "ev_cr": (self.ratio, self.num_bins, self.mask_h, self.mask_w),
            "ev_it": (2, self.ratio, self.num_bins, self.mask_h, self.mask_w),
        }
        for key, expected_shape in expected_shapes.items():
            actual_shape = tuple(data[key].shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"Cache tensor {key} in {path} has shape {actual_shape}, "
                    f"expected {expected_shape}"
                )

    @staticmethod
    def _rotate_tensors(gt, ev_cr, ev_it, angle):
        h, w = gt.shape[-2:]
        flat_gt = gt.reshape(-1, h, w)
        flat_cr = ev_cr.reshape(-1, h, w)
        flat_it = ev_it.reshape(-1, h, w)
        channel_counts = [flat_gt.shape[0], flat_cr.shape[0], flat_it.shape[0]]
        stacked = torch.cat([flat_gt, flat_cr, flat_it], dim=0).unsqueeze(0)

        radians = np.deg2rad(angle)
        cosine = float(np.cos(radians))
        sine = float(np.sin(radians))
        theta = stacked.new_tensor(
            [[[cosine, -sine, 0.0], [sine, cosine, 0.0]]]
        )
        grid = F.affine_grid(theta, stacked.shape, align_corners=False)
        rotated = F.grid_sample(
            stacked,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(0)

        flat_gt, flat_cr, flat_it = torch.split(rotated, channel_counts, dim=0)
        return (
            flat_gt.reshape_as(gt),
            flat_cr.reshape_as(ev_cr),
            flat_it.reshape_as(ev_it),
        )

    def _apply_augmentation(self, gt, ev_cr, ev_it):
        for transform in self.pipeline:
            transform_type = transform["type"]
            if transform_type == "RandomRotation":
                ratio = transform.get("rotation_ratio", 0.5)
                if np.random.random() < ratio:
                    degrees = transform["degrees"]
                    if isinstance(degrees, (tuple, list)):
                        low, high = degrees
                    else:
                        degrees = abs(float(degrees))
                        low, high = -degrees, degrees
                    angle = np.random.uniform(low, high)
                    gt, ev_cr, ev_it = self._rotate_tensors(
                        gt, ev_cr, ev_it, angle
                    )
            elif transform_type == "Flip":
                if np.random.random() >= transform.get("flip_ratio", 0.5):
                    continue
                direction = transform.get("direction", "horizontal")
                if direction == "horizontal":
                    dims = (-1,)
                elif direction == "vertical":
                    dims = (-2,)
                elif direction == "diagonal":
                    dims = (-2, -1)
                else:
                    raise ValueError(f"Unsupported flip direction: {direction}")
                gt = torch.flip(gt, dims=dims)
                ev_cr = torch.flip(ev_cr, dims=dims)
                ev_it = torch.flip(ev_it, dims=dims)
            elif transform_type == "RandomCrop":
                # The offline cache already contains exactly one mask-sized patch.
                continue
        return gt.contiguous(), ev_cr.contiguous(), ev_it.contiguous()

    def _generate_measurement(self, gt):
        encoding_gt = gt[:, 0::2]
        if encoding_gt.shape[1] != self.ratio:
            raise ValueError(
                f"Expected {self.ratio} encoded frames, got {encoding_gt.shape[1]}"
            )
        raw_frames = torch.sum(
            encoding_gt * self.rgb2raw_tensor[:, None], dim=0
        )
        return torch.sum(raw_frames * self.mask_tensor, dim=0)

    def __getitem__(self, index):
        path = self.cache_files[index]
        data = self._load_cache(path)

        gt = data["gt"]
        if gt.dtype == torch.uint8:
            gt = gt.float().div_(255.0)
        else:
            gt = gt.float()
        ev_cr = data["ev_cr"].float()
        ev_it = data["ev_it"].float()

        gt, ev_cr, ev_it = self._apply_augmentation(gt, ev_cr, ev_it)
        meas = self._generate_measurement(gt)
        return gt, meas, ev_cr, ev_it

    def __len__(self):
        return len(self.cache_files)
