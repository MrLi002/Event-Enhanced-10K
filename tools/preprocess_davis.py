import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

BASE_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.append(BASE_DIR)

from cacti.datasets.builder import build_dataset
from cacti.utils.config import Config
from cacti.utils.mask import generate_masks


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute RGB patches and event voxels for cached training."
    )
    parser.add_argument("config", type=str)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--float32_events",
        action="store_true",
        help="Store event voxels as float32 instead of the default float16.",
    )
    return parser.parse_args()


def cfg_get(cfg, key, default=None):
    return cfg[key] if key in cfg.keys() else default


def get_source_config(cfg):
    source_cfg = cfg_get(cfg, "preprocess_data", cfg.train_data)
    source_cfg = dict(source_cfg)
    source_cfg["type"] = "DavisBayerData"
    source_cfg["pipeline"] = []
    source_cfg.pop("cache_root", None)
    if "data_root" not in source_cfg:
        raise KeyError(
            "The preprocessing dataset needs data_root. Add a preprocess_data "
            "section containing the raw image/event directory."
        )
    return source_cfg


def resolve_output_dir(args, cfg):
    if args.output_dir is not None:
        return osp.abspath(osp.expanduser(args.output_dir))
    cache_root = cfg_get(cfg, "cache_root")
    if cache_root is None and "cache_root" in cfg.train_data.keys():
        cache_root = cfg.train_data.cache_root
    if cache_root is None:
        raise ValueError(
            "No cache output directory was provided. Set cache_root in the "
            "config or pass --output_dir."
        )
    return osp.abspath(osp.expanduser(cache_root))


def prepare_output_dir(output_dir, overwrite):
    os.makedirs(output_dir, exist_ok=True)
    existing = [
        name
        for name in os.listdir(output_dir)
        if name.startswith("sample_") and name.endswith(".pt")
    ]
    if existing and not overwrite:
        raise FileExistsError(
            f"Found {len(existing)} existing cache files in {output_dir}. "
            "Use a new directory or pass --overwrite."
        )
    if overwrite:
        for name in existing:
            os.remove(osp.join(output_dir, name))
        metadata_path = osp.join(output_dir, "metadata.json")
        if osp.isfile(metadata_path):
            os.remove(metadata_path)


def to_cache_tensors(sample, event_dtype):
    gt, _, ev_cr, ev_it = sample
    if not torch.is_tensor(gt):
        gt = torch.from_numpy(np.ascontiguousarray(gt))
    if not torch.is_tensor(ev_cr):
        ev_cr = torch.from_numpy(np.ascontiguousarray(ev_cr))
    if not torch.is_tensor(ev_it):
        ev_it = torch.from_numpy(np.ascontiguousarray(ev_it))

    gt = gt.float().clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
    ev_cr = ev_cr.to(dtype=event_dtype)
    ev_it = ev_it.to(dtype=event_dtype)
    return {"gt": gt, "ev_cr": ev_cr, "ev_it": ev_it}


def atomic_torch_save(data, path):
    temporary_path = path + ".tmp"
    torch.save(data, temporary_path)
    os.replace(temporary_path, path)


def main():
    args = parse_args()
    if args.workers < 0:
        raise ValueError(f"--workers must be non-negative, got {args.workers}")

    cfg = Config.fromfile(args.config)
    source_cfg = get_source_config(cfg)
    output_dir = resolve_output_dir(args, cfg)
    prepare_output_dir(output_dir, args.overwrite)

    mask, _ = generate_masks(source_cfg["mask_path"], source_cfg["mask_shape"])
    dataset = build_dataset(source_cfg, {"mask": mask})
    if len(dataset) == 0:
        raise ValueError(
            "The raw dataset contains no valid samples. Check data_root, image "
            "size, event count, jump, and mask_shape."
        )

    loader_kwargs = {}
    if args.workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=2,
        )
    loader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        **loader_kwargs,
    )

    event_dtype = torch.float32 if args.float32_events else torch.float16
    for index, sample in enumerate(tqdm(loader, total=len(dataset))):
        cache = to_cache_tensors(sample, event_dtype)
        output_path = osp.join(output_dir, f"sample_{index:08d}.pt")
        atomic_torch_save(cache, output_path)

    metadata = {
        "format_version": 1,
        "source_data_root": source_cfg["data_root"],
        "num_samples": len(dataset),
        "num_bins": int(source_cfg.get("num_bins", 5)),
        "ratio": int(mask.shape[0]),
        "total_frames": int(mask.shape[0] * 2),
        "height": int(mask.shape[1]),
        "width": int(mask.shape[2]),
        "event_dtype": str(event_dtype),
    }
    metadata_path = osp.join(output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)

    print(f"Cached {len(dataset)} samples in: {output_dir}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
