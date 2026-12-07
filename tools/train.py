import argparse
import json
import os
import os.path as osp
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

BASE_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.append(BASE_DIR)

from cacti.datasets.builder import build_dataset
from cacti.models.builder import build_model
from cacti.utils.config import Config
from cacti.utils.logger import Logger
from cacti.utils.loss_builder import build_loss
from cacti.utils.mask import generate_masks
from cacti.utils.optim_builder import build_optimizer
from cacti.utils.utils import get_device_info, load_checkpoints


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--local_rank", default=-1)
    args = parser.parse_args()

    if torch.cuda.is_available():
        args.device = args.device if args.device.startswith("cuda") else "cuda"
    else:
        args.device = "cpu"

    local_rank = int(args.local_rank)
    if args.distributed:
        args.device = torch.device("cuda", local_rank)
    return args


def cfg_get(cfg, key, default=None):
    return cfg[key] if key in cfg.keys() else default


def ensure_dirs(*dirs):
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)


def unpack_reconstruction_batch(data, data_type):
    if data_type == "MatlabBayerData":
        meas, gt, events_split_by_cr_voxel, events_split_by_it_voxel = data
    else:
        gt, meas, events_split_by_cr_voxel, events_split_by_it_voxel = data
    return gt, meas, events_split_by_cr_voxel, events_split_by_it_voxel


def build_loader(data_cfg, mask, data_cfg_root, shuffle):
    dataset = build_dataset(data_cfg, {"mask": mask})
    num_workers = data_cfg_root.workers_per_gpu
    loader_kwargs = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = cfg_get(
            data_cfg_root, "persistent_workers", True
        )
        loader_kwargs["prefetch_factor"] = cfg_get(
            data_cfg_root, "prefetch_factor", 2
        )
    loader = DataLoader(
        dataset=dataset,
        batch_size=data_cfg_root.samples_per_gpu,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=cfg_get(data_cfg_root, "pin_memory", True),
        **loader_kwargs,
    )
    return dataset, loader


def make_mask_tensors(mask, mask_s, device):
    phi = torch.from_numpy(mask).unsqueeze(0).float().to(device)
    phi_s = torch.from_numpy(mask_s).unsqueeze(0).unsqueeze(0).float().to(device)
    return phi, phi_s


def expand_masks(phi_base, phi_s_base, batch_size):
    phi = phi_base.expand(batch_size, -1, -1, -1)
    phi_s = phi_s_base.expand(batch_size, -1, -1, -1)
    return phi, phi_s


def prepare_batch(data, data_type, phi_base, phi_s_base, device):
    gt, meas, events_cr, events_it = unpack_reconstruction_batch(data, data_type)
    gt = gt.float().to(device, non_blocking=True)
    meas = meas.unsqueeze(1).float().to(device, non_blocking=True)
    events_cr = events_cr.float().to(device, non_blocking=True)
    events_it = events_it.float().to(device, non_blocking=True)
    phi, phi_s = expand_masks(phi_base, phi_s_base, meas.shape[0])
    return gt, meas, events_cr, events_it, phi, phi_s


def compute_reconstruction_loss(model_out, gt, mse_loss, stage="all"):
    gt_main = gt[:, :, 0::2]
    if stage == "main":
        main_mse = mse_loss(model_out, gt_main)
        zero = main_mse.detach().new_zeros(())
        return main_mse, main_mse, zero
    if stage not in {"sub", "all"}:
        raise ValueError(f"Unknown training stage: {stage}")

    gt_interp = gt[:, :, 1::2]
    out_main = model_out[:, :, 0::2]
    out_interp = model_out[:, :, 1::2]

    main_mse = mse_loss(out_main, gt_main)
    interp_mse = mse_loss(out_interp, gt_interp)
    loss = interp_mse if stage == "sub" else main_mse + 2 * interp_mse
    return loss, main_mse, interp_mse


def run_forward(model, meas, events_cr, events_it, phi, phi_s, branch="all"):
    model_out = model(meas, events_cr, events_it, phi, phi_s, branch=branch)
    if not isinstance(model_out, list):
        model_out = [model_out]
    return model_out[0]


def set_training_stage(model, stage, logger=None):
    """Freeze the inactive branch and enable the active branch."""
    bare_model = model.module if hasattr(model, "module") else model
    main_modules = [
        bare_model.main_frame_token_gen, bare_model.main_event_token_gen,
        bare_model.layers, bare_model.main_frame_output,
    ]
    sub_modules = [
        bare_model.it_before_event_token_gen,
        bare_model.it_after_event_token_gen,
        bare_model.it_fusion_gate,
        bare_model.it_layers,
        bare_model.it_frame_output,
    ]
    if stage not in {"main", "sub"}:
        raise ValueError(f"Unknown training stage: {stage}")
    for module in main_modules:
        module.requires_grad_(stage == "main")
    for module in sub_modules:
        module.requires_grad_(stage == "sub")
    if logger is not None:
        trainable = sum(p.numel() for p in bare_model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in bare_model.parameters() if not p.requires_grad)
        logger.info(
            f"Training stage '{stage}': trainable={trainable:,}, frozen={frozen:,}."
        )


def tensor_to_uint8_image(tensor, normalize=False):
    array = tensor.detach().float().cpu().numpy()
    if normalize:
        min_val = float(array.min())
        max_val = float(array.max())
        if max_val > min_val:
            array = (array - min_val) / (max_val - min_val)
        else:
            array = np.zeros_like(array)
    else:
        array = np.clip(array, 0.0, 1.0)

    array = (array * 255.0).round().astype(np.uint8)
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))[:, :, ::-1]
    return array


def save_training_samples(model_out,gt,save_root,epoch,step,max_samples=1,stage="all"):
    save_folder = osp.join(save_root, str(epoch), str(step))
    os.makedirs(save_folder, exist_ok=True)

    sample_count = min(model_out.shape[0], max_samples)

    for b in range(sample_count):
        frame_count = model_out.shape[2]

        for frame_idx in range(frame_count):
            if stage == "main":
                frame_type = "main"
                source_frame_idx = frame_idx * 2
            else:
                frame_type = "main" if frame_idx % 2 == 0 else "interp"
                source_frame_idx = frame_idx

            cv2.imwrite(
                osp.join(
                    save_folder,
                    f"b{b:02d}_f{source_frame_idx:02d}_{frame_type}_res.png",
                ),
                tensor_to_uint8_image(model_out[b, :, frame_idx]),
            )

            cv2.imwrite(
                osp.join(
                    save_folder,
                    f"b{b:02d}_f{source_frame_idx:02d}_{frame_type}_gt.png",
                ),
                tensor_to_uint8_image(gt[b, :, frame_idx]),
            )


def build_scheduler(optimizer, cfg):
    warmup_epochs = cfg_get(cfg, "warmup_epochs", 2)
    base_lr = cfg.optimizer["lr"]
    min_lr = cfg_get(cfg, "min_lr", 1e-6)
    total_epochs = cfg.runner.max_epochs

    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(max(warmup_epochs, 1))

        decay_epochs = max(total_epochs - warmup_epochs, 1)
        progress = min(max((current_epoch - warmup_epochs) / decay_epochs, 0.0), 1.0)
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        lr = min_lr + (base_lr - min_lr) * cosine_decay
        return lr / base_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_initial_weights(model, cfg, logger):
    if cfg.checkpoints is None:
        logger.info("No pre_train model")
        return

    logger.info("正在使用单分支预训练权重初始化主分支...")
    pretrained_dict = torch.load(cfg.checkpoints)
    if "model_state_dict" in pretrained_dict:
        pretrained_dict = pretrained_dict["model_state_dict"]

    mapped_dict = {}
    for key, value in pretrained_dict.items():
        new_key = key
        if key.startswith("token_gen"):
            new_key = key.replace("token_gen", "main_frame_token_gen")
        elif key.startswith("conv2"):
            new_key = key.replace("conv2", "main_frame_output")
        mapped_dict[new_key] = value

    model_dict = model.state_dict()
    matched_state_dict = {
        key: value
        for key, value in mapped_dict.items()
        if key in model_dict and value.shape == model_dict[key].shape
    }
    missing_keys = set(model_dict.keys()) - set(matched_state_dict.keys())

    logger.info(f"成功匹配到的层: {list(matched_state_dict)[:10]}... (共 {len(matched_state_dict)} 个)\n")
    logger.info(f"未匹配到的层: {list(missing_keys)[:10]}... (共 {len(missing_keys)} 个)")

    model_dict.update(matched_state_dict)
    model.load_state_dict(model_dict)
    logger.info("主分支初始化完成。")


def resume_if_needed(model, optimizer, scheduler, cfg, logger, device):
    if cfg.resume is None:
        return 0

    logger.info(f"Resume training from: {cfg.resume}")
    resume_dict = torch.load(cfg.resume, map_location=device)
    load_checkpoints(model, resume_dict["model_state_dict"])
    optimizer.load_state_dict(resume_dict["optim_state_dict"])

    if "scheduler_state_dict" in resume_dict:
        scheduler.load_state_dict(resume_dict["scheduler_state_dict"])
    else:
        logger.info(
            "Legacy checkpoint has no scheduler state; "
            "reconstructing the learning-rate schedule from its epoch."
        )
        completed_epochs = int(resume_dict["epoch"]) + 1
        for _ in range(completed_epochs):
            scheduler.step()

    if "torch_rng_state" in resume_dict:
        torch.set_rng_state(resume_dict["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in resume_dict:
        cuda_rng_states = resume_dict["cuda_rng_state_all"]
        for device_idx, rng_state in enumerate(
            cuda_rng_states[:torch.cuda.device_count()]
        ):
            torch.cuda.set_rng_state(rng_state.detach().cpu(), device=device_idx)
    if "numpy_rng_state" in resume_dict:
        np.random.set_state(resume_dict["numpy_rng_state"])
    if "python_rng_state" in resume_dict:
        random.setstate(resume_dict["python_rng_state"])

    start_epoch = int(resume_dict["epoch"]) + 1
    logger.info(f"Checkpoint restored. Continue from epoch {start_epoch}.")
    return start_epoch


def train_one_epoch(
    model,
    train_data_loader,
    train_data_type,
    mse_loss,
    optimizer,
    phi_base,
    phi_s_base,
    epoch,
    cfg,
    logger,
    writer,
    train_image_save_dir,
    device,
    stage,
):
    model.train()
    epoch_loss = 0.0
    start_time = time.time()
    iter_num = len(train_data_loader)

    for iteration, data in enumerate(train_data_loader):
        gt, meas, events_cr, events_it, phi, phi_s = prepare_batch(
            data, train_data_type, phi_base, phi_s_base, device
        )

        optimizer.zero_grad()
        branch = "main" if stage == "main" else "all"
        model_out = run_forward(model, meas, events_cr, events_it, phi, phi_s, branch)
        loss, main_mse, interp_mse = compute_reconstruction_loss(
            model_out, gt, mse_loss, stage
        )
        epoch_loss += loss.item()

        loss.backward()
        optimizer.step()

        if iteration % cfg.log_config.interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            iter_len = len(str(iter_num))
            spent_time = time.time() - start_time
            total_time = spent_time * iter_num / (iteration + 1)
            logger.info(
                "epoch: [{}][{:>{}}/{}], lr: {:.6f}, loss: {:.5f}, main_mse: {:.5f}, interp_mse: {:.5f}, spent_time: {:.2f}s, total_time: {:.2f}s".format(
                    epoch,
                    iteration,
                    iter_len,
                    iter_num,
                    lr,
                    loss.item(),
                    main_mse.item(),
                    interp_mse.item(),
                    spent_time,
                    total_time,
                )
            )
            writer.add_scalar("loss", loss.item(), epoch * iter_num + iteration)

        save_epoch_interval = cfg_get(cfg.save_image_config, "epoch_interval", 1)
        sample_count = cfg_get(cfg.save_image_config, "sample_count", 1)
        if (epoch % max(save_epoch_interval, 1)) == 0 and (iteration % cfg.save_image_config.interval) == 0:
            sample_gt = gt[:, :, 0::2] if stage == "main" else gt
            save_training_samples(
                model_out,
                sample_gt,
                train_image_save_dir,
                epoch,
                iteration,
                sample_count,
                stage=stage,
            )

    avg_loss = epoch_loss / max(iter_num, 1)
    logger.info("epoch: {}, avg_loss: {:.5f}, time: {:.2f}s.\n".format(epoch, avg_loss, time.time() - start_time))
    return avg_loss


def validate_one_epoch(model, val_data_loader, val_data_type, mse_loss, phi_base, phi_s_base, device):
    model.eval()
    total_loss = 0.0
    total_main_mse = 0.0
    total_interp_mse = 0.0
    total_batches = 0

    with torch.no_grad():
        for data in val_data_loader:
            gt, meas, events_cr, events_it, phi, phi_s = prepare_batch(
                data, val_data_type, phi_base, phi_s_base, device
            )
            model_out = run_forward(model, meas, events_cr, events_it, phi, phi_s)

            if model_out.shape != gt.shape:
                raise ValueError(
                    f"validation output/gt shapes differ: output={tuple(model_out.shape)}, gt={tuple(gt.shape)}"
                )

            loss, main_mse, interp_mse = compute_reconstruction_loss(model_out, gt, mse_loss)
            total_loss += loss.item()
            total_main_mse += main_mse.item()
            total_interp_mse += interp_mse.item()
            total_batches += 1

    total_batches = max(total_batches, 1)
    return (
        total_loss / total_batches,
        total_main_mse / total_batches,
        total_interp_mse / total_batches,
    )


def save_checkpoint(model, optimizer, scheduler, epoch, checkpoints_dir, distributed=False):
    save_model = model.module if distributed else model
    checkpoint_dict = {
        "epoch": epoch,
        "model_state_dict": save_model.state_dict(),
        "optim_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        checkpoint_dict["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint_dict, osp.join(checkpoints_dir, "epoch_" + str(epoch) + ".pth"))


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)

    if args.work_dir is None:
        args.work_dir = osp.join("./work_dirs", osp.splitext(osp.basename(args.config))[0])
    if args.resume is not None:
        cfg.resume = args.resume

    log_dir = osp.join(args.work_dir, "log")
    show_dir = osp.join(args.work_dir, "show")
    train_image_save_dir = osp.join(args.work_dir, "train_images")
    checkpoints_dir = osp.join(args.work_dir, "checkpoints")
    ensure_dirs(log_dir, show_dir, train_image_save_dir, checkpoints_dir)

    logger = Logger(log_dir)
    writer = SummaryWriter(log_dir=show_dir)

    dash_line = "-" * 80 + "\n"
    device_info = get_device_info()
    env_info = "\n".join(["{}: {}".format(k, v) for k, v in device_info.items()])
    device = args.device

    model = build_model(cfg.model).to(device)
    logger.info("GPU info:\n" + dash_line + env_info + "\n" + dash_line)
    logger.info("cfg info:\n" + dash_line + json.dumps(cfg, indent=4, default=str) + "\n" + dash_line)
    logger.info("Model info:\n" + dash_line + str(model) + "\n" + dash_line)

    mask, mask_s = generate_masks(cfg.train_data.mask_path, cfg.train_data.mask_shape)
    phi_base, phi_s_base = make_mask_tensors(mask, mask_s, device)

    _, train_data_loader = build_loader(cfg.train_data, mask, cfg.data, shuffle=True)
    train_data_type = cfg.train_data.type

    val_data_loader = None
    val_data_type = None
    eval_cfg = cfg_get(cfg, "eval")
    if eval_cfg is not None and eval_cfg.flag and "val_data" in cfg.keys():
        _, val_data_loader = build_loader(cfg.val_data, mask, cfg.data, shuffle=False)
        val_data_type = cfg.val_data.type

    optimizer = build_optimizer(cfg.optimizer, {"params": model.parameters()})
    scheduler = build_scheduler(optimizer, cfg)
    mse_loss = build_loss(cfg.mse_loss).to(device)

    if cfg.resume is None:
        load_initial_weights(model, cfg, logger)
    else:
        logger.info("Resume checkpoint is set; skip pre-trained weight initialization.")
    start_epoch = resume_if_needed(model, optimizer, scheduler, cfg, logger, device)
    total_epochs = cfg.runner.max_epochs
    main_branch_epochs = cfg_get(cfg.runner, "main_branch_epochs", total_epochs // 2)
    if not 0 < main_branch_epochs < total_epochs:
        raise ValueError(
            "runner.main_branch_epochs must satisfy "
            "0 < main_branch_epochs < runner.max_epochs; "
            f"got {main_branch_epochs} and {total_epochs}."
        )
    current_stage = None

    for epoch in range(start_epoch, total_epochs):
        stage = "main" if epoch < main_branch_epochs else "sub"
        if stage != current_stage:
            set_training_stage(model, stage, logger)
            current_stage = stage
        avg_loss = train_one_epoch(
            model,
            train_data_loader,
            train_data_type,
            mse_loss,
            optimizer,
            phi_base,
            phi_s_base,
            epoch,
            cfg,
            logger,
            writer,
            train_image_save_dir,
            device,
            stage,
        )

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Epoch [{epoch + 1}/{total_epochs}], stage: {stage}, "
            f"avg_loss: {avg_loss:.5f}, lr: {current_lr:.6f}"
        )

        if val_data_loader is not None and ((epoch + 1) % max(eval_cfg.interval, 1) == 0):
            val_loss, val_main_mse, val_interp_mse = validate_one_epoch(
                model,
                val_data_loader,
                val_data_type,
                mse_loss,
                phi_base,
                phi_s_base,
                device,
            )
            logger.info(
                "validation epoch: {}, val_loss: {:.5f}, val_main_mse: {:.5f}, val_interp_mse: {:.5f}".format(
                    epoch,
                    val_loss,
                    val_main_mse,
                    val_interp_mse,
                )
            )
            writer.add_scalar("val_loss", val_loss, epoch)
            writer.add_scalar("val_main_mse", val_main_mse, epoch)
            writer.add_scalar("val_interp_mse", val_interp_mse, epoch)

        if epoch % cfg.checkpoint_config.interval == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, checkpoints_dir, args.distributed
            )

    writer.close()


if __name__ == "__main__":
    main()



