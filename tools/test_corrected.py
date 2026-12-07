import argparse
import os
import os.path as osp
import sys
import time

import einops
import numpy as np
import torch
from torch.utils.data import DataLoader


# 将项目根目录加入 Python 搜索路径，以便导入 cacti。
BASE_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.append(BASE_DIR)

from cacti.datasets.builder import build_dataset
from cacti.models.builder import build_model
from cacti.utils.config import Config
from cacti.utils.logger import Logger
from cacti.utils.mask import generate_masks
from cacti.utils.metrics import compare_psnr, compare_ssim
from cacti.utils.utils import (
    get_device_info,
    load_checkpoints,
    save_single_image,
)


# 这段测试代码在计算PSNR和SSIM的时候使用的是帧等权，而不是场景等权。

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)
    parser.add_argument("--work_dir", type=str)
    parser.add_argument("--weights", type=str)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        args.device = "cpu"
    return args


def synchronize_if_cuda(device):
    """只在 CUDA 设备上进行同步，避免 CPU 测试时报错。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def safe_mean(total, count):
    """计算平均值，并在计数为 0 时返回 0。"""
    return total / count if count > 0 else 0.0


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    device = torch.device(args.device)

    config_name = osp.splitext(osp.basename(args.config))[0]
    if args.work_dir is None:
        args.work_dir = osp.join("./work_dirs", config_name)

    mask, mask_s = generate_masks(
        cfg.test_data.mask_path,
        cfg.test_data.mask_shape,
    )

    if args.weights is None:
        args.weights = cfg.checkpoints

    test_dir = osp.join(args.work_dir, "test_images")
    log_dir = osp.join(args.work_dir, "test_log")
    os.makedirs(log_dir, exist_ok=True)
    logger = Logger(log_dir)

    dash_line = "-" * 80 + "\n"
    device_info = get_device_info()
    env_info = "\n".join(
        ["{}: {}".format(k, v) for k, v in device_info.items()]
    )
    logger.info(
        "GPU info:\n" + dash_line + env_info + "\n" + dash_line
    )

    test_data = build_dataset(cfg.test_data, {"mask": mask})
    data_loader = DataLoader(
        test_data,
        batch_size=1,
        shuffle=False,
    )

    model = build_model(cfg.model).to(device)
    logger.info("Load pre_train model...")
    resume_dict = torch.load(args.weights, map_location=device)
    if "model_state_dict" in resume_dict:
        model_state_dict = resume_dict["model_state_dict"]
    else:
        model_state_dict = resume_dict
    load_checkpoints(model, model_state_dict, strict=False)

    # 测试时必须切换到 eval 模式。
    model.eval()

    Phi = einops.repeat(mask, "cr h w -> b cr h w", b=1)
    Phi_s = einops.repeat(mask_s, "h w -> b 1 h w", b=1)
    Phi = torch.from_numpy(Phi).float().to(device)
    Phi_s = torch.from_numpy(Phi_s).float().to(device)

    # 保留原代码的分块尺寸检查。当前模型调用仍使用完整 Phi/Phi_s；
    # 若模型本身不负责分块，还需另外实现 measurement/event 的同步分块与拼接。
    if "partition" in cfg.test_data.keys():
        partition = cfg.test_data.partition
        _, _, phi_h, phi_w = Phi.shape
        part_h, part_w = partition.height, partition.width
        assert phi_h % part_h == 0 and phi_w % part_w == 0, (
            "图像无法整除分块！"
        )

    psnr_dict, ssim_dict = {}, {}
    main_psnr_dict, main_ssim_dict = {}, {}
    it_psnr_dict, it_ssim_dict = {}, {}

    # 这些列表仅用于保留“序列等权宏平均”，方便与旧结果比较。
    psnr_list, ssim_list = [], []
    main_psnr_list, main_ssim_list = [], []
    it_psnr_list, it_ssim_list = [], []

    # 整个数据集的逐帧累积量：最终数据集指标使用这些变量。
    dataset_psnr_sum = 0.0
    dataset_ssim_sum = 0.0
    dataset_frame_count = 0

    dataset_main_psnr_sum = 0.0
    dataset_main_ssim_sum = 0.0
    dataset_main_count = 0

    dataset_it_psnr_sum = 0.0
    dataset_it_ssim_sum = 0.0
    dataset_it_count = 0

    sum_time = 0.0
    time_count = 0

    for data_iter, data in enumerate(data_loader):
        # 当前序列的累积量。
        sequence_psnr_sum = 0.0
        sequence_ssim_sum = 0.0
        sequence_frame_count = 0

        sequence_main_psnr_sum = 0.0
        sequence_main_ssim_sum = 0.0
        sequence_main_count = 0

        sequence_it_psnr_sum = 0.0
        sequence_it_ssim_sum = 0.0
        sequence_it_count = 0

        batch_output = []

        (
            meas,
            gt,
            events_split_by_cr_voxel,
            events_split_by_it_voxel,
        ) = data

        # DataLoader 的 batch_size=1，去掉最外层 batch 维。
        gt = gt[0].numpy()
        meas = meas[0].float().to(device)
        events_split_by_cr_voxel = (
            events_split_by_cr_voxel[0].float().to(device)
        )
        events_split_by_it_voxel = (
            events_split_by_it_voxel[0].float().to(device)
        )

        num_group = meas.shape[0]

        sample_info = test_data.data_samples[data_iter]
        full_path = sample_info["img"]
        path_parts = full_path.split(osp.sep)
        sequence_name = path_parts[-3]

        for ii in range(num_group):
            single_gt = gt[ii]
            single_meas = meas[ii].unsqueeze(0).unsqueeze(0)
            single_event_cr = events_split_by_cr_voxel[ii].unsqueeze(0)
            single_event_it = events_split_by_it_voxel[ii].unsqueeze(0)

            with torch.inference_mode():
                synchronize_if_cuda(device)
                start = time.time()
                outputs = model(
                    single_meas,
                    single_event_cr,
                    single_event_it,
                    Phi,
                    Phi_s,
                )
                synchronize_if_cuda(device)
                run_time = time.time() - start

            # 每个序列的第一组作为预热，不纳入运行时间。
            if ii > 0:
                sum_time += run_time
                time_count += 1

            if not isinstance(outputs, list):
                outputs = [outputs]

            output = outputs[-1][0].detach().cpu().numpy().astype(np.float32)
            batch_output.append(output)

            # 彩色输出形状为 [3, T, H, W]；灰度输出为 [T, H, W]。
            if output.ndim == 4:
                out_frames = output.shape[1]
            elif output.ndim == 3:
                out_frames = output.shape[0]
            else:
                raise ValueError(
                    "不支持的模型输出形状：{}".format(output.shape)
                )

            if single_gt.shape[0] != out_frames:
                raise ValueError(
                    "GT 帧数与输出帧数不一致：GT={}, output={}, "
                    "sequence={}, group={}".format(
                        single_gt.shape[0],
                        out_frames,
                        sequence_name,
                        ii,
                    )
                )

            for jj in range(out_frames):
                if output.ndim == 4 and output.shape[0] == 3:
                    per_frame_rgb = output[:, jj]
                    rgb2raw = test_data.rgb2raw
                    per_frame_out = np.sum(
                        per_frame_rgb * rgb2raw,
                        axis=0,
                    )
                else:
                    per_frame_out = output[jj]

                per_frame_gt = single_gt[jj]

                # 保持原项目的 [0, 255] 指标输入约定。
                frame_psnr = float(
                    compare_psnr(
                        per_frame_gt * 255.0,
                        per_frame_out * 255.0,
                    )
                )
                frame_ssim = float(
                    compare_ssim(
                        per_frame_gt * 255.0,
                        per_frame_out * 255.0,
                    )
                )

                # 当前序列统计。
                sequence_psnr_sum += frame_psnr
                sequence_ssim_sum += frame_ssim
                sequence_frame_count += 1

                # 整个数据集逐帧统计。
                dataset_psnr_sum += frame_psnr
                dataset_ssim_sum += frame_ssim
                dataset_frame_count += 1

                # Python 从 0 开始计数：jj=0,2,... 对应第 1,3,... 帧。
                if jj % 2 == 0:
                    sequence_main_psnr_sum += frame_psnr
                    sequence_main_ssim_sum += frame_ssim
                    sequence_main_count += 1

                    dataset_main_psnr_sum += frame_psnr
                    dataset_main_ssim_sum += frame_ssim
                    dataset_main_count += 1
                else:
                    sequence_it_psnr_sum += frame_psnr
                    sequence_it_ssim_sum += frame_ssim
                    sequence_it_count += 1

                    dataset_it_psnr_sum += frame_psnr
                    dataset_it_ssim_sum += frame_ssim
                    dataset_it_count += 1

        # 当前序列的逐帧平均。
        sequence_psnr = safe_mean(
            sequence_psnr_sum,
            sequence_frame_count,
        )
        sequence_ssim = safe_mean(
            sequence_ssim_sum,
            sequence_frame_count,
        )
        sequence_main_psnr = safe_mean(
            sequence_main_psnr_sum,
            sequence_main_count,
        )
        sequence_main_ssim = safe_mean(
            sequence_main_ssim_sum,
            sequence_main_count,
        )
        sequence_it_psnr = safe_mean(
            sequence_it_psnr_sum,
            sequence_it_count,
        )
        sequence_it_ssim = safe_mean(
            sequence_it_ssim_sum,
            sequence_it_count,
        )

        logger.info(
            (
                "{}, Mean PSNR: {:.4f} Mean SSIM: {:.4f} | "
                "Main PSNR: {:.4f} Main SSIM: {:.4f} | "
                "IT PSNR: {:.4f} IT SSIM: {:.4f} | Frames: {}."
            ).format(
                sequence_name,
                sequence_psnr,
                sequence_ssim,
                sequence_main_psnr,
                sequence_main_ssim,
                sequence_it_psnr,
                sequence_it_ssim,
                sequence_frame_count,
            )
        )

        psnr_list.append(sequence_psnr)
        ssim_list.append(sequence_ssim)
        main_psnr_list.append(sequence_main_psnr)
        main_ssim_list.append(sequence_main_ssim)
        it_psnr_list.append(sequence_it_psnr)
        it_ssim_list.append(sequence_it_ssim)

        psnr_dict[sequence_name] = sequence_psnr
        ssim_dict[sequence_name] = sequence_ssim
        main_psnr_dict[sequence_name] = sequence_main_psnr
        main_ssim_dict[sequence_name] = sequence_main_ssim
        it_psnr_dict[sequence_name] = sequence_it_psnr
        it_ssim_dict[sequence_name] = sequence_it_ssim

        out = np.asarray(batch_output)
        image_dir = osp.join(test_dir, sequence_name)
        os.makedirs(image_dir, exist_ok=True)
        for j in range(out.shape[0]):
            save_single_image(
                out[j],
                image_dir,
                j,
                name=config_name,
            )

    average_run_time = safe_mean(sum_time, time_count)
    logger.info(
        "Average Run Time:\n"
        + dash_line
        + "{:.4f} s.".format(average_run_time)
        + "\n"
        + dash_line
    )

    # 正确的整个数据集逐帧平均：长序列会按其实际帧数获得相应权重。
    psnr_dict["psnr_mean"] = safe_mean(
        dataset_psnr_sum,
        dataset_frame_count,
    )
    ssim_dict["ssim_mean"] = safe_mean(
        dataset_ssim_sum,
        dataset_frame_count,
    )
    main_psnr_dict["main_psnr_mean"] = safe_mean(
        dataset_main_psnr_sum,
        dataset_main_count,
    )
    main_ssim_dict["main_ssim_mean"] = safe_mean(
        dataset_main_ssim_sum,
        dataset_main_count,
    )
    it_psnr_dict["it_psnr_mean"] = safe_mean(
        dataset_it_psnr_sum,
        dataset_it_count,
    )
    it_ssim_dict["it_ssim_mean"] = safe_mean(
        dataset_it_ssim_sum,
        dataset_it_count,
    )

    # 同时输出旧代码所使用的序列等权宏平均，便于核对新旧结果。
    logger.info(
        (
            "Sequence-macro averages (old aggregation): "
            "PSNR {:.4f}, SSIM {:.4f}, "
            "Main PSNR {:.4f}, Main SSIM {:.4f}, "
            "IT PSNR {:.4f}, IT SSIM {:.4f}."
        ).format(
            float(np.mean(psnr_list)) if psnr_list else 0.0,
            float(np.mean(ssim_list)) if ssim_list else 0.0,
            float(np.mean(main_psnr_list)) if main_psnr_list else 0.0,
            float(np.mean(main_ssim_list)) if main_ssim_list else 0.0,
            float(np.mean(it_psnr_list)) if it_psnr_list else 0.0,
            float(np.mean(it_ssim_list)) if it_ssim_list else 0.0,
        )
    )

    logger.info(
        "Dataset frame counts: total={}, main={}, interpolation={}.".format(
            dataset_frame_count,
            dataset_main_count,
            dataset_it_count,
        )
    )

    psnr_str = ", ".join(
        ["{}: {:.4f}".format(key, value) for key, value in psnr_dict.items()]
    )
    ssim_str = ", ".join(
        ["{}: {:.4f}".format(key, value) for key, value in ssim_dict.items()]
    )
    main_psnr_str = ", ".join(
        [
            "{}: {:.4f}".format(key, value)
            for key, value in main_psnr_dict.items()
        ]
    )
    main_ssim_str = ", ".join(
        [
            "{}: {:.4f}".format(key, value)
            for key, value in main_ssim_dict.items()
        ]
    )
    it_psnr_str = ", ".join(
        [
            "{}: {:.4f}".format(key, value)
            for key, value in it_psnr_dict.items()
        ]
    )
    it_ssim_str = ", ".join(
        [
            "{}: {:.4f}".format(key, value)
            for key, value in it_ssim_dict.items()
        ]
    )

    logger.info(
        "Mean PSNR:\n"
        + dash_line
        + psnr_str
        + ".\n"
        + dash_line
    )
    logger.info(
        "Mean SSIM:\n"
        + dash_line
        + ssim_str
        + ".\n"
        + dash_line
    )
    logger.info(
        "Main Branch PSNR:\n"
        + dash_line
        + main_psnr_str
        + ".\n"
        + dash_line
    )
    logger.info(
        "Main Branch SSIM:\n"
        + dash_line
        + main_ssim_str
        + ".\n"
        + dash_line
    )
    logger.info(
        "Interpolation Branch PSNR:\n"
        + dash_line
        + it_psnr_str
        + ".\n"
        + dash_line
    )
    logger.info(
        "Interpolation Branch SSIM:\n"
        + dash_line
        + it_ssim_str
        + ".\n"
        + dash_line
    )


if __name__ == "__main__":
    main()
