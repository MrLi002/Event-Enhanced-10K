import os
import os.path as osp
import sys



# 获取当前脚本父目录的父目录，并将其加入系统路径，以便导入 cacti 包
BASE_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.append(BASE_DIR)

import torch
from torch.utils.data import DataLoader
# 导入 SCI 专用的工具函数：生成掩膜、保存图像、获取设备信息、加载权重
from cacti.utils.mask import generate_masks
from cacti.utils.utils import save_single_image, get_device_info, load_checkpoints
# 导入评估指标：峰值信噪比 (PSNR) 和 结构相似性 (SSIM)
from cacti.utils.metrics import compare_psnr, compare_ssim
from cacti.utils.config import Config
from cacti.models.builder import build_model
from cacti.datasets.builder import build_dataset
from cacti.utils.logger import Logger
import numpy as np
import argparse
import time
import einops  # 用于高效的张量维度变换


# 这段测试代码在计算PSNR和SSIM的时候使用的是场景等权，而不是帧等权。

def parse_args():
    # 解析命令行参数：配置文件、工作目录、权重路径和计算设备
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str)  # 配置文件路径
    parser.add_argument("--work_dir", type=str)  # 测试结果保存目录
    parser.add_argument("--weights", type=str)  # 模型权重路径
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    # 如果当前环境没有 CUDA，强制切换到 CPU
    if not torch.cuda.is_available():
        args.device = "cpu"
    return args


def main():
    global out_frames
    args = parse_args()
    # 读取 .py 配置文件
    cfg = Config.fromfile(args.config)

    device = args.device
    config_name = osp.splitext(osp.basename(args.config))[0]
    # 设置工作目录，默认为 work_dirs 下的配置同名文件夹
    if args.work_dir is None:
        args.work_dir = osp.join('./work_dirs', config_name)

    # 加载测试专用的掩膜 (mask)
    mask, mask_s = generate_masks(cfg.test_data.mask_path, cfg.test_data.mask_shape)
    cr = mask.shape[0]  # 获取压缩率 (Compression Ratio)

    # 确定权重路径：优先使用命令行参数，否则使用配置中的默认路径
    if args.weights is None:
        args.weights = cfg.checkpoints

    # 创建测试图像和日志的保存路径
    test_dir = osp.join(args.work_dir, "test_images")
    log_dir = osp.join(args.work_dir, "test_log")
    if not osp.exists(log_dir):
        os.makedirs(log_dir)
    logger = Logger(log_dir)  # 初始化日志

    # 打印 GPU 硬件信息和环境
    dash_line = '-' * 80 + '\n'
    device_info = get_device_info()
    env_info = '\n'.join(['{}: {}'.format(k, v) for k, v in device_info.items()])
    logger.info('GPU info:\n' + dash_line + env_info + '\n' + dash_line)

    # 构建测试数据集并创建数据加载器 (Batch Size 固定为 1)
    # DONE 对读取测试集进行修改，位于cacti/datasets/matlab_bayer.py
    test_data = build_dataset(cfg.test_data, {"mask": mask})
    data_loader = DataLoader(test_data, batch_size=1, shuffle=False)

    # 构建 STFormer 模型并移动到设备
    model = build_model(cfg.model).to(device)
    logger.info("Load pre_train model...")
    resume_dict = torch.load(args.weights)
    # 处理不同格式的权重字典
    if "model_state_dict" not in resume_dict.keys():
        model_state_dict = resume_dict
    else:
        model_state_dict = resume_dict["model_state_dict"]
    load_checkpoints(model, model_state_dict, strict=False)  # 严格加载权重

    # 将掩膜扩展为 Batch 形式并转为 Tensor
    Phi = einops.repeat(mask, 'cr h w -> b cr h w', b=1)
    Phi_s = einops.repeat(mask_s, 'h w -> b 1 h w', b=1)
    Phi = torch.from_numpy(Phi).to(args.device)
    Phi_s = torch.from_numpy(Phi_s).to(args.device)

    psnr_dict, ssim_dict = {}, {}
    main_psnr_dict, main_ssim_dict = {}, {}
    it_psnr_dict, it_ssim_dict = {}, {}
    psnr_list, ssim_list = [], []
    main_psnr_list, main_ssim_list = [], []
    it_psnr_list, it_ssim_list = [], []
    sum_time, time_count = 0.0, 0

    # 开始遍历测试集
    # FIXME 从测试集中读取到的数据包含测量值，真值和事件
    for data_iter, data in enumerate(data_loader):
        psnr, ssim = 0, 0
        main_psnr, main_ssim, main_count = 0, 0, 0
        it_psnr, it_ssim, it_count = 0, 0, 0
        batch_output = []  # 存储当前视频的重建结果
        meas, gt, events_split_by_cr_voxel, events_split_by_it_voxel = data  # 获取测量值和真值
        gt = gt[0].numpy()
        meas = meas[0].float().to(device)
        # DONE 读取事件数据
        events_split_by_cr_voxel = events_split_by_cr_voxel[0].float().to(args.device)
        events_split_by_it_voxel = events_split_by_it_voxel[0].float().to(args.device)
        num_group = meas.shape[0]



        # DONE 对文件名进行更改
        name = test_data.data_samples[data_iter]
        full_path = name['img']
        # 使用系统分隔符分割路径，提取场景所在的文件夹名（倒数第三级）
        path_parts = full_path.split(osp.sep)
        _name = path_parts[-3]

        # 处理测量值中的每一个时间步（通常 Batch 维度在这里代表时段）
        for ii in range(num_group):
            single_gt = gt[ii]
            single_meas = meas[ii].unsqueeze(0).unsqueeze(0)

            # FIXME 需要对事件体素网格增加维度，因为第一维必须是 batch 维度
            single_event_cr = events_split_by_cr_voxel[ii].unsqueeze(0)
            single_event_it = events_split_by_it_voxel[ii].unsqueeze(0)
            # 如果分块，根据索引选取对应位置的小掩膜

            with torch.no_grad():  # 推理模式，不计算梯度
                torch.cuda.synchronize()  # 同步 GPU 时间
                start = time.time()
                # 是否开启自动混合精度推理
                outputs = model(single_meas, single_event_cr,single_event_it, Phi, Phi_s)
                torch.cuda.synchronize()
                end = time.time()
                run_time = end - start
                # 跳过第一次推理时间（通常有初始化延迟），统计平均运行耗时
                if ii > 0:
                    sum_time += run_time
                    time_count += 1

            # 提取模型最后一层的输出并转为 CPU 上的 numpy 数组
            if not isinstance(outputs, list): outputs = [outputs]
            output = outputs[-1][0].cpu().numpy().astype(np.float32)


            batch_output.append(output)
            out_frames = output.shape[1] if output.ndim == 4 else output.shape[0]
            # 遍历每一帧计算 PSNR/SSIM 指标
            for jj in range(out_frames):
                if output.shape[0] == 3:  # 彩色图像逻辑
                    per_frame_out = output[:, jj]
                    rgb2raw = test_data.rgb2raw
                    per_frame_out = np.sum(per_frame_out * rgb2raw, axis=0)
                else:  # 灰度图像逻辑
                    per_frame_out = output[jj]
                per_frame_gt = single_gt[jj]
                # 计算并累加总指标；偶数帧来自主分支，奇数帧来自子分支。
                frame_psnr = compare_psnr(per_frame_gt * 255, per_frame_out * 255)
                frame_ssim = compare_ssim(per_frame_gt * 255, per_frame_out * 255)
                psnr += frame_psnr
                ssim += frame_ssim
                if jj % 2 == 0:
                    main_psnr += frame_psnr
                    main_ssim += frame_ssim
                    main_count += 1
                else:
                    it_psnr += frame_psnr
                    it_ssim += frame_ssim
                    it_count += 1

        # 计算当前测试序列的平均指标并记录日志
        meas_num = len(batch_output)
        psnr = psnr / (meas_num * out_frames)
        ssim = ssim / (meas_num * out_frames)
        main_psnr = main_psnr / max(main_count, 1)
        main_ssim = main_ssim / max(main_count, 1)
        it_psnr = it_psnr / max(it_count, 1)
        it_ssim = it_ssim / max(it_count, 1)
        logger.info(
            "{}, Mean PSNR: {:.4f} Mean SSIM: {:.4f} | Main PSNR: {:.4f} Main SSIM: {:.4f} | IT PSNR: {:.4f} IT SSIM: {:.4f}.".format(
                _name, psnr, ssim, main_psnr, main_ssim, it_psnr, it_ssim
            )
        )
        psnr_list.append(psnr)
        ssim_list.append(ssim)
        main_psnr_list.append(main_psnr)
        main_ssim_list.append(main_ssim)
        it_psnr_list.append(it_psnr)
        it_ssim_list.append(it_ssim)
        psnr_dict[_name], ssim_dict[_name] = psnr, ssim
        main_psnr_dict[_name], main_ssim_dict[_name] = main_psnr, main_ssim
        it_psnr_dict[_name], it_ssim_dict[_name] = it_psnr, it_ssim

        # 保存重建后的单帧图像到指定目录
        out = np.array(batch_output)
        for j in range(out.shape[0]):
            image_dir = osp.join(test_dir, _name)
            if not osp.exists(image_dir): os.makedirs(image_dir)
            save_single_image(out[j], image_dir, j, name=config_name)

    # 统计并输出平均推理时间
    if time_count == 0: time_count = 1
    logger.info('Average Run Time:\n' + dash_line + "{:.4f} s.".format(sum_time / time_count) + '\n' + dash_line)

    # 计算整个数据集的 PSNR/SSIM 平均值
    psnr_dict["psnr_mean"] = np.mean(psnr_list)
    ssim_dict["ssim_mean"] = np.mean(ssim_list)
    main_psnr_dict["main_psnr_mean"] = np.mean(main_psnr_list)
    main_ssim_dict["main_ssim_mean"] = np.mean(main_ssim_list)
    it_psnr_dict["it_psnr_mean"] = np.mean(it_psnr_list)
    it_ssim_dict["it_ssim_mean"] = np.mean(it_ssim_list)

    # 格式化并输出所有测试项的汇总结果
    psnr_str = ", ".join([key + ": " + "{:.4f}".format(psnr_dict[key]) for key in psnr_dict.keys()])
    ssim_str = ", ".join([key + ": " + "{:.4f}".format(ssim_dict[key]) for key in ssim_dict.keys()])
    main_psnr_str = ", ".join([key + ": " + "{:.4f}".format(main_psnr_dict[key]) for key in main_psnr_dict.keys()])
    main_ssim_str = ", ".join([key + ": " + "{:.4f}".format(main_ssim_dict[key]) for key in main_ssim_dict.keys()])
    it_psnr_str = ", ".join([key + ": " + "{:.4f}".format(it_psnr_dict[key]) for key in it_psnr_dict.keys()])
    it_ssim_str = ", ".join([key + ": " + "{:.4f}".format(it_ssim_dict[key]) for key in it_ssim_dict.keys()])
    logger.info("Mean PSNR: \n" + dash_line + "{}.\n".format(psnr_str) + dash_line)
    logger.info("Mean SSIM: \n" + dash_line + "{}.\n".format(ssim_str) + dash_line)
    logger.info("Main Branch PSNR: \n" + dash_line + "{}.\n".format(main_psnr_str) + dash_line)
    logger.info("Main Branch SSIM: \n" + dash_line + "{}.\n".format(main_ssim_str) + dash_line)
    logger.info("Interpolation Branch PSNR: \n" + dash_line + "{}.\n".format(it_psnr_str) + dash_line)
    logger.info("Interpolation Branch SSIM: \n" + dash_line + "{}.\n".format(it_ssim_str) + dash_line)


if __name__ == "__main__":
    main()