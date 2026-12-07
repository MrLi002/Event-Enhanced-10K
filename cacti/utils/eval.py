import os
import os.path as osp

from scipy.cluster.hierarchy import single
from torch.utils.data.dataloader import DataLoader
import torch
from cacti.utils.utils import save_image
from cacti.utils.metrics import compare_psnr, compare_ssim
import numpy as np
import einops


# 定义评估 PSNR 和 SSIM 的函数
def eval_psnr_ssim(model, test_data, mask, mask_s, args):
    # 初始化用于存储每个场景指标的字典和全局指标的列表
    psnr_dict, ssim_dict = {}, {}
    psnr_list, ssim_list = [], []
    # 初始化用于存储重建输出和真实值（GT）的列表
    out_list, gt_list = [], []
    # 创建测试集的数据加载器，batch_size 固定为 1，不打乱顺序，开启 4 个子进程读取数据
    data_loader = DataLoader(test_data, 1, shuffle=False, num_workers=4)
    # 获取掩膜的压缩率（即一个测量值包含多少帧）
    cr = mask.shape[0]

    # 遍历数据加载器进行推理测试
    for iter, data in enumerate(data_loader):
        # 打印当前测试进度
        print(f"正在测试第 {iter} 个样本...")
        # 初始化当前样本的累加 PSNR 和 SSIM
        psnr, ssim = 0, 0
        # 初始化当前批次（单张 .mat 内可能含多个测量值）的重建结果存储
        batch_output = []

        # 解包数据：测量值、真值、事件数据
        meas, gt, events = data

        print("events.shape1:",events.shape)
        print("gt.shape1:",gt.shape)
        print("meas.shape1:",meas.shape)

        '''
        events.shape1: torch.Size([1, 10, 8, 624, 970])
        gt.shape1: torch.Size([1, 10, 8, 624, 970])
        meas.shape1: torch.Size([1, 10, 624, 970])
        
        源代码为：
        gt.shape1: torch.Size([1, 4, 8, 512, 512])
        meas.shape1: torch.Size([1, 8, 512, 512])
        '''

        # 取出第一维（DataLoader 增加的 batch 维），转为 numpy 数组
        gt = gt[0].numpy()

        # 将测量值转为 float32 类型并移动到指定的计算设备（GPU/CPU）
        meas = meas[0].float().to(args.device)
        events = events[0].float().to(args.device)

        print("events.shape2:", events.shape)       # events.shape2: torch.Size([10, 8, 624, 970])
        # 获取当前样本中包含的测量值数量（batch_size）
        batch_size = meas.shape[0]

        # 将原始 mask 重复并扩展维度，以匹配模型输入的形状 (b, cr, h, w)
        Phi = einops.repeat(mask, 'cr h w -> b cr h w', b=1)
        # 将空间维度的掩膜（可能用于归一化或特定逻辑）扩展维度
        Phi_s = einops.repeat(mask_s, 'h w -> b 1 h w', b=1)

        # 将掩膜转换为张量并移动到计算设备
        Phi = torch.from_numpy(Phi).to(args.device)
        Phi_s = torch.from_numpy(Phi_s).to(args.device)

        # 遍历当前样本中的每一个测量值（例如 32 帧合成的 4 个测量值）
        for ii in range(batch_size):
            # 提取单个测量值，并增加 batch 和 channel 维度 (1, 1, h, w)
            single_meas = meas[ii].unsqueeze(0).unsqueeze(0)
            # FIXME 需要对事件体素网格增加维度，不知道哪一个
            single_event = events[ii].unsqueeze(0).unsqueeze(0)

            print("single_event:", single_event.shape)      # single_event: torch.Size([8, 624, 970])
            # 开启无梯度模式以节省显存和计算资源
            with torch.no_grad():
                # 将测量值、对应的事件数据以及掩膜输入模型进行重建
                outputs = model(single_meas, single_event, Phi, Phi_s,False)

            # 如果模型返回的不是列表（可能是多个阶段的输出），则封装为列表
            if not isinstance(outputs, list):
                outputs = [outputs]

            # 获取模型最后一层/阶段的输出，并转为 numpy 格式
            output = outputs[-1][0].cpu().numpy()
            # 将重建的 8 帧（或 cr 帧）存入批次输出列表
            batch_output.append(output)

            # 遍历重建出的每一帧图像计算指标
            for jj in range(cr):
                # 如果输出是 3 通道的彩色 Bayer 重建
                if output.shape[0] == 3:
                    per_frame_out = output[:, jj]
                    # 使用投影矩阵将彩色转换回单通道 Bayer Raw 进行指标计算
                    per_frame_out = np.sum(per_frame_out * test_data.rgb2raw, axis=0)
                else:
                    # 否则直接取单通道图像
                    per_frame_out = output[jj]

                # 获取对应的真值帧
                per_frame_gt = gt[ii, jj, :, :]
                # 计算 PSNR，注意将 [0,1] 的值还原到 [0,255] 进行评估
                psnr += compare_psnr(per_frame_gt * 255, per_frame_out * 255)
                # 计算 SSIM
                ssim += compare_ssim(per_frame_gt * 255, per_frame_out * 255)

        # 计算该样本所有帧的平均 PSNR 和 SSIM
        psnr = psnr / (batch_size * cr)
        ssim = ssim / (batch_size * cr)
        # 将当前样本的平均得分加入总列表
        psnr_list.append(psnr)
        ssim_list.append(ssim)
        # 存储重建数据和真值数据以便后续保存
        out_list.append(np.array(batch_output))
        gt_list.append(gt)

    # 创建用于保存结果图片的文件夹
    test_dir = osp.join(args.work_dir, "test_images")
    if not osp.exists(test_dir):
        os.makedirs(test_dir)

    # 遍历数据集的元数据，将结果与场景名称对应并保存
    for i, name in enumerate(test_data.data_files):
        # 从路径字典中获取图片完整路径
        full_path = name['img']
        # 使用系统分隔符分割路径，提取场景所在的文件夹名（倒数第三级）
        path_parts = full_path.split(osp.sep)
        _name = path_parts[-3]

        # 在字典中记录该场景对应的 PSNR 和 SSIM 分数
        psnr_dict[_name] = psnr_list[i]
        ssim_dict[_name] = ssim_list[i]

        # 获取对应的重建结果和真值
        out = out_list[i]
        gt = gt_list[i]
        # 遍历样本中所有的 SCI 重建块并保存图片
        for j in range(out.shape[0]):
            # 构建图片文件名：场景名_索引.png
            image_name = osp.join(test_dir, _name + "_" + str(j) + ".png")
            # 调用工具函数将重建图和真值对比保存到硬盘
            save_image(out[j], gt[j], image_name)

    # 计算所有测试样本的全局平均 PSNR
    psnr_dict["psnr_mean"] = np.mean(psnr_list)
    # 计算所有测试样本的全局平均 SSIM
    ssim_dict["ssim_mean"] = np.mean(ssim_list)

    # 返回包含各场景分数及均值的字典
    return psnr_dict, ssim_dict