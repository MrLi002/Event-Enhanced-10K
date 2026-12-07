import os
import cv2
import numpy as np
import re
import sys

# 确保脚本能找到 cacti 模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cacti.utils.metrics import compare_psnr, compare_ssim


def natural_sort_key(s):
    """自然排序，确保 0.png, 1.png, 10.png 顺序正确"""
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]


def main():
    # 路径配置
    gt_parent = '../dataset/480p'
    out_parent = '../work_dirs/stformer_base_mid_color/test_images'

    if not os.path.exists(gt_parent) or not os.path.exists(out_parent):
        print("错误：请检查路径是否存在。")
        return

    # 以 480p 目录下的子文件夹（场景）为基准
    scenes = sorted([d for d in os.listdir(gt_parent) if os.path.isdir(os.path.join(gt_parent, d))])

    overall_psnr = []
    overall_ssim = []

    print(f"{'Scene Name':<20} | {'Frames':<8} | {'Avg PSNR':<10} | {'Avg SSIM':<10}")
    print("-" * 65)

    for scene in scenes:
        gt_scene_dir = os.path.join(gt_parent, scene)
        out_scene_dir = os.path.join(out_parent, scene)

        # 只处理在测试输出目录中存在的场景
        if not os.path.exists(out_scene_dir):
            continue

        # 获取图片列表并进行自然排序
        gt_imgs = sorted([f for f in os.listdir(gt_scene_dir) if f.endswith(('.png', '.jpg'))], key=natural_sort_key)
        out_imgs = sorted([f for f in os.listdir(out_scene_dir) if f.endswith(('.png', '.jpg'))], key=natural_sort_key)

        # 匹配数量（通常以重建出的图片数量为准）
        num_compare = len(out_imgs)
        if num_compare == 0:
            continue

        scene_psnr = []
        scene_ssim = []

        for i in range(num_compare):
            # 读取真值和结果
            img_gt = cv2.imread(os.path.join(gt_scene_dir, gt_imgs[i]))
            img_out = cv2.imread(os.path.join(out_scene_dir, out_imgs[i]))

            if img_gt is None or img_out is None:
                continue

            # 鲁棒性检查：如果尺寸不一致则强制调整（适配之前可能出现的缩放错误）
            if img_gt.shape != img_out.shape:
                img_gt = cv2.resize(img_gt, (img_out.shape[1], img_out.shape[0]))

            # 计算指标（函数期望输入为 0-255 的数据）
            p = compare_psnr(img_gt, img_out)
            s = compare_ssim(img_gt, img_out)

            scene_psnr.append(p)
            scene_ssim.append(s)

        if scene_psnr:
            m_psnr = np.mean(scene_psnr)
            m_ssim = np.mean(scene_ssim)
            overall_psnr.append(m_psnr)
            overall_ssim.append(m_ssim)
            print(f"{scene:<20} | {num_compare:<8} | {m_psnr:<10.4f} | {m_ssim:<10.4f}")

    if overall_psnr:
        print("-" * 65)
        print(f"{'Total Average':<20} | {'-':<8} | {np.mean(overall_psnr):<10.4f} | {np.mean(overall_ssim):<10.4f}")
    else:
        print("未发现匹配的重建场景数据。")


if __name__ == "__main__":
    main()