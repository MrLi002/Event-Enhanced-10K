#!/bin/bash


# ===============================
# 创建环境
# ===============================

conda create -n stformer_6000 python=3.10 -y

source activate stformer_6000


# AutoDL网络加速
source /etc/network_turbo


# ===============================
# PyTorch CUDA 12.8
# ===============================

pip install torch torchvision torchaudio \
--index-url https://download.pytorch.org/whl/cu128



# ===============================
# 基础依赖
# ===============================

pip install numpy>=1.24.0 \
opencv-python>=4.8.0 \
scikit-learn>=1.3.0 \
scikit-image>=0.21.0 \
matplotlib \
colour-demosaicing \
h5py \
addict \
timm \
tensorboard \
moviepy \
einops \
-i https://pypi.tuna.tsinghua.edu.cn/simple



# ===============================
# mmcv相关
# ===============================

pip install -U openmim

mim install mmcv



# ===============================
# 验证
# ===============================

python - <<EOF

import torch

print("==============================")
print("PyTorch:",torch.__version__)
print("CUDA:",torch.version.cuda)
print("GPU:",torch.cuda.get_device_name())
print("CUDA available:",torch.cuda.is_available())
print("==============================")

EOF