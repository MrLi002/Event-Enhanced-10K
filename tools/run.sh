#!/bin/bash

echo "=============================="
echo "1. 训练 DAVIS 模型"
echo "=============================="

python tools/train.py configs/davis_config.py

echo "=============================="
echo "2. 训练 BS_ERGB 模型"
echo "=============================="

python tools/train.py configs/bs_ergb_config.py

echo "=============================="
echo "3. 测试模型"
echo "=============================="

python tools/test.py \
configs/test_config.py \
--weights=work_dirs/bs_ergb_config/checkpoints/epoch_9.pth

echo "=============================="
echo "全部完成"
echo "=============================="