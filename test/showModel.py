# 查看stformer原模型参数
# import torch
#
# ckpt_path = "../checkpoints/stformer_base_mid_color.pth"
# # 加载模型
# checkpoint = torch.load(ckpt_path, map_location="cpu")
#
# # 判断是否为checkpoint格式
# if "state_dict" in checkpoint:
#     state_dict = checkpoint["state_dict"]
# elif "model" in checkpoint:
#     state_dict = checkpoint["model"]
# else:
#     state_dict = checkpoint
#
# print(f"参数层数量：{len(state_dict)}\n")
#
# for i, (name, param) in enumerate(state_dict.items(), 1):
#     print(f"{i:3d}. {name:60s} {tuple(param.shape)}")








# 查看timelens模型参数
import torch

ckpt_path = r"E:\results\2\attention_epoch_027.pth"

checkpoint = torch.load(ckpt_path, map_location="cpu")

print(type(checkpoint))
if isinstance(checkpoint, dict):
    print(checkpoint.keys())

state_dict = checkpoint["model_state_dict"]

print(f"stage: {checkpoint['stage']}")
print(f"epoch: {checkpoint['epoch']}")
print(f"参数层数量：{len(state_dict)}\n")

for i, (name, param) in enumerate(state_dict.items(), 1):
    if isinstance(param, torch.Tensor):
        print(f"{i:3d}. {name:60s} {tuple(param.shape)}")
    else:
        print(f"{i:3d}. {name:60s} 非Tensor类型: {type(param)}")





# 查看stformer模型参数
import torch

ckpt_path = r"../work_dirs/bs_ergb_config/checkpoints/epoch_5.pth"

checkpoint = torch.load(ckpt_path, map_location="cpu")

print(type(checkpoint))
if isinstance(checkpoint, dict):
    print(checkpoint.keys())

state_dict = checkpoint["model_state_dict"]

print(f"epoch: {checkpoint['epoch']}")
print(f"参数层数量：{len(state_dict)}\n")

for i, (name, param) in enumerate(state_dict.items(), 1):
    if isinstance(param, torch.Tensor):
        print(f"{i:3d}. {name:60s} {tuple(param.shape)}")
    else:
        print(f"{i:3d}. {name:60s} 非Tensor类型: {type(param)}")