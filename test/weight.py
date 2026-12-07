import torch

# ==============================
# 模型路径
# ==============================
timelens_path = r"E:\results\2\attention_epoch_027.pth"
stformer_path = r"../work_dirs/bs_ergb_config/checkpoints/epoch_5.pth"

save_path = r"../work_dirs/bs_ergb_config/checkpoints/epoch_5_fusion_init.pth"

# ==============================
# 加载两个模型
# ==============================
timelens_ckpt = torch.load(timelens_path, map_location="cpu")
stformer_ckpt = torch.load(stformer_path, map_location="cpu")

timelens_state = timelens_ckpt["model_state_dict"]
stformer_state = stformer_ckpt["model_state_dict"]

copy_num = 0
shape_error = 0
missing = 0

print("=" * 80)
print("开始复制 Fusion Network 权重")
print("=" * 80)

for tl_name, tl_param in timelens_state.items():

    # 只复制 fusion network
    if not tl_name.startswith("network.fusion_network"):
        continue

    # 参数名映射
    st_name = tl_name.replace(
        "network.fusion_network",
        "pixel_fusion"
    )

    if st_name not in stformer_state:
        print(f"[未找到] {st_name}")
        missing += 1
        continue

    if stformer_state[st_name].shape != tl_param.shape:
        print(f"[Shape不一致]")
        print(f"  {st_name}")
        print(f"  STFormer : {tuple(stformer_state[st_name].shape)}")
        print(f"  TimeLens : {tuple(tl_param.shape)}")
        shape_error += 1
        continue

    # 复制权重
    stformer_state[st_name].copy_(tl_param)

    print(f"[√] {tl_name}")
    print(f"    -> {st_name}")

    copy_num += 1

print("=" * 80)
print(f"成功复制 : {copy_num}")
print(f"Shape错误: {shape_error}")
print(f"未找到参数: {missing}")
print("=" * 80)

# 保存
stformer_ckpt["model_state_dict"] = stformer_state

torch.save(stformer_ckpt, save_path)

print(f"\n新的模型已保存到：\n{save_path}")