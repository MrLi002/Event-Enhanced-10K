
num_bins = 8
resize_h = 128
resize_w = 128
frames = 8
jump=16

# ========================
# Runtime Settings
# ========================

runner = dict(
    max_epochs=20,
    main_branch_epochs=10,
)

checkpoint_config = dict(
    interval=1,
)

log_config = dict(
    interval=50,
)

save_image_config = dict(
    interval=200,
    epoch_interval=1,
    sample_count=1,
)

resume = None
checkpoints = "checkpoints/stformer_base_mid_color.pth"

# ========================
# Optimization
# ========================

optimizer = dict(
    type='Adam',
    lr=1e-4,
)

mse_loss = dict(
    type='MSELoss',
)

edge_loss = dict(
    type='EdgeLoss',
    loss_weight=0.05,
    criterion='l1',
    reduction='mean',
)

# ========================
# Data Pipeline
# ========================

# Random rotation and flipping are enabled.
# Cropping is replaced by deterministic grid partitioning in DavisBayerData.
train_pipeline = [
    dict(
        type='RandomRotation',
        degrees=15,
        rotation_ratio=0.5,
    ),
    # dict(
    #     type='RandomCrop',
    #     crop_h=resize_h,
    #     crop_w=resize_w,
    #     random_size=False,
    # ),
    dict(
        type='Flip',
        direction='horizontal',
        flip_ratio=0.5,
    ),
    dict(
        type='Flip',
        direction='vertical',
        flip_ratio=0.5,
    ),
]

gene_meas = dict(
    type='GenerationBayerMeas',
)

# ========================
# Dataset
# ========================

mask_path = "test_datasets/mask/bsMask8.mat"

train_data = dict(
    type='DavisBayerData',
    data_root=r"D:\Users\cxc\Desktop\LJH\dataset\finally_fps24",
    # data_root=r"/root/autodl-tmp/dataset/finally_fps24",
    mask_path=mask_path,
    mask_shape=(resize_h, resize_w, frames),
    pipeline=train_pipeline,
    gene_meas=gene_meas,
    num_bins=num_bins,
    jump=jump,
)

# Replace data_root with a held-out validation split when one is available.
# val_data = dict(
#     type='DavisBayerData',
#     data_root=r"D:\Users\cxc\Desktop\LJH\dataset\bs_ergb\1_TEST",
#     mask_path=mask_path,
#     mask_shape=(resize_h, resize_w, frames),
#     pipeline=[],
#     gene_meas=gene_meas,
#     num_bins=num_bins,
# )

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,

    # 服务器
    # samples_per_gpu=4,
    # workers_per_gpu=10,
)

# ========================
# Model
# ========================

model = dict(
    type='STFormer',
    color_channels=3,
    units=4,
    dim=64,
    frames=frames,
    num_bins=num_bins,
)

# ========================
# Evaluation
# ========================

eval = dict(
    flag=False,
    interval=5,
)