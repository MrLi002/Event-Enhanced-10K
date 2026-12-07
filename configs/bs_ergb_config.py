"""
========================================
Event-Enhanced STFormer Config
========================================
"""

# ========================
# Global Settings
# ========================

num_bins = 8
resize_h = 256
resize_w = 256
frames = 8
jump=16

# ========================
# Runtime Settings
# ========================

runner = dict(
    max_epochs=35,
    main_branch_epochs=10,
)

checkpoint_config = dict(
    interval=1
)

log_config = dict(
    interval=50
)

save_image_config = dict(
    interval=200
)

resume = None

# checkpoints = r"work_dirs/davis_config/checkpoints/epoch_19.pth"
checkpoints = "checkpoints/stformer_base_mid_color.pth"

# ========================
# Optimization
# ========================

optimizer = dict(
    type='Adam',
    lr=1e-4,
)

mse_loss = dict(
    type='MSELoss'
)

edge_loss = dict(
    type='EdgeLoss',
    loss_weight=0.05,
    criterion='l1',
    reduction='mean'
)


warmup_epochs = 2
min_lr = 1e-6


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
    type='GenerationBayerMeas'
)

# ========================
# Dataset
# ========================

mask_path = "test_datasets/mask/bsMask8.mat"

raw_data_root = r"/home/yuaobo/桌面/ljh/dataset/3_TRAINING"
cache_root = r"/home/yuaobo/桌面/ljh/dataset/3_TRAINING_cache_256_b8"

# Used only by tools/preprocess_davis.py. Random augmentation is disabled by
# the preprocessing script so that the cache remains deterministic.
preprocess_data = dict(
    type='DavisBayerData',
    data_root=raw_data_root,
    mask_path=mask_path,
    mask_shape=(resize_h, resize_w, frames),
    pipeline=train_pipeline,
    gene_meas=gene_meas,
    num_bins=num_bins,
    jump=jump,
)

# Used by tools/train.py after the offline cache has been generated.
train_data = dict(
    type='CachedDavisBayerData',
    cache_root=cache_root,
    mask_path=mask_path,
    mask_shape=(resize_h, resize_w, frames),
    pipeline=train_pipeline,
    num_bins=num_bins,
)

# Replace data_root with a held-out validation split when one is available.
# val_data = dict(
#     type='DavisBayerData',
#     data_root=r"D:\Users\cxc\Desktop\LJH\dataset\bs_ergb\1_TEST",
#     mask_path=mask_path,
#     mask_shape=(resize_h, resize_w, frames),
#     pipeline=train_pipeline,
#     gene_meas=gene_meas,
#     num_bins=num_bins,
# )

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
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
    interval=3
)

