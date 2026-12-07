
resume=None
num_bins = 8
test_data = dict(
    type = "MatlabBayerData",
    data_root=r"D:\Users\cxc\Desktop\LJH\dataset\bs_ergb\1_TEST",
    mask_path="test_datasets/mask/bsMask8.mat",
    # rot_flip_flag=True,
    rot_flip_flag=False,
    mask_shape = None,
    num_bins=num_bins,
)
gene_meas = dict(type='GenerationBayerMeas')
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=10,
)
model = dict(
    type='STFormer',
    color_channels=3,
    units=4,
    dim=64,
    frames=8,
    num_bins=num_bins,
)
checkpoints="work_dirs/bs_ergb_config/checkpoints/epoch_9.pth"



