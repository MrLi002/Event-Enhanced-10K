from cacti.utils.event.event import EventSequence as e
import matplotlib.pyplot as plt
import random

plt.switch_backend('TkAgg')


# 原始事件太糊了
# event_path = r'H:\LJH\ball_06\event_sim\000037.npz'
# event_path = r'H:\LJH\bs_ergb\1_TEST\pen_03\events\000037.npz'

# event_path = r'H:\LJH\bs_ergb\1_TEST\pen_03\events\000030.npz'
# event_path = r'H:\LJH\ball_06\event_sim\000030.npz'

# 图片纯蓝色
# event_path = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000033.npz']
event_path = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000034.npz']
# event_path = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000035.npz']


# event_path=r"D:\postGraduate\code\project\STFormer-init\dataset\1026_1449679225875.npz"
# 不行的事件
# event_path=[r"H:\LJH\bs_ergb\1_TEST\candies_03\events\000037.npz"]
# event_path=[r"H:\LJH\bs_ergb\1_TEST\juggling_06\events\000032.npz"]
# event_path=[r"H:\LJH\bs_ergb\1_TEST\may29_water_tank_pouring_02\events\000032.npz"]
# event_path=[r"H:\LJH\bs_ergb\1_TEST\pen_03\events\000036.npz"]
# event_path=[r"H:\LJH\bs_ergb\1_TEST\street_crossing_08\events\000032.npz"]
# event_path = [r'H:\LJH\bs_ergb\3_TRAINING\acquarium_01\events\000010.npz']



# event_path=[r"D:\杂\Event-init2\dataset\3_TRAINING\pen_03\events\0000000036.npz"]
# event_path=[r"H:\LJH\bs_ergb\1_TEST\pen_03\events\000035.npz"]
# event_path=[r"D:\杂\Event-init2\dataset\3_TRAINING\acquarium_01\events\000012.npz"]

# event_path=[r"H:\LJH\bs_ergb\1_TEST\ball_06\events\000032.npz"]
# event_path=[r"H:\LJH\bs_ergb\1_TEST\ball_06\events\000032.npz"]
# event_path=[r"H:\LJH\hsergb\far\test\bridge_lake_01\events_aligned\000032.npz"]

# ===================== 1. 原始图像 =====================
event_seq = e.from_npz_files(event_path,625,970)
plt.figure(figsize=(8, 6))
plt.imshow(event_seq.single_event_to_rgb_img(), cmap='gray', vmin=0, vmax=255)
plt.title('Original Event Image', fontsize=12)
plt.axis('off')
plt.show()

# # ===================== 2. 垂直翻转 =====================
# event_seq_vflip = e.from_npz_files([event_path],625,970).flip_vertically()
# plt.figure(figsize=(8, 6))
# plt.imshow(event_seq_vflip.single_event_to_img(), cmap='gray', vmin=0, vmax=255)
# plt.title('Vertically Flipped', fontsize=12)
# plt.axis('off')
# plt.show()
#
# # ===================== 3. 水平翻转 =====================
# event_seq_hflip = e.from_npz_files([event_path],625,970).flip_horizontally()
# plt.figure(figsize=(8, 6))
# plt.imshow(event_seq_hflip.single_event_to_img(), cmap='gray', vmin=0, vmax=255)
# plt.title('Horizontally Flipped', fontsize=12)
# plt.axis('off')
# plt.show()
#
# # ===================== 4. 固定角度旋转（示例：30度） =====================
# # 计算旋转中心（图像中心）
# height, width = 625, 970
# center = ((width - 1) * 0.5, (height - 1) * 0.5)
# # 旋转30度
# event_seq_rot30 = e.from_npz_files([event_path],625,970).rotate(angle=30, center=center)
# plt.figure(figsize=(8, 6))
# plt.imshow(event_seq_rot30.single_event_to_img(), cmap='gray', vmin=0, vmax=255)
# plt.title('Rotated 30 Degrees', fontsize=12)
# plt.axis('off')
# plt.show()
#
# # ===================== 5. 随机角度旋转（模拟训练中的RandomRotation） =====================
# # 随机生成±15度内的角度
# random_angle = random.uniform(-15, 15)
# event_seq_rot_rand = e.from_npz_files([event_path],625,970).rotate(angle=random_angle, center=center)
# plt.figure(figsize=(8, 6))
# plt.imshow(event_seq_rot_rand.single_event_to_img(), cmap='gray', vmin=0, vmax=255)
# plt.title(f'Random Rotation ({random_angle:.1f} Degrees)', fontsize=12)
# plt.axis('off')
# plt.show()

