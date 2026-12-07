import os
import os.path as osp
import scipy.io as scio

import cv2

def trainData(data_root="D:/postGraduate/code/project/rpg_timelens/dataset/bs_ergb/3_TRAINING"):
    ratio = 8
    img_files = []
    event_files = []
    data_files = []

    for sequence_name in os.listdir(data_root):
        # 拼接出 images 和 events 的完整路径
        sequence_path = osp.join(data_root, sequence_name)
        print("sequence_path:", sequence_path)
        image_dir_path = osp.join(sequence_path, "images")
        event_dir_path = osp.join(sequence_path, "events")
        print("image_dir_path:", image_dir_path)
        print("event_dir_path:", event_dir_path)

        # 检查路径是否存在，跳过非目录文件（如 timestamps.txt）
        if not osp.isdir(image_dir_path) or not osp.isdir(event_dir_path):
            continue

        # 获取图像和事件文件名
        image_filenames = [f for f in os.listdir(image_dir_path) if f.endswith('.png')]
        event_filenames = [f for f in os.listdir(event_dir_path) if f.endswith('.npz')]

        # 对文件名排序，确保帧顺序和事件顺序严格一致
        image_filenames.sort()
        event_filenames.sort()

        for sub_index in range(min(len(image_filenames), len(event_filenames)) - ratio):
            # 从当前索引开始截取后续的图片列表
            sub_image_path = image_filenames[sub_index:]
            sub_event_path = event_filenames[sub_index:]
            image_name_list = []
            event_name_list = []
            count = 0
            # 遍历截取后的图片名，按压缩率分组
            for image_name, event_name in zip(sub_image_path, sub_event_path):
                # 将图片的完整绝对路径添加到临时列表
                image_name_list.append(osp.join(image_dir_path, image_name))
                event_name_list.append(osp.join(event_dir_path, event_name))
                # 当凑齐了足够压缩成一帧快照的图片数量（即等于 ratio）时
                if (count + 1) % ratio == 0:
                    # 将这一组图片路径作为一个样本添加到总文件列表中
                    img_files.append(image_name_list)
                    event_name_list.pop()
                    event_files.append(event_name_list)
                    data_files.append((image_name_list, event_name_list))
                    # 清空临时列表，准备记录下一组（如果逻辑允许）
                    image_name_list = []
                    event_name_list = []
                count += 1

    print(data_files[0][1])  # 第一个数字代表第几组，第二个数字代表图片还是事件，0为图片，1为事件




# 初始化存储列表
def Data(data_root=r"D:\postGraduate\code\project\STFormer-init\test_datasets\mydataset"):
    data_files = []  # 最终存放所有样本字典的列表
    all_events=[]
    cr = 8

    # 1. 遍历父目录下的每一个序列（子目录）
    for sequence_name in os.listdir(data_root):
        sequence_path = osp.join(data_root, sequence_name)

        if not osp.isdir(sequence_path):
            continue

        sci_dir = osp.join(sequence_path, "sci")
        events_dir = osp.join(sequence_path, "events")

        if not (osp.isdir(sci_dir) and osp.isdir(events_dir)):
            print(f"跳过序列 {sequence_name}：缺少 sci 或 events 目录")
            continue

        # 2. 获取并排序文件
        sci_filenames = sorted([f for f in os.listdir(sci_dir) if f.endswith('.mat')])
        event_filenames = sorted([f for f in os.listdir(events_dir) if f.endswith('.npz')])

        # 3. 核心逻辑：遍历事件分组
        # 假设每个 .mat 文件里打包了多个测量值，每个测量值对应一组事件
        for i in range(len(event_filenames) // 8+1):
            start_evt_idx = i * cr
            end_evt_idx = start_evt_idx + cr - 1  # 取 7 个事件 (0-6, 8-14...)

            # 提取 7 个事件的完整路径列表
            current_events = [osp.join(events_dir, event_filenames[j])
                              for j in range(start_evt_idx, end_evt_idx)]

            all_events.append(current_events)

        # --- 关键修改：每一组建立一个字典 ---
        sample = {
            "img": osp.join(sci_dir, sci_filenames[0]), # 当前序列对应的 .mat 路径
            "events": all_events                    # 对应的 7 个事件路径
        }

        # 遍历一次（产生一个样本），就放入总列表一次
        data_files.append(sample)

    '''
    data_files有三个维度，第一个代表第几组数据，第二个代表数据类型为img还是events，第三个代表第几组events
    '''
    print(data_files)
    print(data_files[0])
    print(data_files[0]["img"])
    print(data_files[0]["events"])
    mat_data = scio.loadmat(data_files[0]["img"])

    # 3. 从字典中提取图像数据
    # 根据你之前的描述，变量名是 'meas_bayer'，形状 (624, 970, 10)
    # 我们取第 0 张图进行展示
    # pic = mat_data['meas_bayer'][:, :, 0]
    # cv2.imshow('STFormer_Init_Image_Show', pic)
    '''
    [{'img': 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\sci\\images.mat', 'events': [['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000000.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000001.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000002.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000003.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000004.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000005.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000006.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000008.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000009.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000010.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000011.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000012.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000013.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000014.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000016.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000017.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000018.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000019.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000020.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000021.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000022.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000024.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000025.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000026.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000027.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000028.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000029.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000030.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000032.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000033.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000034.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000035.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000036.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000037.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000038.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000040.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000041.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000042.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000043.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000044.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000045.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000046.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000048.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000049.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000050.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000051.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000052.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000053.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000054.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000056.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000057.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000058.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000059.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000060.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000061.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000062.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000064.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000065.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000066.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000067.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000068.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000069.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000070.npz']]}]
    {'img': 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\sci\\images.mat', 'events': [['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000000.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000001.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000002.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000003.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000004.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000005.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000006.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000008.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000009.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000010.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000011.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000012.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000013.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000014.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000016.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000017.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000018.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000019.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000020.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000021.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000022.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000024.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000025.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000026.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000027.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000028.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000029.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000030.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000032.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000033.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000034.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000035.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000036.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000037.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000038.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000040.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000041.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000042.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000043.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000044.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000045.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000046.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000048.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000049.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000050.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000051.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000052.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000053.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000054.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000056.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000057.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000058.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000059.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000060.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000061.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000062.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000064.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000065.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000066.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000067.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000068.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000069.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000070.npz']]}
    D:\postGraduate\code\project\STFormer-init\test_datasets\mydataset\acquarium_01\sci\images.mat
    [['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000000.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000001.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000002.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000003.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000004.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000005.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000006.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000008.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000009.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000010.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000011.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000012.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000013.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000014.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000016.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000017.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000018.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000019.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000020.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000021.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000022.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000024.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000025.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000026.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000027.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000028.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000029.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000030.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000032.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000033.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000034.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000035.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000036.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000037.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000038.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000040.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000041.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000042.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000043.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000044.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000045.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000046.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000048.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000049.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000050.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000051.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000052.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000053.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000054.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000056.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000057.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000058.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000059.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000060.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000061.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000062.npz'], ['D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000064.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000065.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000066.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000067.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000068.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000069.npz', 'D:\\postGraduate\\code\\project\\STFormer-init\\test_datasets\\mydataset\\acquarium_01\\events\\000070.npz']]
    '''





if __name__ == '__main__':
    # trainData()
    Data()