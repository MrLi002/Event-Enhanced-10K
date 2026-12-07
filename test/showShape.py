import scipy.io as scio

# file_path = r'D:\postGraduate\code\project\STFormer-main\test_datasets\simulation\aerial32_cacti.mat'
# file_path = r'D:\postGraduate\code\project\STFormer-main\test_datasets\simulation\crash32_cacti.mat'
# file_path = r'D:\postGraduate\code\project\STFormer-main\test_datasets\davis\acquarium_01.mat'
# file_path = r'D:\postGraduate\code\project\STFormer-main\test_datasets\real_data\cr10\meas_waterBalloon_cr_10.mat'
file_path = '../test_datasets/mydataset/acquarium_all_cr_10.mat'
data = scio.loadmat(file_path)

# 查看字典中所有的 key（变量名）
print("变量名列表:", data.keys())

# 查看具体变量的形状和类型
if 'orig' in data:
    print(f"orig 形状: {data['orig'].shape}")
    print(f"orig 数据类型: {data['orig'].dtype}")

print("--- .mat 文件键值对详情 ---")

# 3. 遍历并打印所有的变量信息
for key, value in data.items():
    # 忽略 MATLAB 自动生成的内置元数据（以 __ 开头的键）
    if not key.startswith('__'):
        # 打印变量名、数据类型以及矩阵的形状（Shape）
        try:
            print(f"变量名: {key:10} | 形状: {str(value.shape):15} | 数据类型: {value.dtype}")
        except AttributeError:
            # 如果变量不是数组（如字符串或标量），直接打印值
            print(f"变量名: {key:10} | 值: {value}")

print("--------------------------")

'''
crash32_cacti.mat:
变量名列表: dict_keys(['__header__', '__version__', '__globals__', 'mask', 'meas', 'orig'])
orig 形状: (256, 256, 32)
orig 数据类型: float64
--- .mat 文件键值对详情 ---
变量名: mask       | 形状: (256, 256, 8)   | 数据类型: uint8
变量名: meas       | 形状: (256, 256, 4)   | 数据类型: float64
变量名: orig       | 形状: (256, 256, 32)  | 数据类型: float64

acquarium_01.mat
变量名列表: dict_keys(['__header__', '__version__', '__globals__', 'meas', 'mask', 'orig'])
orig 形状: (256, 256, 16)
orig 数据类型: float32
--- .mat 文件键值对详情 ---
变量名: mask       | 形状: (8, 256, 256)   | 数据类型: float32
变量名: meas       | 形状: (256, 256)      | 数据类型: float32
变量名: orig       | 形状: (256, 256, 16)  | 数据类型: float32

meas_hand_cr_10.mat：
变量名列表: dict_keys(['__header__', '__version__', '__globals__', 'meas'])
--- .mat 文件键值对详情 ---
变量名: meas       | 形状: (512, 512, 4)   | 数据类型: uint8

meas_duomino_cr_10.mat:
变量名列表: dict_keys(['__header__', '__version__', '__globals__', 'meas'])
--- .mat 文件键值对详情 ---
变量名: meas       | 形状: (512, 512, 6)   | 数据类型: uint8

'''