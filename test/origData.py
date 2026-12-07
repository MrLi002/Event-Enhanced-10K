import numpy as np

path = r"H:\LJH\bs_ergb\1_TEST\basket_09\events\000034.npz"
data = np.load(path)

# 先看里面有哪些键（最重要）
print("文件内包含的键：", list(data.keys()))

# 取出事件数据
x = data['x']
y = data['y']
timestamp = data['timestamp']
polarity = data['polarity']

print(max(x))
print(max(y))

print("x shape:", x.shape)
print("y shape:", y.shape)
print("t shape:", timestamp.shape)
print("p shape:", polarity.shape)
