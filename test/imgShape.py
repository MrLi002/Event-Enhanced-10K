import cv2
import numpy as np

# 你的图片路径
path = r"D:\杂\Event-init2\dataset\3_TRAINING\acquarium_01\images\000006.png"

# 使用 numpy 读取二进制流，再用 opencv 解码，完美解决中文路径问题
img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

if img is not None:
    print("图片读取成功！Shape 为:", img.shape)
else:
    print("依然无法读取，请检查下方的方法二（确认路径是否存在）")