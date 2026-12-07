import random
import cv2
import numpy as np

from .builder import PIPELINES

cv2_interp_codes = {
    'nearest': cv2.INTER_NEAREST,
    'bilinear': cv2.INTER_LINEAR,
    'bicubic': cv2.INTER_CUBIC
}


@PIPELINES.register_module
class RandomRotation:
    def __init__(self, degrees, rotation_ratio=0.5):
        if degrees < 0:
            degrees = -degrees
        self.degrees = (-degrees, degrees)
        self.rotation_ratio = rotation_ratio

    def __call__(self, data_dict):
        imgs = data_dict['imgs']
        ev_all = data_dict['ev_all']
        ev_v1 = data_dict['ev_v1']
        ev_v2 = data_dict['ev_v2']
        assert isinstance(imgs, list), "imgs must be list"

        rotation = np.random.random() < self.rotation_ratio
        if not rotation:
            return data_dict

        # 生成旋转角度和中心
        angle = np.random.uniform(self.degrees[0], self.degrees[1])
        h, w = imgs[0].shape[:2]
        center = ((w - 1) * 0.5, (h - 1) * 0.5)
        matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)

        # 旋转图像
        img_list = []
        for img in imgs:
            rotated_img = cv2.warpAffine(
                img,
                matrix,
                (w, h),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )
            img_list.append(rotated_img)

        # 旋转事件序列（调用EventSequence的rotate方法）
        ev_all_rotated = [e.rotate(angle, center) for e in ev_all]
        ev_v1_rotated = [e.rotate(angle, center) for e in ev_v1]
        ev_v2_rotated = [e.rotate(angle, center) for e in ev_v2]

        data_dict['ev_all'] = ev_all_rotated
        data_dict['ev_v1'] = ev_v1_rotated
        data_dict['ev_v2'] = ev_v2_rotated
        data_dict['imgs'] = img_list

        return data_dict


@PIPELINES.register_module
class Flip:
    def __init__(self, direction='horizontal', flip_ratio=0.5):
        _directions = ['horizontal', 'vertical', 'diagonal']
        assert direction in _directions, "flip direction not define!"
        self.flip_ratio = flip_ratio
        self.direction = direction

    def __call__(self, data_dict):
        imgs = data_dict['imgs']
        ev_all = data_dict['ev_all']  # 现在是列表
        ev_v1 = data_dict['ev_v1']  # 现在是列表
        ev_v2 = data_dict['ev_v2']  # 现在是列表
        assert isinstance(imgs, list), "imgs must be list"

        flip = np.random.random() < self.flip_ratio
        if not flip:
            return data_dict

        img_list = []
        # 根据翻转方向，对列表中的每个事件序列进行翻转
        if self.direction == 'horizontal':
            flag = 1
            ev_all = [e.flip_horizontally() for e in ev_all]
            ev_v1 = [e.flip_horizontally() for e in ev_v1]
            ev_v2 = [e.flip_horizontally() for e in ev_v2]
        elif self.direction == 'vertical':
            flag = 0
            ev_all = [e.flip_vertically() for e in ev_all]
            ev_v1 = [e.flip_vertically() for e in ev_v1]
            ev_v2 = [e.flip_vertically() for e in ev_v2]
        else:
            # diagonal 翻转 (水平+垂直)
            flag = -1
            ev_all = [e.flip_horizontally().flip_vertically() for e in ev_all]
            ev_v1 = [e.flip_horizontally().flip_vertically() for e in ev_v1]
            ev_v2 = [e.flip_horizontally().flip_vertically() for e in ev_v2]

        for img in imgs:
            flip_img = cv2.flip(img, flag)
            img_list.append(flip_img)

        data_dict['imgs'] = img_list
        data_dict['ev_all'] = ev_all
        data_dict['ev_v1'] = ev_v1
        data_dict['ev_v2'] = ev_v2
        return data_dict


@PIPELINES.register_module
class RandomCrop:
    def __init__(self, crop_h, crop_w, random_size=False, crop_ratio=0.5):
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.random_size = random_size
        self.crop_ratio = crop_ratio

    def __call__(self, data_dict):
        imgs = data_dict['imgs']
        ev_all = data_dict['ev_all']  # 列表
        ev_v1 = data_dict['ev_v1']  # 列表
        ev_v2 = data_dict['ev_v2']  # 列表

        # crop = np.random.random() < self.crop_ratio
        crop = True
        if not crop:
            return data_dict

        img_h, img_w = imgs[0].shape[:2]
        # print("img_h,img_w:",img_h,img_w)
        # print("crop_h,crop_w:",self.crop_h,self.crop_w)
        '''
        '''

        assert self.crop_h <= img_h and self.crop_w <= img_w, "目标尺寸大于原图！"

        crop_h, crop_w = self.crop_h, self.crop_w
        if self.random_size:
            crop_h = np.random.randint(self.crop_h // 2, img_h + 1)
            crop_w = np.random.randint(self.crop_w // 2, img_w + 1)

        h_b = np.random.randint(0, img_h - crop_h + 1)
        w_b = np.random.randint(0, img_w - crop_w + 1)

        # 对列表中的每个事件序列执行相同的裁剪操作
        # 注意坐标顺序为 (x, y, w, h) -> (w_b, h_b, crop_w, crop_h)
        data_dict['ev_all'] = [e.crop(w_b, h_b, crop_w, crop_h) for e in ev_all]
        data_dict['ev_v1'] = [e.crop(w_b, h_b, crop_w, crop_h) for e in ev_v1]
        data_dict['ev_v2'] = [e.crop(w_b, h_b, crop_w, crop_h) for e in ev_v2]

        # 裁剪图像序列
        img_list = [img[h_b: h_b + crop_h, w_b: w_b + crop_w] for img in imgs]
        data_dict['imgs'] = img_list

        return data_dict



@PIPELINES.register_module
class RandomResize:
    def __init__(self, scale=(0.8, 1.2), interpolation='bilinear', resize_ratio=0.5):
        self.scale = scale
        self.interpolation = interpolation
        self.resize_ratio = resize_ratio

    def __call__(self, data_dict):
        # 支持同时处理图像和事件
        imgs = data_dict['imgs']
        ev_all = data_dict['ev_all']
        ev_v1 = data_dict['ev_v1']
        ev_v2 = data_dict['ev_v2']

        do_resize = np.random.random() < self.resize_ratio
        if not do_resize:
            return data_dict

        resize_scale = random.uniform(self.scale[0], self.scale[1])

        # 缩放图像
        img_list = []
        for img in imgs:
            resize_img = cv2.resize(
                img,
                dsize=None,
                fx=resize_scale,
                fy=resize_scale,
                interpolation=cv2_interp_codes[self.interpolation]
            )
            img_list.append(resize_img)
        data_dict['imgs'] = img_list

        data_dict['ev_all'] = [e.scale_event_seq(resize_scale) for e in ev_all]
        data_dict['ev_v1'] = [e.scale_event_seq(resize_scale) for e in ev_v1]
        data_dict['ev_v2'] = [e.scale_event_seq(resize_scale) for e in ev_v2]

        return data_dict





# @PIPELINES.register_module
# class RandomRotation:
#     def __init__(self, degrees, rotation_ratio=0.5):
#         if degrees < 0:
#             degrees = -degrees
#         self.degrees = (-degrees, degrees)
#         self.rotation_ratio = rotation_ratio
#
#     def __call__(self, data_dict):
#         imgs = data_dict['imgs']
#         ev_all = data_dict['ev_all']
#         ev_v1 = data_dict['ev_v1']
#         ev_v2 = data_dict['ev_v2']
#         assert isinstance(imgs, list), "imgs must be list"
#
#         rotation = np.random.random() < self.rotation_ratio
#         if not rotation:
#             return data_dict
#
#         # 生成旋转角度和中心
#         angle = np.random.uniform(self.degrees[0], self.degrees[1])
#         h, w = imgs[0].shape[:2]
#         center = ((w - 1) * 0.5, (h - 1) * 0.5)
#         matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)
#
#         # 旋转图像
#         img_list = []
#         for img in imgs:
#             rotated_img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
#             img_list.append(rotated_img)
#
#         # 旋转事件序列（调用EventSequence的rotate方法）
#         data_dict['ev_all'] = ev_all.rotate(angle, center)
#         data_dict['ev_v1'] = ev_v1.rotate(angle, center)
#         data_dict['ev_v2'] = ev_v2.rotate(angle, center)
#         data_dict['imgs'] = img_list
#
#         return data_dict
#
# @PIPELINES.register_module
# class Flip:
#     def __init__(self, direction='horizontal',flip_ratio=0.5):
#         _directions = ['horizontal', 'vertical','diagonal']
#         assert direction in _directions,"flip direction not define!"
#         self.flip_ratio = flip_ratio
#         self.direction = direction
#
#     def __call__(self, data_dict):
#         imgs = data_dict['imgs']
#         ev_all = data_dict['ev_all']
#         ev_v1 = data_dict['ev_v1']
#         ev_v2 = data_dict['ev_v2']
#         assert isinstance(imgs,list), "imgs must be list"
#         flip = np.random.random() < self.flip_ratio
#         img_list = []
#         if not flip:
#             return data_dict
#         if self.direction == 'horizontal':
#             flag = 1
#             ev_all=ev_all.flip_horizontally()
#             ev_v1 = ev_v1.flip_horizontally()
#             ev_v2 = ev_v2.flip_horizontally()
#         elif self.direction == 'vertical':
#             flag = 0
#             ev_all=ev_all.flip_vertically()
#             ev_v1 = ev_v1.flip_vertically()
#             ev_v2 = ev_v2.flip_vertically()
#         else:
#             flag = -1
#         for img in imgs:
#             flip_img = cv2.flip(img, flag)
#             img_list.append(flip_img)
#         data_dict['imgs'] = img_list
#         data_dict['ev_all'] = ev_all
#         data_dict['ev_v1'] = ev_v1
#         data_dict['ev_v2'] = ev_v2
#         return data_dict
#
# @PIPELINES.register_module
# class RandomCrop:
#     def __init__(self, crop_h, crop_w, random_size=False, crop_ratio=0.5):
#         self.crop_h = crop_h
#         self.crop_w = crop_w
#         self.random_size = random_size
#         self.crop_ratio = crop_ratio
#
#     def __call__(self, data_dict):
#         # print(f"开始进行裁剪,大小为{self.crop_h},{self.crop_w}")
#         imgs = data_dict['imgs']
#         ev_all = data_dict['ev_all']
#         ev_v1 = data_dict['ev_v1']
#         ev_v2 = data_dict['ev_v2']
#
#         # crop = np.random.random() < self.crop_ratio
#         crop=True
#         if not crop:
#             # --- 修复点 1：必须返回字典，而不是 imgs 列表 ---
#             return data_dict
#
#         img_dim = imgs[0].shape
#         img_h, img_w = img_dim[:2]
#
#         assert self.crop_h <= img_h and self.crop_w <= img_w, "目标尺寸大于原图！"
#
#         crop_h, crop_w = self.crop_h, self.crop_w
#         if self.random_size:
#             crop_h = np.random.randint(self.crop_h // 2, img_h)
#             crop_w = np.random.randint(self.crop_w // 2, img_w)
#
#         # h_b 是起始行(Y), w_b 是起始列(X)
#         h_b = np.random.randint(0, img_h - crop_h + 1)
#         w_b = np.random.randint(0, img_w - crop_w + 1)
#
#         # --- 修复点 2：事件裁剪的坐标顺序必须是 (x, y, w, h) ---
#         # 对应 (w_b, h_b, crop_w, crop_h)
#         data_dict['ev_all'] = ev_all.crop(w_b, h_b, crop_w, crop_h)
#         data_dict['ev_v1'] = ev_v1.crop(w_b, h_b, crop_w, crop_h)
#         data_dict['ev_v2'] = ev_v2.crop(w_b, h_b, crop_w, crop_h)
#
#         # 裁剪图像
#         img_list = [img[h_b: h_b + crop_h, w_b: w_b + crop_w] for img in imgs]
#         data_dict['imgs'] = img_list
#
#         return data_dict


# @PIPELINES.register_module
# class RandomResize:
#     def __init__(self, scale=(0.8, 1.2), interpolation='bilinear', resize_ratio=0.5):
#         self.scale = scale
#         self.interpolation = interpolation
#         self.resize_ratio = resize_ratio
#
#     def __call__(self, imgs):
#         assert isinstance(imgs, list), "imgs must be list"
#         resize = np.random.random() < self.resize_ratio
#         if not resize:
#             return imgs
#         resize_scale = random.uniform(self.scale[0], self.scale[1])
#         img_list = []
#         for img in imgs:
#             resize_img = cv2.resize(img, dsize=None, fx=resize_scale, fy=resize_scale,
#                                     interpolation=cv2_interp_codes[self.interpolation])
#             img_list.append(resize_img)
#         return img_list

