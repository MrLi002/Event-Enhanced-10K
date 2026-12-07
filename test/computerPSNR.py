from cacti.utils.metrics import compare_psnr, compare_ssim
import cv2

image1=r"D:\postGraduate\code\project\STFormer-init\dataset\bs_ergb\3_TRAINING\acquarium_01\images\000001.png"
image2=r"D:\postGraduate\code\project\STFormer-init\dataset\bs_ergb\3_TRAINING\acquarium_01\images\000001.png"

img1 = cv2.imread(image1)
img2 = cv2.imread(image2)

psnr = compare_psnr(img1, img2)
print("psnr:",psnr)
ssim = compare_ssim(img1, img2)
print("ssim:",ssim)
