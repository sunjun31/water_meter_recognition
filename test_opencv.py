# -*- coding: utf-8 -*-
"""
PyCharm 环境验证脚本
用法：在 PyCharm 中打开本文件，右键选择 Run 'test_opencv' 即可验证环境是否配置成功。
"""

import cv2
import numpy as np
from PIL import Image
import matplotlib

print("OpenCV 版本:", cv2.__version__)
print("NumPy  版本:", np.__version__)
print("Pillow 版本:", Image.__version__)
print("Matplotlib 版本:", matplotlib.__version__)

# 项目路径已改为纯英文，可以直接使用标准的 cv2.imread 读取图片
img = cv2.imread("images/sample_meter.jpg")
assert img is not None, "图片读取失败，请确认当前工作目录为 D:\\water_meter_recognition"
print("测试图片尺寸 (高, 宽, 通道数):", img.shape)
print("恭喜！本地 OpenCV 环境已完全就绪，可以开始在 PyCharm 中写代码了。")

cv2.imshow("image", img)
cv2.waitKey()
