# -*- coding: utf-8 -*-
"""
水表读数识别程序（传统 OpenCV 图像处理方法）
================================================
适用表型：5 位字轮整数 + 4 个红色指针小数（×0.1 / ×0.01 / ×0.001 / ×0.0001）
功能流程：
    第 1 步：读取图像，利用蓝色外壳与凸包差分定位圆形表盘区域
    第 2 步：定位上方字轮矩形框，测量表盘倾角并做仿射旋转矫正（把表盘摆正）
    第 3 步：在 HSV + Lab 颜色空间提取 4 个红色指针，按从右到左匹配倍率
    第 4 步：对每个指针做“距离变换”找中心圆心、“最远轮廓点”找针尖，求顺时针角度
    第 5 步：从低位到高位做“级联进位校正”，把指针角度转为准确小数
    第 6 步：对字轮区域做“黑帽运算”提取黑色数字笔画，再用多字体模板匹配识别 5 位整数
    第 7 步：合并“整数 + 小数”输出最终吨数（m³），并绘制过程可视化图与最终标注图

运行示例：
    .venv\\Scripts\\python.exe water_meter_recognizer.py images\\sample_meter.jpg
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ==============================================================================
# 数据结构定义：用来清晰地保存每一步的识别结果
# ==============================================================================

@dataclass
class PointerResult:
    """单个红色指针的识别结果"""
    scale_name: str              # 倍率名称，例如 "×0.1"
    scale_value: float           # 倍率数值，例如 0.1
    center: Tuple[float, float]  # 指针旋转中心（圆心坐标 x, y）
    tip: Tuple[float, float]     # 指针尖端坐标 (x, y)
    hub_radius: float            # 指针中心圆盘半径（像素）
    angle_deg: float             # 相对 12 点钟方向的顺时针夹角 (0 ~ 360°)
    raw_value: float             # 连续读数 = angle_deg / 36.0 (0 ~ 10)
    digit: int                   # 经过级联进位校正后的准确数字 (0 ~ 9)
    bbox: Tuple[int, int, int, int]  # 指针外接框 (x, y, w, h)


@dataclass
class DigitResult:
    """字轮中单个数字的识别结果"""
    index: int       # 第几位（从左到右 0~4）
    digit: int       # 识别出的数字 (0~9)
    score: float     # 模板匹配最高相似度得分 (-1 ~ 1，越接近 1 越像)
    second_digit: int
    second_score: float


@dataclass
class MeterReadingResult:
    """整块水表的最终识别结果"""
    image_path: str
    tilt_angle_deg: float        # 表盘倾斜角度（度）
    pointers: List[PointerResult]
    roller_digits: List[DigitResult]
    integer_str: str             # 5 位整数字符串，如 "01731"
    integer_value: int           # 整数吨数，如 1731
    decimal_value: float         # 小数吨数，如 0.1800
    total_tons: float            # 总吨数 = 整数 + 小数，如 1731.1800


# ==============================================================================
# 工具函数：图像读写（英文路径用标准 cv2.imread/imwrite，中文路径自动兼容）& 中文绘制
# ==============================================================================

def load_image(path: str | Path) -> np.ndarray:
    """读取图像：英文路径直接使用标准 cv2.imread，若含中文路径自动回退到 imdecode"""
    path_str = str(path)
    if path_str.isascii():
        img = cv2.imread(path_str, cv2.IMREAD_COLOR)
    else:
        data = np.fromfile(path_str, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片：{path}")
    return img


def save_image(path: str | Path, img: np.ndarray) -> None:
    """保存图像：英文路径直接使用标准 cv2.imwrite，若含中文路径自动回退到 imencode"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path_str = str(path)
    if path_str.isascii():
        ok = cv2.imwrite(path_str, img)
        if not ok:
            raise RuntimeError(f"保存图片失败：{path}")
    else:
        ext = path.suffix.lower() or ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            raise RuntimeError(f"保存图片失败：{path}")
        buf.tofile(path_str)


def find_chinese_font(size: int = 20) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """自动寻找 Windows 系统自带中文字体，避免图上中文变问号"""
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",     # 微软雅黑
        r"C:\Windows\Fonts\msyhbd.ttc",   # 微软雅黑粗体
        r"C:\Windows\Fonts\simhei.ttf",   # 黑体
        r"C:\Windows\Fonts\simsun.ttc",   # 宋体
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_cn_text(
    img_bgr: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    font_size: int = 20,
    color_bgr: Tuple[int, int, int] = (255, 255, 255),
    bg_bgr: Tuple[int, int, int] | None = None,
    pad: int = 4,
) -> np.ndarray:
    """使用 Pillow 在 OpenCV 图像上清晰绘制中文文字"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = find_chinese_font(font_size)

    x, y = pos
    if bg_bgr is not None:
        bbox = draw.textbbox((x, y), text, font=font)
        bg_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=bg_rgb,
        )

    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text((x, y), text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ==============================================================================
# 第 1 步：定位圆形表盘区域
# ==============================================================================

def detect_dial_region(img_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float], float, np.ndarray]:
    """
    定位水表圆形表盘区域。
    原理（通俗版）：
        1. 把图片转到 HSV 颜色空间，挑出蓝色的水表外壳（blue_mask）。
        2. 给蓝色外壳画一个“橡皮筋紧绷外框”（凸包 convexHull），把整个表包住。
        3. 用“凸包区域”减去“蓝色外壳”，中间空出来的那个最大圆形区域就是表盘！
    返回：
        dial_cnt   : 表盘轮廓
        (dcx, dcy) : 表盘中心坐标
        dr         : 表盘近似半径
        blue_mask  : 蓝色外壳掩膜（用于过程可视化）
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. 提取蓝色外壳（OpenCV 中 H 色相范围是 0~180，蓝色大致在 85~125）
    blue_mask = cv2.inRange(hsv, (85, 60, 60), (125, 255, 255))

    # 闭运算（先膨胀再腐蚀）：填平蓝色外壳上的小反光孔洞
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel_close)

    cnts, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cnt_blue = max(cnts, key=cv2.contourArea)
        # 2. 求凸包并减去蓝色区域，得到中间表盘孔洞
        hull = cv2.convexHull(cnt_blue)
        hull_mask = np.zeros_like(blue_mask)
        cv2.drawContours(hull_mask, [hull], -1, 255, -1)

        inner = cv2.subtract(hull_mask, blue_mask)
        # 开运算（先腐蚀再膨胀）：去掉边缘毛刺和细缝
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        inner = cv2.morphologyEx(inner, cv2.MORPH_OPEN, kernel_open)

        icnts, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if icnts:
            dial_cnt = max(icnts, key=cv2.contourArea)
            if cv2.contourArea(dial_cnt) > 0.10 * h * w:
                (_, _), dr = cv2.minEnclosingCircle(dial_cnt)
                M = cv2.moments(dial_cnt)
                dcx = M["m10"] / (M["m00"] + 1e-6)
                dcy = M["m01"] / (M["m00"] + 1e-6)
                return dial_cnt, (dcx, dcy), float(dr), blue_mask

    # 兜底方案：如果以后换了非蓝色外壳水表，用霍夫圆检测或默认中心圆
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (9, 9), 2),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) // 2,
        param1=100,
        param2=50,
        minRadius=int(min(h, w) * 0.30),
        maxRadius=int(min(h, w) * 0.55),
    )
    if circles is not None:
        cx, cy, r = circles[0][0]
    else:
        cx, cy, r = w / 2.0, h / 2.0, min(h, w) * 0.42

    fallback_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(fallback_mask, (int(cx), int(cy)), int(r), 255, -1)
    fcnts, _ = cv2.findContours(fallback_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return fcnts[0], (float(cx), float(cy)), float(r), blue_mask


# ==============================================================================
# 第 2 步：定位字轮框并计算倾角，对整张表盘做旋转矫正
# ==============================================================================

def detect_roller_box_and_deskew(
    img_bgr: np.ndarray,
    dial_cnt: np.ndarray,
    dial_center: Tuple[float, float],
    dial_radius: float,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], float]:
    """
    在表盘上半区找到深灰色的长方形“字轮窗口”，测出它的倾斜角度，
    然后用仿射变换把整张图反向旋转摆正，保证所有小表盘的 0 刻度朝正上方。
    返回：
        deskewed_bgr   : 旋转摆正后的彩色图像
        deskewed_dial_mask : 摆正后的表盘内部掩膜（已略微内缩，避开表框阴影）
        roller_bbox    : 摆正后字轮窗口的矩形坐标 (x, y, w, h)
        tilt_angle     : 检出的倾斜角度（度）
    """
    h, w = img_bgr.shape[:2]
    dcx, dcy = dial_center
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. 只在表盘上半区域搜索字轮框，缩小搜索范围、排除指针干扰
    x0 = max(0, int(dcx - dial_radius * 0.85))
    x1 = min(w, int(dcx + dial_radius * 0.85))
    y0 = max(0, int(dcy - dial_radius * 0.68))
    y1 = min(h, int(dcy - dial_radius * 0.05))
    upper_roi = gray[y0:y1, x0:x1]

    # 2. 字轮窗口比周围白色表盘暗，使用 Otsu 自动阈值反色二值化提取深色凹槽
    blur = cv2.GaussianBlur(upper_roi, (5, 5), 0)
    _, dark_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    cnts, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_rect = None
    best_score = -1.0

    for c in cnts:
        area = cv2.contourArea(c)
        if area < (dial_radius ** 2) * 0.03:
            continue
        # 最小外接旋转矩形，可以顺带测出矩形的倾斜角
        (rx, ry), (rw, rh), rangle = cv2.minAreaRect(c)
        if rw < rh:
            rw, rh = rh, rw
            rangle += 90.0
        # 把角度规范到 [-45°, +45°] 区间
        if rangle > 45.0:
            rangle -= 90.0
        elif rangle < -45.0:
            rangle += 90.0

        aspect = rw / (rh + 1e-6)      # 宽高比：5 位字轮窗口通常在 2.0 ~ 5.5 之间
        fill_ratio = area / (rw * rh + 1e-6)  # 矩形填充率：越接近 1 越像标准长方形

        if 2.0 <= aspect <= 5.5 and fill_ratio > 0.65:
            score = area * fill_ratio
            if score > best_score:
                best_score = score
                best_rect = ((rx + x0, ry + y0), (rw, rh), rangle)

    if best_rect is None:
        raise RuntimeError("未能在表盘上半区检测到字轮矩形窗口，请检查图片是否清晰或表盘是否完整。")

    (rcx, rcy), (rw, rh), tilt_angle = best_rect

    # 3. 围绕表盘中心做仿射旋转，把整个表盘摆正
    rot_mat = cv2.getRotationMatrix2D((dcx, dcy), tilt_angle, 1.0)
    deskewed_bgr = cv2.warpAffine(
        img_bgr, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    # 同步旋转表盘掩膜（并内缩一点避开外圈金属环）
    dial_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(dial_mask, [dial_cnt], -1, 255, -1)
    dial_mask = cv2.erode(dial_mask, np.ones((11, 11), np.uint8))
    deskewed_dial_mask = cv2.warpAffine(dial_mask, rot_mat, (w, h), flags=cv2.INTER_NEAREST)

    # 计算字轮中心旋转后的新坐标，进而得到水平对齐的字轮外接框
    new_rc = rot_mat @ np.array([rcx, rcy, 1.0])
    bx = max(0, int(round(new_rc[0] - rw / 2.0)))
    by = max(0, int(round(new_rc[1] - rh / 2.0)))
    bw = min(w - bx, int(round(rw)))
    bh = min(h - by, int(round(rh)))

    return deskewed_bgr, deskewed_dial_mask, (bx, by, bw, bh), float(tilt_angle)


# ==============================================================================
# 第 3 & 4 & 5 步：提取 4 个红色指针、计算角度、级联进位校正
# ==============================================================================

def detect_and_read_pointers(
    deskewed_bgr: np.ndarray,
    dial_mask: np.ndarray,
    roller_bbox: Tuple[int, int, int, int],
) -> Tuple[List[PointerResult], np.ndarray]:
    """
    在摆正后的表盘图像中识别 4 个红色指针的读数。
    核心技术：
        1. HSV 红色掩膜 + Lab 颜色空间 a 通道联合分割，稳健提取红色指针。
        2. 按水平坐标 X 从右到左排序，固定对应 ×0.1、×0.01、×0.001、×0.0001。
        3. 距离变换（Distance Transform）找中心圆心，轮廓最远点簇找针尖，避免 180° 反向误判。
        4. 从低位（×0.0001）向高位（×0.1）做级联进位校正，彻底解决“指向 1.8 误读成 2”的问题。
    """
    hsv = cv2.cvtColor(deskewed_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(deskewed_bgr, cv2.COLOR_BGR2LAB)

    # 1. HSV 空间中，红色跨越 0° 边界，需要把 [0, 15] 和 [165, 180] 两段合并
    red_low = cv2.inRange(hsv, (0, 55, 40), (15, 255, 255))
    red_high = cv2.inRange(hsv, (165, 55, 40), (180, 255, 255))
    red_hsv = cv2.bitwise_or(red_low, red_high)

    # Lab 空间中 a 通道 > 140 表示明显偏红，与 HSV 取交集/并集可以进一步抑制杂色
    a_channel = lab[:, :, 1]
    red_lab = cv2.inRange(a_channel, 142, 255)
    red_mask = cv2.bitwise_and(cv2.bitwise_or(red_hsv, red_lab), dial_mask)

    # 排除字轮矩形框内部区域（防止个别红字轮干扰）
    rx, ry, rw, rh = roller_bbox
    red_mask[max(0, ry - 4):ry + rh + 4, max(0, rx - 4):rx + rw + 4] = 0

    # 形态学去噪：先开运算去小红点，再闭运算把指针内部小高光补齐
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    cnts, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 过滤掉面积过小的噪点，只保留面积最大的前 4 个红色区域
    valid_cnts = [c for c in cnts if cv2.contourArea(c) >= 120]
    valid_cnts = sorted(valid_cnts, key=cv2.contourArea, reverse=True)[:4]

    if len(valid_cnts) != 4:
        raise RuntimeError(f"检测到 {len(valid_cnts)} 个红色指针区域（预期为 4 个），请检查光照或红色阈值。")

    # 2. 按外接框中心 X 坐标“从右到左”排序，严格对应四个倍率
    valid_cnts.sort(key=lambda c: cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] / 2.0, reverse=True)
    scales = [
        ("×0.1", 0.1),
        ("×0.01", 0.01),
        ("×0.001", 0.001),
        ("×0.0001", 0.0001),
    ]

    raw_pointers: List[PointerResult] = []
    for (scale_name, scale_val), cnt in zip(scales, valid_cnts):
        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = 4
        sub_mask = np.zeros((bh + 2 * pad, bw + 2 * pad), dtype=np.uint8)
        shifted_cnt = cnt - np.array([[[x - pad, y - pad]]])
        cv2.drawContours(sub_mask, [shifted_cnt], -1, 255, -1)

        # 3a. 欧氏距离变换：每个前景像素记录到最近边界的距离，最大值处就是指针圆盘正中心！
        dt = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
        max_dist = float(dt.max())
        # 取峰值附近 (>= 95% 最大值) 做加权质心，得到亚像素级圆心，比单个整数像素更准
        peak_y, peak_x = np.where(dt >= max_dist * 0.95)
        weights = dt[peak_y, peak_x]
        cx = x - pad + float(np.sum(peak_x * weights) / np.sum(weights))
        cy = y - pad + float(np.sum(peak_y * weights) / np.sum(weights))

        # 3b. 找针尖：轮廓上距离圆心最远的若干点的平均位置，能消除单个锯齿像素抖动
        pts = cnt.reshape(-1, 2).astype(np.float64)
        dists = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
        top_k = max(3, min(7, len(pts) // 15))
        far_pts = pts[np.argsort(dists)[-top_k:]]
        tx, ty = float(far_pts[:, 0].mean()), float(far_pts[:, 1].mean())

        # 3c. 计算向量 (cx, cy) -> (tx, ty) 相对正上方 (0, -1) 的顺时针夹角
        vx, vy = tx - cx, ty - cy
        angle_deg = math.degrees(math.atan2(vx, -vy)) % 360.0
        raw_val = angle_deg / 36.0  # 一圈 360° 共 10 格，每格 36°

        raw_pointers.append(
            PointerResult(
                scale_name=scale_name,
                scale_value=scale_val,
                center=(cx, cy),
                tip=(tx, ty),
                hub_radius=max_dist,
                angle_deg=angle_deg,
                raw_value=raw_val,
                digit=0,  # 下一步做级联校正后填入
                bbox=(x, y, bw, bh),
            )
        )

    # 4. 级联进位校正（从最低位 ×0.0001 往最高位 ×0.1 逐级推算）
    # 数学原理：若低位整体进度为 f_low ∈ [0, 1)，则当前高位指针的理论指向应为 digit + f_low，
    # 因此反向减去 f_low 再四舍五入取模 10，即可在 ±0.5 格（±18°）误差内稳定得到准确数字！
    f_low = 0.0
    for idx in range(len(raw_pointers) - 1, -1, -1):
        p = raw_pointers[idx]
        corrected_digit = int(round(p.raw_value - f_low)) % 10
        p.digit = corrected_digit
        f_low = (corrected_digit + f_low) / 10.0

    return raw_pointers, red_mask


# ==============================================================================
# 第 6 步：字轮 5 位整数识别（黑帽提取笔画 + 固定画布多字体模板匹配）
# ==============================================================================

def _build_digit_templates(
    canvas_w: int,
    canvas_h: int,
    target_heights: List[int],
) -> Dict[int, List[np.ndarray]]:
    """
    使用 Windows 标准无衬线字体自动生成 0~9 的多字体、多尺度灰度模板。
    关键技巧：所有数字（包括很窄的 "1"）都放在同样宽度的黑色画布居中位置，
    这样匹配时 "1" 就不会误贴到 "0" 或 "8" 的单侧笔画上！
    """
    font_paths = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\verdana.ttf",
    ]
    templates: Dict[int, List[np.ndarray]] = {d: [] for d in range(10)}

    for fp in font_paths:
        if not os.path.exists(fp):
            continue
        try:
            font = ImageFont.truetype(fp, 64)
        except Exception:
            continue

        for d in range(10):
            canvas = Image.new("L", (100, 100), 0)
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 10), str(d), fill=255, font=font)
            arr = np.array(canvas)
            ys, xs = np.where(arr > 80)
            if len(xs) == 0:
                continue
            crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            ch, cw = crop.shape

            for th in target_heights:
                for width_scale in (0.95, 1.15):
                    tw = max(4, int(round(cw * (th / ch) * width_scale)))
                    if tw > canvas_w - 2 or th > canvas_h - 2:
                        continue
                    resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
                    tpl = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
                    ox = (canvas_w - tw) // 2
                    oy = (canvas_h - th) // 2
                    tpl[oy:oy + th, ox:ox + tw] = resized
                    # 轻微高斯模糊，让模板对实际拍摄的轻微虚焦与笔画粗细差异更宽容
                    tpl = cv2.GaussianBlur(tpl, (3, 3), 0).astype(np.float32)
                    templates[d].append(tpl)

    if not templates[0]:
        raise RuntimeError("未能加载任何系统字体来生成数字模板，请检查 C:\\Windows\\Fonts 目录。")
    return templates


def recognize_roller_digits(
    deskewed_bgr: np.ndarray,
    roller_bbox: Tuple[int, int, int, int],
    num_digits: int = 5,
) -> Tuple[List[DigitResult], np.ndarray, np.ndarray]:
    """
    识别字轮窗口中的 5 位整数数字。
    原理（通俗版）：
        1. 裁出字轮窗口，按比例去掉外围厚重的深灰色边框，只留内部 5 个滚轮。
        2. 使用“黑帽运算（Black-Hat = 闭运算 - 原图）”把较暗的细笔画提取成明亮的白色，
           同时自动消除光照不均和背景灰底。
        3. 把区域均匀切成 5 个字槽，用 0~9 多字体模板做归一化互相关（TM_CCOEFF_NORMED）匹配，
           得分最高者即为识别数字。
    返回：
        digit_results : 5 位数字识别结果列表
        roller_crop   : 字轮原图裁剪（用于可视化）
        blackhat_img  : 黑帽增强后的字轮图（用于可视化）
    """
    rx, ry, rw, rh = roller_bbox
    roller_crop = deskewed_bgr[ry:ry + rh, rx:rx + rw].copy()
    gray = cv2.cvtColor(roller_crop, cv2.COLOR_BGR2GRAY)

    # 1. 裁掉外围凹槽暗边框（顶部阴影较厚约 24%，底部约 8%，左右各约 6%）
    y0, y1 = int(rh * 0.24), int(rh * 0.92)
    x0, x1 = int(rw * 0.06), int(rw * 0.94)
    inner = gray[y0:y1, x0:x1]
    ih, iw = inner.shape

    # 2. 黑帽运算：专门用来在灰亮底色上提取黑色文字笔画
    ksize = max(7, int(round(ih * 0.28)) | 1)  # 保证为奇数
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blackhat = cv2.morphologyEx(inner, cv2.MORPH_BLACKHAT, kernel)
    bh_float = blackhat.astype(np.float32)

    # 3. 按当前字轮尺寸动态生成 0~9 模板
    slot_w = iw / float(num_digits)
    canvas_w = max(12, int(round(slot_w * 0.78)))
    canvas_h = max(16, int(round(ih * 0.78)))
    target_heights = [max(10, int(round(ih * r))) for r in (0.50, 0.58, 0.66)]
    templates = _build_digit_templates(canvas_w, canvas_h, target_heights)

    # 4. 逐个字槽进行滑动窗口模板匹配
    digit_results: List[DigitResult] = []
    for i in range(num_digits):
        sx0 = max(0, int(round(i * slot_w)) - 1)
        sx1 = min(iw, int(round((i + 1) * slot_w)) + 1)
        slot = bh_float[:, sx0:sx1]

        scores: Dict[int, float] = {}
        for d in range(10):
            best_s = -1.0
            for tpl in templates[d]:
                if tpl.shape[0] > slot.shape[0] or tpl.shape[1] > slot.shape[1]:
                    continue
                res = cv2.matchTemplate(slot, tpl, cv2.TM_CCOEFF_NORMED)
                s = float(res.max())
                if s > best_s:
                    best_s = s
            scores[d] = best_s

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        digit_results.append(
            DigitResult(
                index=i,
                digit=ranked[0][0],
                score=ranked[0][1],
                second_digit=ranked[1][0],
                second_score=ranked[1][1],
            )
        )

    return digit_results, roller_crop, blackhat


# ==============================================================================
# 第 7 步：生成直观的最终标注图 & 6 步过程拆解图
# ==============================================================================

def render_visualizations(
    orig_bgr: np.ndarray,
    blue_mask: np.ndarray,
    dial_cnt: np.ndarray,
    deskewed_bgr: np.ndarray,
    red_mask: np.ndarray,
    roller_bbox: Tuple[int, int, int, int],
    roller_crop: np.ndarray,
    blackhat_img: np.ndarray,
    result: MeterReadingResult,
    output_dir: Path,
) -> Tuple[Path, Path]:
    """生成两张图：1) 最终识别结果标注图；2) OpenCV 六步处理过程对比图（方便学习和汇报）"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- 图 1：最终识别标注图 ---
    vis = deskewed_bgr.copy()
    rx, ry, rw, rh = roller_bbox
    # 标出字轮框和 5 位数字
    cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (0, 220, 0), 2)
    vis = draw_cn_text(
        vis,
        f"字轮整数：{result.integer_str} m³",
        (rx, max(8, ry - 30)),
        font_size=18,
        color_bgr=(255, 255, 255),
        bg_bgr=(0, 140, 0),
    )

    # 标出 4 个红色指针的圆心、指向箭头、0 刻度参考线和识别数字
    label_offsets = [
        (-8, -50),    # ×0.1
        (24, 12),     # ×0.01
        (-52, 34),    # ×0.001
        (-110, -54),  # ×0.0001
    ]
    for idx, p in enumerate(result.pointers):
        cx, cy = int(round(p.center[0])), int(round(p.center[1]))
        tx, ty = int(round(p.tip[0])), int(round(p.tip[1]))
        # 12 点钟 0 刻度虚线参考
        cv2.line(vis, (cx, cy), (cx, cy - 30), (200, 200, 200), 1, cv2.LINE_AA)
        # 指针方向箭头（亮绿色）
        cv2.arrowedLine(vis, (cx, cy), (tx, ty), (0, 255, 0), 2, tipLength=0.28)
        # 圆心（青色点）和针尖（黄色点）
        cv2.circle(vis, (cx, cy), 4, (255, 255, 0), -1)
        cv2.circle(vis, (tx, ty), 4, (0, 255, 255), -1)

        ox, oy = label_offsets[idx]
        lx = max(6, min(vis.shape[1] - 115, cx + ox))
        ly = max(6, min(vis.shape[0] - 32, cy + oy))
        vis = draw_cn_text(
            vis,
            f"{p.scale_name}: {p.digit} ({p.raw_value:.2f})",
            (lx, ly),
            font_size=14,
            color_bgr=(255, 255, 255),
            bg_bgr=(180, 40, 40),
            pad=3,
        )

    # 在顶部加上醒目的结果横幅
    banner_h = 84
    banner = np.full((banner_h, vis.shape[1], 3), (32, 36, 44), dtype=np.uint8)
    banner = draw_cn_text(
        banner,
        f"水表总读数：{result.total_tons:.4f} 吨 (m³)",
        (14, 10),
        font_size=24,
        color_bgr=(100, 255, 160),
    )
    pointer_summary = "  ".join(f"{p.scale_name}={p.digit}" for p in result.pointers)
    banner = draw_cn_text(
        banner,
        f"整数={result.integer_value}  |  指针：{pointer_summary}",
        (14, 48),
        font_size=15,
        color_bgr=(230, 235, 240),
    )
    final_vis = np.vstack([banner, vis])
    annotated_path = output_dir / "result_annotated.png"
    save_image(annotated_path, final_vis)

    # --- 图 2：OpenCV 六步处理过程可视化（2行 × 3列） ---
    tile_w, tile_h = 360, 400

    def fit_tile(img: np.ndarray, title: str) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        body_h = tile_h - 38
        ih, iw = img.shape[:2]
        scale = min((tile_w - 16) / iw, (body_h - 12) / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((tile_h, tile_w, 3), (24, 26, 30), dtype=np.uint8)
        ox = (tile_w - nw) // 2
        oy = 38 + (body_h - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized
        canvas = draw_cn_text(canvas, title, (10, 8), font_size=16, color_bgr=(255, 230, 120))
        cv2.rectangle(canvas, (0, 0), (tile_w - 1, tile_h - 1), (70, 75, 85), 1)
        return canvas

    # 面板 1：原图 + 表盘轮廓
    p1 = orig_bgr.copy()
    cv2.drawContours(p1, [dial_cnt], -1, (0, 255, 0), 3)
    t1 = fit_tile(p1, "1. 蓝色外壳凸包定位表盘")

    # 面板 2：旋转摆正后的表盘
    p2 = deskewed_bgr.copy()
    cv2.rectangle(p2, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 2)
    t2 = fit_tile(p2, f"2. 旋转矫正（倾角 {result.tilt_angle_deg:+.2f}°）")

    # 面板 3：红色指针分割掩膜
    p3 = cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR)
    p3[red_mask > 0] = (60, 60, 255)
    t3 = fit_tile(p3, "3. HSV+Lab 提取 4 个红指针")

    # 面板 4：4 个指针放大拼接（展示圆心与针尖）
    zoom_tiles = []
    for p in result.pointers:
        cx, cy = int(round(p.center[0])), int(round(p.center[1]))
        half = 44
        y_a, y_b = max(0, cy - half), min(deskewed_bgr.shape[0], cy + half)
        x_a, x_b = max(0, cx - half), min(deskewed_bgr.shape[1], cx + half)
        patch = deskewed_bgr[y_a:y_b, x_a:x_b].copy()
        lcx, lcy = cx - x_a, cy - y_a
        ltx, lty = int(round(p.tip[0])) - x_a, int(round(p.tip[1])) - y_a
        cv2.line(patch, (lcx, lcy), (lcx, max(2, lcy - 34)), (220, 220, 220), 1)
        cv2.arrowedLine(patch, (lcx, lcy), (ltx, lty), (0, 255, 0), 2, tipLength=0.3)
        cv2.circle(patch, (lcx, lcy), 3, (255, 255, 0), -1)
        cv2.circle(patch, (ltx, lty), 3, (0, 255, 255), -1)
        patch = cv2.resize(patch, (165, 165), interpolation=cv2.INTER_CUBIC)
        patch = draw_cn_text(
            patch,
            f"{p.scale_name}→{p.digit} ({p.angle_deg:.0f}°)",
            (6, 4),
            font_size=14,
            color_bgr=(255, 255, 255),
            bg_bgr=(40, 40, 40),
            pad=2,
        )
        zoom_tiles.append(patch)
    grid_p4 = np.vstack([
        np.hstack([zoom_tiles[0], zoom_tiles[1]]),
        np.hstack([zoom_tiles[2], zoom_tiles[3]]),
    ])
    t4 = fit_tile(grid_p4, "4. 距离变换圆心与针尖放大")

    # 面板 5：字轮原图 + 黑帽笔画提取 + 匹配结果
    rc_big = cv2.resize(roller_crop, (330, 102), interpolation=cv2.INTER_CUBIC)
    bh_norm = cv2.normalize(blackhat_img, None, 0, 255, cv2.NORM_MINMAX)
    bh_big = cv2.resize(cv2.cvtColor(bh_norm, cv2.COLOR_GRAY2BGR), (330, 92), interpolation=cv2.INTER_CUBIC)
    # 画出 5 个字槽分割线
    for k in range(1, 5):
        lx = int(round(k * 330 / 5))
        cv2.line(bh_big, (lx, 0), (lx, 92), (0, 200, 255), 1)
    p5 = np.full((320, 340, 3), (24, 26, 30), dtype=np.uint8)
    p5[10:112, 5:335] = rc_big
    p5 = draw_cn_text(p5, "▲ 矫正后字轮原图", (8, 118), font_size=14, color_bgr=(200, 220, 255))
    p5[148:240, 5:335] = bh_big
    score_line = "  ".join(f"{d.digit}({d.score:.2f})" for d in result.roller_digits)
    p5 = draw_cn_text(p5, f"▲ 黑帽笔画提取与 5 槽切分", (8, 246), font_size=14, color_bgr=(200, 220, 255))
    p5 = draw_cn_text(p5, f"识别：{score_line}", (8, 276), font_size=15, color_bgr=(100, 255, 160))
    t5 = fit_tile(p5, "5. 字轮黑帽提取与模板匹配")

    # 面板 6：最终结果图缩略
    t6 = fit_tile(final_vis, "6. 融合输出最终吨数")

    pipeline_grid = np.vstack([
        np.hstack([t1, t2, t3]),
        np.hstack([t4, t5, t6]),
    ])
    pipeline_path = output_dir / "pipeline_steps.png"
    save_image(pipeline_path, pipeline_grid)

    return annotated_path, pipeline_path


# ==============================================================================
# 主流程入口
# ==============================================================================

def recognize_water_meter(image_path: str | Path, output_dir: str | Path = "output") -> MeterReadingResult:
    """串联全部步骤，完成单张水表图片识别并输出可视化图与 JSON 结果"""
    orig_bgr = load_image(image_path)

    # 第 1 步：表盘定位
    dial_cnt, dial_center, dial_radius, blue_mask = detect_dial_region(orig_bgr)

    # 第 2 步：字轮框定位 & 倾斜矫正
    deskewed_bgr, dial_mask, roller_bbox, tilt_angle = detect_roller_box_and_deskew(
        orig_bgr, dial_cnt, dial_center, dial_radius
    )

    # 第 3~5 步：识别 4 个红色指针（先识别各指针所指数字）
    pointers, red_mask = detect_and_read_pointers(deskewed_bgr, dial_mask, roller_bbox)

    # 第 6 步：识别上方 5 位字轮整数
    roller_digits, roller_crop, blackhat_img = recognize_roller_digits(deskewed_bgr, roller_bbox)

    # 第 7 步：合成总吨数（整数 + 小数）
    integer_str = "".join(str(d.digit) for d in roller_digits)
    integer_value = int(integer_str)
    decimal_value = round(sum(p.digit * p.scale_value for p in pointers), 4)
    total_tons = round(integer_value + decimal_value, 4)

    result = MeterReadingResult(
        image_path=str(image_path),
        tilt_angle_deg=round(tilt_angle, 2),
        pointers=pointers,
        roller_digits=roller_digits,
        integer_str=integer_str,
        integer_value=integer_value,
        decimal_value=decimal_value,
        total_tons=total_tons,
    )

    out_dir = Path(output_dir)
    annotated_path, pipeline_path = render_visualizations(
        orig_bgr=orig_bgr,
        blue_mask=blue_mask,
        dial_cnt=dial_cnt,
        deskewed_bgr=deskewed_bgr,
        red_mask=red_mask,
        roller_bbox=roller_bbox,
        roller_crop=roller_crop,
        blackhat_img=blackhat_img,
        result=result,
        output_dir=out_dir,
    )

    # 保存结构化 JSON，方便后续批量评测或接入其他系统
    json_path = out_dir / "result.json"
    json_path.write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 控制台打印中文识别报告
    print("=" * 56)
    print(f"测试图片：{image_path}")
    print(f"表盘倾角：{result.tilt_angle_deg:+.2f}°（已自动摆正）")
    print("-" * 56)
    print("【第一步：各红色指针识别结果】")
    for p in result.pointers:
        print(
            f"  {p.scale_name:<7s} | 角度={p.angle_deg:6.2f}° | "
            f"连续值={p.raw_value:4.2f} | 校正后数字={p.digit}"
        )
    print(f"  => 指针小数部分合计：{result.decimal_value:.4f} m³")
    print("-" * 56)
    print("【第二步：上方 5 位字轮整数识别结果】")
    for d in result.roller_digits:
        print(
            f"  第 {d.index + 1} 位 | 识别数字={d.digit}（匹配度 {d.score:.3f}，"
            f"次优={d.second_digit}:{d.second_score:.3f}）"
        )
    print(f"  => 字轮整数部分：{result.integer_str}（{result.integer_value} m³）")
    print("-" * 56)
    print(f"【最终输出】水表显示吨数：{result.total_tons:.4f} 吨 (m³)")
    print("=" * 56)
    print(f"最终标注图：{annotated_path}")
    print(f"六步过程图：{pipeline_path}")
    print(f"结构化数据：{json_path}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="传统 OpenCV 图像处理方法识别水表读数")
    parser.add_argument(
        "image",
        nargs="?",
        default="images/sample_meter.jpg",
        help="待识别的水表图片路径（默认：images/sample_meter.jpg）",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output",
        help="结果输出目录（默认：output）",
    )
    args = parser.parse_args()
    recognize_water_meter(args.image, args.output)


if __name__ == "__main__":
    main()
