# -*- coding: utf-8 -*-
"""
水表读数识别程序（传统 OpenCV 图像处理方法 v2）
================================================
适用表型：5 位字轮整数 + 4 个红色指针小数（×0.1 / ×0.01 / ×0.001 / ×0.0001）
功能流程：
    第 0 步：统一短边缩放 + Lab 亮度自适应 Gamma & CLAHE 光照均衡（应对暗光/强反光/起雾/阴影）
    第 1 步：利用蓝色外壳与凸包差分定位圆形表盘，并通过距离变换求最大内切圆（免疫外圈反光凸起）
    第 2 步：内圆掩膜屏蔽外圈黑环，融合 Otsu / 自适应阈值 / 黑帽三种候选定位字轮框，裁边并旋转矫正
    第 3 步：在 HSV + Lab 颜色空间提取 4 个红色指针，结合几何滤波排除反光杂斑，按从右到左匹配倍率
    第 4 步：对每个指针做“距离变换”找亚像素圆心、“最远轮廓点”找针尖，求顺时针角度
    第 5 步：从低位到高位做“级联进位校正”，把指针角度转为准确小数
    第 6 步：对字轮区域做局部 CLAHE + 锐化 + 黑帽运算提取笔画，再用多字体模板匹配识别 5 位整数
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
# 消融实验开关：默认全部开启 = 完整 v2.1 流水线（正常使用时无需修改）
# ablation_study.py 会临时关闭其中某些模块以评估各模块的贡献
# ==============================================================================

ABLATION_DEFAULTS: Dict[str, bool] = {
    # 第 0 步
    "resize": True,               # 短边 480 px 分辨率归一化
    "illum_gamma": True,          # Lab-L 自适应 Gamma
    "illum_clahe": True,          # Lab-L CLAHE
    # 第 1 步
    "dial_dt_incircle": True,     # 距离变换最大内切圆（关闭 → 最小外接圆）
    # 第 2 步
    "roller_inner_mask": True,    # 0.84r 内切圆掩膜 + 亮色填充
    "roller_otsu": True,          # 候选 A：掩膜内 Otsu
    "roller_adapt": True,         # 候选 B：局部自适应阈值
    "roller_blackhat": True,      # 候选 C：黑帽 + 水平闭合
    "roller_texture_score": True, # Sobel-X 纹理打分项
    "deskew": True,               # 仿射旋转摆正
    "roller_hcrop": True,         # 列 p20 白间隙水平精裁
    "roller_vcrop": True,         # 黑帽滑窗垂直精裁
    # 第 3~5 步
    "ptr_lab_fusion": True,       # HSV ∩ Lab-a ∪ 强 Lab-a 联合（关闭 → 仅 HSV）
    "ptr_geom_filter": True,      # 长宽比 / 凸度几何滤波
    "ptr_dt_center": True,        # 距离变换圆心（关闭 → 轮廓矩质心）
    "ptr_tip_cluster": True,      # 最远点簇针尖（关闭 → 单个最远点）
    "ptr_carry": True,            # 级联进位校正（关闭 → floor(raw)）
    # 第 6 步
    "digit_local_enhance": True,  # 字轮局部 CLAHE + 反锐化
    "digit_slot_stretch": True,   # 单槽分位数拉伸
    "digit_sobel": True,          # Sobel-X/Y 梯度特征融合（关闭 → 仅黑帽亮度）
    "digit_discrim": True,        # Top-3 判别差异区精比对
    "digit_multi_font": True,     # 多字体模板（关闭 → 仅 Arial）
    "digit_fixed_canvas": True,   # 固定宽度画布居中模板（关闭 → 紧贴字形裁剪）
}
ABLATION: Dict[str, bool] = dict(ABLATION_DEFAULTS)


def _on(key: str) -> bool:
    return ABLATION.get(key, True)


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
    carry_residual: float = 0.0  # 级联进位残差（格，越小越准，>0.35 接近翻车边界）
    tip_ratio: float = 0.0       # 针尖突出比 = 针长 / 圆盘半径（真实水滴指针通常 >= 1.5）
    confidence_level: str = "HIGH"  # "HIGH" / "MEDIUM" / "LOW"


@dataclass
class DigitResult:
    """字轮中单个数字的识别结果"""
    index: int                   # 第几位（从左到右 0~4）
    digit: int                   # 识别出的数字 (0~9)
    score: float                 # 融合多特征 + 判别区精比对后的最终得分 (-1 ~ 1)
    second_digit: int            # 次优候选数字
    second_score: float          # 次优候选得分
    margin: float = 0.0          # Top-1 与 Top-2 分差（越大越稳）
    raw_score: float = 0.0       # 阶段 1 多特征基础得分（黑帽 + Sobel-X + Sobel-Y）
    discrim_bonus: float = 0.0   # 阶段 2 Top-3 判别差异区加权修正值
    confidence_level: str = "HIGH"  # "HIGH" / "MEDIUM" / "LOW"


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
    confidence_level: str = "HIGH"  # 整表综合可信度："HIGH" / "MEDIUM" / "LOW"
    needs_review: bool = False   # 是否触发低置信度人工复核告警
    warnings: List[str] = None   # 风险提示列表

    def __post_init__(self) -> None:
        if self.warnings is None:
            self.warnings = []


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
# 第 0 步：分辨率归一化 & 自适应光照均衡（v2 核心鲁棒性增强）
# ==============================================================================

def resize_to_working_scale(img_bgr: np.ndarray, target_short: int = 480) -> np.ndarray:
    """
    将输入图像按等比例缩放到标准工作分辨率（默认短边 480 px），
    使形态学核尺寸与面积阈值对不同手机分辨率（如 4000×3000 或 380×510）完全自适应。
    """
    h, w = img_bgr.shape[:2]
    short = min(h, w)
    if not _on("resize") or abs(short - target_short) < 20:
        return img_bgr.copy()
    scale = target_short / float(short)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=interp)


def normalize_illumination(img_bgr: np.ndarray) -> np.ndarray:
    """
    在 Lab 颜色空间的亮度通道 (L) 上执行“自适应 Gamma 校正 + CLAHE 局部直方图均衡”：
      - 暗光图（中位亮度 < 105）：自动拉高暗部细节（如暗光下隐藏的蓝色外壳与红色指针）；
      - 过曝图（中位亮度 > 170）：适度压低高光、恢复反光区层次；
      - CLAHE 局部均衡：拉平局部阴影（如网格影）并增强雾气下的文字对比度；
      - 保留 a/b 色度通道不变，避免颜色偏移影响蓝壳与红针分割。
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    med = float(np.median(l_ch))

    if not _on("illum_gamma"):
        pass
    elif med < 105.0:
        gamma = float(np.clip(np.log(135.0 / 255.0) / np.log(max(med, 8.0) / 255.0), 0.35, 1.0))
        lut = np.array([np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
        l_ch = cv2.LUT(l_ch, lut)
    elif med > 170.0:
        gamma = float(np.clip(np.log(140.0 / 255.0) / np.log(min(med, 248.0) / 255.0), 1.0, 2.2))
        lut = np.array([np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
        l_ch = cv2.LUT(l_ch, lut)

    if not _on("illum_clahe"):
        if not _on("illum_gamma"):
            return img_bgr.copy()
        return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


# ==============================================================================
# 第 1 步：定位圆形表盘区域
# ==============================================================================

def detect_dial_region(img_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float], float, np.ndarray]:
    """
    定位水表圆形表盘区域（建议传入光照均衡后的图像）。
    原理（v2 升级）：
        1. 在 HSV 空间提取蓝色外壳，使用与图像短边成比例的闭/开运算核修整轮廓。
        2. 用“外壳凸包 - 蓝色外壳”挖出表盘空洞。
        3. 用“欧氏距离变换”求表盘的最大内切圆心与内切半径，避免外壳局部反光缺口把圆心拉偏。
    返回：
        dial_cnt   : 表盘轮廓
        (dcx, dcy) : 表盘最大内切圆中心坐标
        dr         : 表盘最大内切圆半径
        blue_mask  : 蓝色外壳掩膜（用于过程可视化）
    """
    h, w = img_bgr.shape[:2]
    short = min(h, w)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. 提取蓝色外壳（放宽暗部 V 阈值至 45，提升暗光鲁棒性）
    blue_mask = cv2.inRange(hsv, (85, 55, 45), (125, 255, 255))

    # 动态比例核尺寸：闭运算填补反光孔洞
    k_close = max(7, int(round(short * 0.035)) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel_close)

    cnts, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cnt_blue = max(cnts, key=cv2.contourArea)
        # 2. 求凸包并减去蓝色区域，得到中间表盘孔洞
        hull = cv2.convexHull(cnt_blue)
        hull_mask = np.zeros_like(blue_mask)
        cv2.drawContours(hull_mask, [hull], -1, 255, -1)

        inner = cv2.subtract(hull_mask, blue_mask)
        # 开运算去掉边缘细缝与毛刺
        k_open = max(9, int(round(short * 0.048)) | 1)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        inner = cv2.morphologyEx(inner, cv2.MORPH_OPEN, kernel_open)

        icnts, _ = cv2.findContours(inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if icnts:
            dial_cnt = max(icnts, key=cv2.contourArea)
            if cv2.contourArea(dial_cnt) > 0.10 * h * w:
                if not _on("dial_dt_incircle"):
                    (ecx, ecy), er = cv2.minEnclosingCircle(dial_cnt)
                    return dial_cnt, (float(ecx), float(ecy)), float(er), blue_mask
                # 3. 距离变换求最大内切圆：对表壳局部反光豁口/耳翼免疫
                dial_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(dial_mask, [dial_cnt], -1, 255, -1)
                dt = cv2.distanceTransform(dial_mask, cv2.DIST_L2, 5)
                dr = float(dt.max())
                py, px = np.where(dt >= dr * 0.96)
                dcx = float(np.mean(px))
                dcy = float(np.mean(py))
                return dial_cnt, (dcx, dcy), dr, blue_mask

    # 兜底方案：非蓝色外壳水表时使用霍夫圆检测或默认中心圆
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (9, 9), 2),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=short // 2,
        param1=100,
        param2=50,
        minRadius=int(short * 0.30),
        maxRadius=int(short * 0.55),
    )
    if circles is not None:
        cx, cy, r = circles[0][0]
    else:
        cx, cy, r = w / 2.0, h / 2.0, short * 0.42

    fallback_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(fallback_mask, (int(cx), int(cy)), int(r), 255, -1)
    fcnts, _ = cv2.findContours(fallback_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return fcnts[0], (float(cx), float(cy)), float(r), blue_mask


# ==============================================================================
# 第 2 步：定位字轮框并计算倾角，对整张表盘做旋转矫正
# ==============================================================================

def detect_roller_box_and_deskew(
    orig_bgr: np.ndarray,
    enh_bgr: np.ndarray,
    dial_cnt: np.ndarray,
    dial_center: Tuple[float, float],
    dial_radius: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int], float]:
    """
    在表盘内切圆上半区定位 5 位字轮窗口，测出倾斜角度并对原图和增强图同步做仿射摆正。
    v2 核心改进：
        1. 用内切圆掩膜（0.84 * r）严格屏蔽外圈黑色金属环，并用表盘白底亮度填充掩膜外区域，
           彻底消除暗光/阴影下外圈黑环与字轮框粘连的问题。
        2. 融合三种互补候选提取方案，统一打分选优：
           - 掩膜内 Otsu（正常光照、暗光、起雾最稳）
           - 局部高斯自适应阈值（强反光下字轮发白时最稳）
           - 黑帽运算 + 水平闭合（斜向网格阴影/污渍覆盖时直接聚合 5 位数字笔画）
        3. 摆正后执行“纯白列间隙裁切”（自动切除左侧 'H' 或右侧 'm³'）与“垂直黑帽能量精裁”
           （自动切除上方 'Qs=4.0m³/h' 文字行），确保字轮框紧贴 5 个滚轮。
    返回：
        deskewed_orig      : 摆正后的自然彩色图像（用于最终标注展示）
        deskewed_enh       : 摆正后的光照均衡图像（用于后续指针与字轮识别）
        deskewed_dial_mask : 摆正后的干净表盘内圆掩膜（已避开金属圈反光）
        roller_bbox        : 精裁后水平对齐的字轮矩形坐标 (x, y, w, h)
        tilt_angle         : 检出的倾斜角度（度）
    """
    h, w = enh_bgr.shape[:2]
    dcx, dcy = dial_center
    gray = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2GRAY)

    # 1. 生成干净的内切圆掩膜，完全避开外圈深色金属环与底部反光弧
    inner_circle = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(inner_circle, (int(round(dcx)), int(round(dcy))), int(round(dial_radius * 0.84)), 255, -1)

    x0 = max(0, int(round(dcx - dial_radius * 0.78)))
    x1 = min(w, int(round(dcx + dial_radius * 0.78)))
    y0 = max(0, int(round(dcy - dial_radius * 0.72)))
    y1 = min(h, int(round(dcy - dial_radius * 0.04)))
    roi = gray[y0:y1, x0:x1]
    roi_mask = inner_circle[y0:y1, x0:x1]
    if not _on("roller_inner_mask"):
        roi_mask = np.full_like(roi_mask, 255)
    rh_roi, rw_roi = roi.shape

    # 用表盘内部偏亮背景色填充掩膜外像素，防止圆边界产生伪暗块
    valid_vals = roi[roi_mask > 0]
    fill_val = int(np.percentile(valid_vals, 75)) if len(valid_vals) > 0 else 200
    roi_clean = roi.copy()
    roi_clean[roi_mask == 0] = fill_val
    blur = cv2.GaussianBlur(roi_clean, (5, 5), 0)

    # 2. 生成三种互补候选掩膜
    # 方案 A：仅基于表盘内部有效像素计算 Otsu 阈值（不受外圈黑环拉低阈值）
    otsu_t, _ = cv2.threshold(valid_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_otsu = ((blur < otsu_t) & (roi_mask > 0)).astype(np.uint8) * 255
    m_otsu = cv2.morphologyEx(m_otsu, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m_otsu = cv2.morphologyEx(m_otsu, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    # 方案 B：局部高斯自适应阈值（强反光导致字轮底色发白时仍能提炼外框与笔画）
    blk = max(21, int(round(dial_radius * 0.35)) | 1)
    m_adapt = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 10)
    m_adapt = cv2.bitwise_and(m_adapt, roi_mask)
    m_adapt = cv2.morphologyEx(m_adapt, cv2.MORPH_CLOSE, np.ones((7, 9), np.uint8))
    m_adapt = cv2.morphologyEx(m_adapt, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    # 方案 C：黑帽提取细暗笔画 + 水平闭运算聚合 5 位数字（免疫大面积斜向阴影）
    k_bh = max(13, int(round(dial_radius * 0.14)) | 1)
    bh = cv2.morphologyEx(roi_clean, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bh, k_bh)))
    bh[roi_mask == 0] = 0
    bh_thr = max(18.0, float(np.percentile(bh[roi_mask > 0], 82))) if len(valid_vals) > 0 else 25.0
    m_bh_raw = (bh >= bh_thr).astype(np.uint8) * 255
    kw_bh1 = max(13, int(round(dial_radius * 0.085)) | 1)
    kw_bh2 = max(17, int(round(dial_radius * 0.105)) | 1)
    m_bh1 = cv2.morphologyEx(cv2.morphologyEx(m_bh_raw, cv2.MORPH_CLOSE, np.ones((5, kw_bh1), np.uint8)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    m_bh2 = cv2.morphologyEx(cv2.morphologyEx(m_bh_raw, cv2.MORPH_CLOSE, np.ones((5, kw_bh2), np.uint8)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    cand_masks = [("otsu", m_otsu), ("adapt", m_adapt), ("bh1", m_bh1), ("bh2", m_bh2)]
    cand_masks = [
        (n, m) for n, m in cand_masks
        if (n == "otsu" and _on("roller_otsu"))
        or (n == "adapt" and _on("roller_adapt"))
        or (n.startswith("bh") and _on("roller_blackhat"))
    ]

    # 3. 几何先验 + 内部垂直笔画纹理（Sobel-X）联合打分选出最佳字轮框
    best_rect = None
    best_score = -1.0
    for mname, mask in cand_masks:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < (dial_radius ** 2) * 0.04 or area > (dial_radius ** 2) * 0.45:
                continue
            (rx, ry), (rw, rh), rangle = cv2.minAreaRect(c)
            if rw < rh:
                rw, rh = rh, rw
                rangle += 90.0
            if rangle > 45.0:
                rangle -= 90.0
            elif rangle < -45.0:
                rangle += 90.0
            if abs(rangle) > 25.0:
                continue

            aspect = rw / (rh + 1e-6)
            fill_ratio = area / (rw * rh + 1e-6)
            w_ratio = rw / dial_radius
            h_ratio = rh / dial_radius
            cx_global = rx + x0
            cy_global = ry + y0
            cx_err = abs(cx_global - dcx) / dial_radius
            cy_rel = (dcy - cy_global) / dial_radius

            min_fill = 0.52 if mname.startswith("bh") else 0.58
            if not (
                2.2 <= aspect <= 5.2
                and fill_ratio >= min_fill
                and 0.55 <= w_ratio <= 1.25
                and 0.14 <= h_ratio <= 0.40
                and cx_err <= 0.25
                and 0.18 <= cy_rel <= 0.62
            ):
                continue

            aspect_score = math.exp(-((aspect - 3.4) / 1.2) ** 2)
            center_score = math.exp(-(cx_err / 0.18) ** 2)
            bx0 = max(0, int(rx - rw * 0.45))
            bx1 = min(rw_roi, int(rx + rw * 0.45))
            by0 = max(0, int(ry - rh * 0.35))
            by1 = min(rh_roi, int(ry + rh * 0.35))
            patch = roi_clean[by0:by1, bx0:bx1]
            if patch.size == 0:
                continue
            gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
            tex = float(np.mean(np.abs(gx)))
            tex_term = (0.5 + min(tex, 60.0) / 40.0) if _on("roller_texture_score") else 1.0

            score = fill_ratio * aspect_score * center_score * tex_term * math.sqrt(area)
            if score > best_score:
                best_score = score
                best_rect = ((cx_global, cy_global), (rw, rh), rangle)

    if best_rect is None:
        raise RuntimeError("未能在表盘上半区检测到字轮矩形窗口，请检查图片是否清晰或表盘是否完整。")

    (rcx, rcy), (rw, rh), tilt_angle = best_rect
    if not _on("deskew"):
        tilt_angle = 0.0

    # 4. 围绕表盘中心做仿射旋转，把原图、增强图与内圆掩膜同步摆正
    rot_mat = cv2.getRotationMatrix2D((dcx, dcy), tilt_angle, 1.0)
    deskewed_orig = cv2.warpAffine(orig_bgr, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    deskewed_enh = cv2.warpAffine(enh_bgr, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    deskewed_dial_mask = cv2.warpAffine(inner_circle, rot_mat, (w, h), flags=cv2.INTER_NEAREST)

    new_rc = rot_mat @ np.array([rcx, rcy, 1.0])
    bx = max(0, int(round(new_rc[0] - rw / 2.0)))
    by = max(0, int(round(new_rc[1] - rh / 2.0)))
    bw = min(w - bx, int(round(rw)))
    bh = min(h - by, int(round(rh)))

    # 5a. 水平精裁：利用列 20% 分位数识别字轮外侧的纯白表盘间隙，切除误粘连的左侧 'H' 或右侧 'm³'
    # （字轮框内部即使强反光也有深色上下边框，因此列 p20 仍较低，不会被误切）
    crop_enh_g = cv2.cvtColor(deskewed_enh[by:by + bh, bx:bx + bw], cv2.COLOR_BGR2GRAY)
    col_p20 = np.percentile(crop_enh_g, 20, axis=0)
    dial_white = float(np.percentile(valid_vals, 78)) if len(valid_vals) > 0 else 200.0
    bright_cols = col_p20 >= dial_white * 0.82

    left_cut = 0
    for c_idx in range(min(int(bw * 0.25), bw - 1), -1, -1):
        if bright_cols[c_idx]:
            left_cut = c_idx + 1
            break
    right_cut = bw
    for c_idx in range(max(int(bw * 0.75), 0), bw):
        if bright_cols[c_idx]:
            right_cut = c_idx
            break
    if _on("roller_hcrop") and right_cut - left_cut >= int(bw * 0.65):
        bx += left_cut
        bw = right_cut - left_cut

    # 5b. 垂直精裁：若框高明显偏高（如包含上方 'Qs=4.0m³/h'），滑窗锁定黑帽数字能量最密集的水平带
    expected_h = bw / 3.45
    if _on("roller_vcrop") and bh > expected_h * 1.25:
        crop_g = cv2.cvtColor(deskewed_enh[by:by + bh, bx:bx + bw], cv2.COLOR_BGR2GRAY)
        kb = max(9, int(round(expected_h * 0.35)) | 1)
        cbh = cv2.morphologyEx(crop_g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb)))
        row_energy = cbh[:, int(bw * 0.08):int(bw * 0.92)].mean(axis=1)
        win_h = min(bh, int(round(expected_h * 1.10)))
        csum = np.cumsum(np.insert(row_energy, 0, 0.0))
        win_scores = csum[win_h:] - csum[:-win_h]
        best_dy = int(np.argmax(win_scores))
        by += best_dy
        bh = win_h

    return deskewed_orig, deskewed_enh, deskewed_dial_mask, (bx, by, bw, bh), float(tilt_angle)


# ==============================================================================
# 第 3 & 4 & 5 步：提取 4 个红色指针、计算角度、级联进位校正
# ==============================================================================

def detect_and_read_pointers(
    deskewed_enh: np.ndarray,
    dial_mask: np.ndarray,
    roller_bbox: Tuple[int, int, int, int],
    dial_radius: float,
) -> Tuple[List[PointerResult], np.ndarray]:
    """
    在摆正并光照均衡后的表盘图像中识别 4 个红色指针的读数。
    v2 核心改进：
        1. 使用 (HSV红 ∩ 宽松Lab-a) ∪ 强Lab-a 联合判据，既能保住暗光红针，又能抑制强反光产生的暖色杂斑。
        2. 排除字轮框及其上方区域，并对候选轮廓增加“相对面积 + 长宽比 + 凸度(solidity)”几何滤波，
           彻底剔除金属圈边缘细长反光弧。
        3. 距离变换求亚像素圆心 + 最远轮廓点簇求针尖 + 级联进位校正。
    """
    hsv = cv2.cvtColor(deskewed_enh, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(deskewed_enh, cv2.COLOR_BGR2LAB)

    # 1. HSV 两段红色 + Lab a 通道联合分割（抑制暖色反光杂斑）
    red_low = cv2.inRange(hsv, (0, 50, 35), (14, 255, 255))
    red_high = cv2.inRange(hsv, (166, 50, 35), (180, 255, 255))
    red_hsv = cv2.bitwise_or(red_low, red_high)

    a_channel = lab[:, :, 1]
    if _on("ptr_lab_fusion"):
        red_combined = cv2.bitwise_or(
            cv2.bitwise_and(red_hsv, cv2.inRange(a_channel, 136, 255)),
            cv2.inRange(a_channel, 152, 255),
        )
    else:
        red_combined = red_hsv
    red_mask = cv2.bitwise_and(red_combined, dial_mask)

    # 排除字轮框及字轮以上区域（4 个红色小数指针均位于字轮下方）
    _, ry, _, rh = roller_bbox
    red_mask[:ry + rh + 4, :] = 0

    # 形态学去噪：先开运算去小红点，再闭运算补齐指针表面小高光
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    cnts, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(80.0, (dial_radius ** 2) * 0.005)
    valid_cnts = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        _, _, bw, bh = cv2.boundingRect(c)
        aspect = max(bw, bh) / (min(bw, bh) + 1e-6)
        solidity = area / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
        if _on("ptr_geom_filter") and (aspect > 2.6 or solidity < 0.50):
            continue
        valid_cnts.append(c)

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

        # 3a. 欧氏距离变换求亚像素圆心
        dt = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
        max_dist = float(dt.max())
        peak_y, peak_x = np.where(dt >= max_dist * 0.95)
        weights = dt[peak_y, peak_x]
        cx = x - pad + float(np.sum(peak_x * weights) / np.sum(weights))
        cy = y - pad + float(np.sum(peak_y * weights) / np.sum(weights))
        if not _on("ptr_dt_center"):
            mom = cv2.moments(cnt)
            if mom["m00"] > 1e-6:
                cx, cy = mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]

        # 3b. 最远轮廓点簇平均求针尖
        pts = cnt.reshape(-1, 2).astype(np.float64)
        dists = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
        top_k = max(3, min(7, len(pts) // 15)) if _on("ptr_tip_cluster") else 1
        far_pts = pts[np.argsort(dists)[-top_k:]]
        tx, ty = float(far_pts[:, 0].mean()), float(far_pts[:, 1].mean())

        # 3c. 相对 12 点钟方向 (0, -1) 的顺时针夹角与针尖突出比
        vx, vy = tx - cx, ty - cy
        tip_len = math.hypot(vx, vy)
        tip_ratio = tip_len / (max_dist + 1e-6)
        angle_deg = math.degrees(math.atan2(vx, -vy)) % 360.0
        raw_val = angle_deg / 36.0

        raw_pointers.append(
            PointerResult(
                scale_name=scale_name,
                scale_value=scale_val,
                center=(cx, cy),
                tip=(tx, ty),
                hub_radius=max_dist,
                angle_deg=angle_deg,
                raw_value=raw_val,
                digit=0,
                bbox=(x, y, bw, bh),
                tip_ratio=round(tip_ratio, 3),
            )
        )

    # 4. 级联进位校正 + 残差可信度评估（从最低位 ×0.0001 向最高位 ×0.1 逐级校正）
    f_low = 0.0
    for idx in range(len(raw_pointers) - 1, -1, -1):
        p = raw_pointers[idx]
        if not _on("ptr_carry"):
            # 消融：不做级联进位校正，直接按指针所在扇区向下取整
            p.digit = int(math.floor(p.raw_value)) % 10
            residual = abs(p.raw_value - round(p.raw_value))
            p.carry_residual = round(residual, 3)
            p.confidence_level = "LOW" if (residual > 0.38 or p.tip_ratio < 1.35) else (
                "MEDIUM" if (residual > 0.28 or p.tip_ratio < 1.50) else "HIGH")
            continue
        corrected_digit = int(round(p.raw_value - f_low)) % 10
        p.digit = corrected_digit
        # 计算实测连续值与理论位置 (digit + f_low) 的环形残差（范围 0 ~ 0.5 格）
        expected = (corrected_digit + f_low) % 10.0
        diff = abs(p.raw_value - expected) % 10.0
        residual = min(diff, 10.0 - diff)
        p.carry_residual = round(residual, 3)

        if residual > 0.38 or p.tip_ratio < 1.35:
            p.confidence_level = "LOW"
        elif residual > 0.28 or p.tip_ratio < 1.50:
            p.confidence_level = "MEDIUM"
        else:
            p.confidence_level = "HIGH"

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
    if not _on("digit_multi_font"):
        font_paths = font_paths[:1]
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
                    if _on("digit_fixed_canvas"):
                        tpl = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
                        ox = (canvas_w - tw) // 2
                        oy = (canvas_h - th) // 2
                        tpl[oy:oy + th, ox:ox + tw] = resized
                    else:
                        # 消融：模板紧贴字形，不放入统一宽度画布（"1" 会变成极窄模板）
                        tpl = np.zeros((canvas_h, tw + 2), dtype=np.uint8)
                        oy = (canvas_h - th) // 2
                        tpl[oy:oy + th, 1:1 + tw] = resized
                    # 轻微高斯模糊，让模板对实际拍摄的轻微虚焦与笔画粗细差异更宽容
                    tpl = cv2.GaussianBlur(tpl, (3, 3), 0).astype(np.float32)
                    templates[d].append(tpl)

    if not templates[0]:
        raise RuntimeError("未能加载任何系统字体来生成数字模板，请检查 C:\\Windows\\Fonts 目录。")
    return templates


def _classify_digit_confidence(score: float, margin: float) -> str:
    """根据综合相似度与 Top-1/Top-2 分差评定单个数字的置信等级"""
    if score >= 0.65 and margin >= 0.12:
        return "HIGH"
    if score >= 0.52 and margin >= 0.05:
        return "MEDIUM"
    return "LOW"


def recognize_roller_digits(
    deskewed_enh: np.ndarray,
    roller_bbox: Tuple[int, int, int, int],
    num_digits: int = 5,
) -> Tuple[List[DigitResult], np.ndarray, np.ndarray]:
    """
    识别字轮窗口中的 5 位整数数字（多特征融合 + Top-3 判别差异区精比对 + 置信度评级）。
    核心升级：
        1. 局部 CLAHE + 反锐化掩膜（Unsharp Mask）+ 黑帽运算提取暗色数字笔画。
        2. 单槽独立分位数对比度拉伸（避免边角阴影压低第 1 位亮度）。
        3. 阶段 1（多特征对齐匹配）：同时融合“黑帽亮度 (0.55) + 水平有符号梯度 Sobel-X (0.25)
           + 垂直有符号梯度 Sobel-Y (0.20)”三张相关系数图，在相同位置取峰值，提升抗模糊与轮廓结构感。
        4. 阶段 2（Top-3 判别区精比对）：针对易混数字对（如 0 vs 3、3 vs 8、6 vs 9），
           计算候选模板间的绝对差异权重图 W = |T_a - T_b|，聚焦在双方真正不同的局部笔画/缺口上
           做加权 L1 对比，显著拉大正确数字与干扰数字的分差（平均分差提升 ~60%）。
    """
    rx, ry, rw, rh = roller_bbox
    roller_crop = deskewed_enh[ry:ry + rh, rx:rx + rw].copy()
    gray = cv2.cvtColor(roller_crop, cv2.COLOR_BGR2GRAY)

    # 1. 局部 CLAHE + 轻度反锐化，让起雾/反光中的暗色数字边缘更清晰
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 2))
    g_eq = clahe.apply(gray)
    g_blur = cv2.GaussianBlur(g_eq, (0, 0), 1.2)
    g_sharp = cv2.addWeighted(g_eq, 1.5, g_blur, -0.5, 0)
    if not _on("digit_local_enhance"):
        g_sharp = gray

    # 2. 裁掉外围凹槽暗边框
    y0, y1 = int(round(rh * 0.16)), int(round(rh * 0.92))
    x0, x1 = int(round(rw * 0.05)), int(round(rw * 0.95))
    inner = g_sharp[y0:y1, x0:x1]
    ih, iw = inner.shape

    # 3. 黑帽运算 + 整框鲁棒动态拉伸
    ksize = max(7, int(round(ih * 0.30)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blackhat = cv2.morphologyEx(inner, cv2.MORPH_BLACKHAT, kernel)
    p99 = float(np.percentile(blackhat, 99.5))
    bh_float = np.clip(blackhat.astype(np.float32) * (255.0 / max(p99, 20.0)), 0, 255)

    # 4. 动态生成 0~9 多字体模板，并预计算有符号 Sobel-X / Sobel-Y 梯度特征
    slot_w = iw / float(num_digits)
    canvas_w = max(12, int(round(slot_w * 0.78)))
    canvas_h = max(16, int(round(ih * 0.76)))
    target_heights = [max(10, int(round(ih * r))) for r in (0.48, 0.56, 0.64)]
    templates = _build_digit_templates(canvas_w, canvas_h, target_heights)
    tpl_features: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        d: [
            (
                tpl,
                cv2.Sobel(tpl, cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(tpl, cv2.CV_32F, 0, 1, ksize=3),
            )
            for tpl in templates[d]
        ]
        for d in range(10)
    }

    # 多特征融合权重与判别区修正系数
    w_int, w_gx, w_gy = 0.55, 0.25, 0.20
    if not _on("digit_sobel"):
        w_int, w_gx, w_gy = 1.0, 0.0, 0.0
    w_discrim = 0.35 if _on("digit_discrim") else 0.0

    # 5. 逐个字槽执行“阶段 1 多特征匹配 + 阶段 2 Top-3 判别差异区精比对”
    digit_results: List[DigitResult] = []
    for i in range(num_digits):
        sx0 = max(0, int(round(i * slot_w)) - 2)
        sx1 = min(iw, int(round((i + 1) * slot_w)) + 2)

        # 单槽独立分位数拉伸，缓解边缘暗槽对比度偏低的问题
        slot_i = bh_float[:, sx0:sx1].copy()
        sp98 = float(np.percentile(slot_i, 98.5))
        if _on("digit_slot_stretch"):
            slot_i = np.clip(slot_i * (255.0 / max(sp98, 30.0)), 0, 255)
        slot_gx = cv2.Sobel(slot_i, cv2.CV_32F, 1, 0, ksize=3)
        slot_gy = cv2.Sobel(slot_i, cv2.CV_32F, 0, 1, ksize=3)

        # 阶段 1：0~9 全局多特征同步滑动匹配
        stage1_best: Dict[int, Tuple[float, np.ndarray, Tuple[int, int]]] = {}
        for d in range(10):
            best_s = -1.0
            best_tpl = tpl_features[d][0][0]
            best_loc = (0, 0)
            for tpl_i, tpl_gx, tpl_gy in tpl_features[d]:
                if tpl_i.shape[0] > slot_i.shape[0] or tpl_i.shape[1] > slot_i.shape[1]:
                    continue
                corr_map = (
                    w_int * cv2.matchTemplate(slot_i, tpl_i, cv2.TM_CCOEFF_NORMED)
                    + w_gx * cv2.matchTemplate(slot_gx, tpl_gx, cv2.TM_CCOEFF_NORMED)
                    + w_gy * cv2.matchTemplate(slot_gy, tpl_gy, cv2.TM_CCOEFF_NORMED)
                )
                _, max_val, _, max_loc = cv2.minMaxLoc(corr_map)
                if max_val > best_s:
                    best_s = float(max_val)
                    best_tpl = tpl_i
                    best_loc = max_loc
            stage1_best[d] = (best_s, best_tpl, best_loc)

        ranked_s1 = sorted(stage1_best.items(), key=lambda kv: kv[1][0], reverse=True)

        # 阶段 2：对 Top-3 候选做“判别差异区”两两加权比对，专门拉大 0/3、3/8、6/9 等易混字分差
        top3 = ranked_s1[:3]
        refined: List[Tuple[int, float, float, float]] = []
        for idx_a, (da, (sa, ta, (xa, ya))) in enumerate(top3):
            pa_n = slot_i[ya:ya + ta.shape[0], xa:xa + ta.shape[1]] / 255.0
            ta_n = ta / 255.0
            pair_deltas: List[float] = []
            for idx_b, (db, (_, tb, (xb, yb))) in enumerate(top3):
                if idx_a == idx_b or ta.shape != tb.shape:
                    continue
                pb_n = slot_i[yb:yb + tb.shape[0], xb:xb + tb.shape[1]] / 255.0
                tb_n = tb / 255.0
                # 差异权重图 W = |T_a - T_b|，把注意力完全集中在两字不同的关键笔画/空洞上
                diff_w = np.abs(ta_n - tb_n)
                w_sum = float(diff_w.sum()) + 1e-6
                err_a = float((diff_w * np.abs(pa_n - ta_n)).sum() / w_sum)
                err_b = float((diff_w * np.abs(pb_n - tb_n)).sum() / w_sum)
                pair_deltas.append(err_b - err_a)
            disc_bonus = float(np.mean(pair_deltas)) if pair_deltas else 0.0
            final_s = float(np.clip(sa + w_discrim * disc_bonus, -1.0, 1.0))
            refined.append((da, final_s, sa, disc_bonus))

        refined.sort(key=lambda item: item[1], reverse=True)
        d1, s1, raw1, bonus1 = refined[0]
        d2, s2, _, _ = refined[1]
        margin = s1 - s2
        conf_level = _classify_digit_confidence(s1, margin)

        digit_results.append(
            DigitResult(
                index=i,
                digit=d1,
                score=round(s1, 4),
                second_digit=d2,
                second_score=round(s2, 4),
                margin=round(margin, 4),
                raw_score=round(raw1, 4),
                discrim_bonus=round(bonus1, 4),
                confidence_level=conf_level,
            )
        )

    return digit_results, roller_crop, bh_float.astype(np.uint8)


def evaluate_meter_confidence(
    pointers: List[PointerResult],
    roller_digits: List[DigitResult],
) -> Tuple[str, bool, List[str]]:
    """
    综合全部 4 个指针与 5 位字轮数字的置信度，输出整表可信等级、复核标志与具体告警原因。
    """
    warnings: List[str] = []
    rank_map = {"HIGH": 2, "MEDIUM": 1, "LOW": 0}
    worst = 2

    for p in pointers:
        worst = min(worst, rank_map[p.confidence_level])
        if p.confidence_level == "LOW":
            warnings.append(
                f"指针 {p.scale_name} 可信度低（进位残差={p.carry_residual:.2f}格，针长比={p.tip_ratio:.2f}）"
            )
        elif p.confidence_level == "MEDIUM":
            warnings.append(
                f"指针 {p.scale_name} 存在轻微角度偏差（进位残差={p.carry_residual:.2f}格）"
            )

    for d in roller_digits:
        worst = min(worst, rank_map[d.confidence_level])
        if d.confidence_level == "LOW":
            warnings.append(
                f"第 {d.index + 1} 位字轮置信度低（{d.digit} vs {d.second_digit}，"
                f"得分={d.score:.2f}，分差={d.margin:.2f}，建议人工复核）"
            )
        elif d.confidence_level == "MEDIUM":
            warnings.append(
                f"第 {d.index + 1} 位字轮存在轻度模糊/干扰（{d.digit} vs {d.second_digit}，"
                f"得分={d.score:.2f}，分差={d.margin:.2f}）"
            )

    level = {2: "HIGH", 1: "MEDIUM", 0: "LOW"}[worst]
    needs_review = (level == "LOW")
    return level, needs_review, warnings


# ==============================================================================
# 第 7 步：生成直观的最终标注图 & 6 步过程拆解图
# ==============================================================================

def render_visualizations(
    orig_bgr: np.ndarray,
    blue_mask: np.ndarray,
    dial_cnt: np.ndarray,
    deskewed_bgr: np.ndarray,
    deskewed_enh: np.ndarray,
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

    # 在顶部加上醒目的结果横幅（附带可信度状态徽章）
    banner_h = 92
    banner = np.full((banner_h, vis.shape[1], 3), (32, 36, 44), dtype=np.uint8)
    badge_cfg = {
        "HIGH":   ("可信度：高",  (255, 255, 255), (25, 135, 65)),
        "MEDIUM": ("可信度：中",  (25, 25, 25),    (50, 195, 245)),
        "LOW":    ("需人工复核",  (255, 255, 255), (45, 45, 210)),
    }
    badge_txt, badge_fg, badge_bg = badge_cfg.get(result.confidence_level, badge_cfg["HIGH"])
    title_color = (100, 255, 160) if result.confidence_level != "LOW" else (90, 140, 255)
    banner = draw_cn_text(
        banner,
        f"水表总读数：{result.total_tons:.4f} 吨 (m³)",
        (14, 10),
        font_size=21,
        color_bgr=title_color,
    )
    badge_x = max(14, vis.shape[1] - 102)
    banner = draw_cn_text(
        banner,
        badge_txt,
        (badge_x, 12),
        font_size=14,
        color_bgr=badge_fg,
        bg_bgr=badge_bg,
        pad=4,
    )
    pointer_summary = "  ".join(f"{p.scale_name}={p.digit}" for p in result.pointers)
    banner = draw_cn_text(
        banner,
        f"整数={result.integer_value}  |  指针：{pointer_summary}",
        (14, 52),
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

    # 面板 2：光照均衡 + 旋转摆正后的表盘
    p2 = deskewed_enh.copy()
    cv2.rectangle(p2, (rx, ry), (rx + rw, ry + rh), (0, 255, 255), 2)
    t2 = fit_tile(p2, f"2. 光照均衡与旋转矫正（{result.tilt_angle_deg:+.2f}°）")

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
    margin_line = "  ".join(f"+{d.margin:.2f}" for d in result.roller_digits)
    p5 = draw_cn_text(p5, "▲ 黑帽+梯度+判别区精比对（5 槽）", (8, 244), font_size=13, color_bgr=(200, 220, 255))
    score_color = (100, 255, 160) if result.confidence_level == "HIGH" else ((80, 220, 255) if result.confidence_level == "MEDIUM" else (90, 120, 255))
    p5 = draw_cn_text(p5, f"得分：{score_line}", (8, 268), font_size=13, color_bgr=score_color)
    p5 = draw_cn_text(p5, f"分差：{margin_line}", (8, 292), font_size=13, color_bgr=(220, 225, 235))
    t5 = fit_tile(p5, "5. 字轮多特征匹配与分差评估")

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
    raw_bgr = load_image(image_path)

    # 第 0 步：分辨率归一化 + 自适应光照均衡（CLAHE + Gamma）
    orig_bgr = resize_to_working_scale(raw_bgr, target_short=480)
    enh_bgr = normalize_illumination(orig_bgr)

    # 第 1 步：表盘定位（基于光照均衡图 + 最大内切圆）
    dial_cnt, dial_center, dial_radius, blue_mask = detect_dial_region(enh_bgr)

    # 第 2 步：字轮框多方案定位、边界精裁 & 倾斜矫正
    deskewed_orig, deskewed_enh, dial_mask, roller_bbox, tilt_angle = detect_roller_box_and_deskew(
        orig_bgr, enh_bgr, dial_cnt, dial_center, dial_radius
    )

    # 第 3~5 步：识别 4 个红色指针（HSV+Lab + 几何滤波 + 距离变换 + 级联校正）
    pointers, red_mask = detect_and_read_pointers(deskewed_enh, dial_mask, roller_bbox, dial_radius)

    # 第 6 步：识别上方 5 位字轮整数（局部 CLAHE + 锐化 + 黑帽 + 模板匹配）
    roller_digits, roller_crop, blackhat_img = recognize_roller_digits(deskewed_enh, roller_bbox)

    # 第 7 步：合成总吨数（整数 + 小数）与整表置信度风控评估
    integer_str = "".join(str(d.digit) for d in roller_digits)
    integer_value = int(integer_str)
    decimal_value = round(sum(p.digit * p.scale_value for p in pointers), 4)
    total_tons = round(integer_value + decimal_value, 4)
    conf_level, needs_review, warnings = evaluate_meter_confidence(pointers, roller_digits)

    result = MeterReadingResult(
        image_path=str(image_path),
        tilt_angle_deg=round(tilt_angle, 2),
        pointers=pointers,
        roller_digits=roller_digits,
        integer_str=integer_str,
        integer_value=integer_value,
        decimal_value=decimal_value,
        total_tons=total_tons,
        confidence_level=conf_level,
        needs_review=needs_review,
        warnings=warnings,
    )

    out_dir = Path(output_dir)
    annotated_path, pipeline_path = render_visualizations(
        orig_bgr=orig_bgr,
        blue_mask=blue_mask,
        dial_cnt=dial_cnt,
        deskewed_bgr=deskewed_orig,
        deskewed_enh=deskewed_enh,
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
            f"连续值={p.raw_value:4.2f} | 校正后={p.digit} | "
            f"残差={p.carry_residual:.2f}格 | [{p.confidence_level}]"
        )
    print(f"  => 指针小数部分合计：{result.decimal_value:.4f} m³")
    print("-" * 56)
    print("【第二步：上方 5 位字轮整数识别结果】")
    for d in result.roller_digits:
        print(
            f"  第 {d.index + 1} 位 | 数字={d.digit}（得分 {d.score:.3f}，"
            f"次优={d.second_digit}:{d.second_score:.3f}，分差=+{d.margin:.3f}）| [{d.confidence_level}]"
        )
    print(f"  => 字轮整数部分：{result.integer_str}（{result.integer_value} m³）")
    print("-" * 56)
    review_tag = "⚠️ 需人工复核" if result.needs_review else "✅ 自动通过"
    print(f"【最终输出】水表显示吨数：{result.total_tons:.4f} 吨 (m³)  |  可信度：{result.confidence_level}（{review_tag}）")
    if result.warnings:
        for w_msg in result.warnings:
            print(f"  [风控提示] {w_msg}")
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
