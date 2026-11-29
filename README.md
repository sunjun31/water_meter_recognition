# 水表读数识别（传统 OpenCV 图像处理 v2.1）

基于传统 **OpenCV + NumPy + Pillow** 实现的机械水表自动读数识别项目，不依赖深度学习模型即可在**标准光照、暗光、强反光、起雾、污渍与阴影**五种场景下稳定完成表盘定位、倾斜矫正、指针角度测算、级联进位校正、字轮多特征匹配与置信度风控评估。

- **适用表型**：5 位机械字轮整数 + 4 个红色小数指针（`×0.1` / `×0.01` / `×0.001` / `×0.0001`）
- **核心入口**：[`water_meter_recognizer.py`](water_meter_recognizer.py)

---

## 识别效果展示

### 流水线动态演示

<p align="center">
  <img src="output/demo_pipeline.gif" alt="水表识别流水线动态演示" width="360" />
</p>

<p align="center">
  <a href="output/demo_pipeline.mp4">▶️ 查看完整高清演示视频（MP4，30fps）</a>
</p>

对标准测试图 `images/sample_meter.jpg`（真值 `01731.1800 m³`）的识别结果与 6 步处理过程：

| 最终标注结果 | 六步处理过程拆解 |
| :---: | :---: |
| ![最终标注结果](output/result_annotated.png) | ![六步处理过程拆解](output/pipeline_steps.png) |

### 四种复杂环境测试结果（v2 全部 100% 识别准确）

| A：暗光 / 低照度 | B：强光反光 / 过曝 |
| :---: | :---: |
| ![A 暗光](output/test_A_dark/result_annotated.png) | ![B 强反光](output/test_B_glare/result_annotated.png) |
| **C：表盖起雾 / 模糊** | **D：污渍 + 网格阴影** |
| ![C 起雾](output/test_C_fog/result_annotated.png) | ![D 污渍阴影](output/test_D_dirty/result_annotated.png) |

---

## v1 → v2.1 评测对比（真值均为 `01731.1800 m³`）

| 测试图 | 场景 | v1 结果 | v2.1 结果 | v2.1 字轮平均分差 | 整表可信度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `sample_meter.jpg` | 标准光照 | ✅ `1731.1800` | ✅ **`1731.1800`** | `+0.282` | 🟢 `HIGH` |
| `sample_meter_A_dark.jpg` | 暗光 / 低照度 | ❌ 字轮定位失败 | ✅ **`1731.1800`** | `+0.284` | 🟢 `HIGH` |
| `sample_meter_B_glare.jpg` | 强光反光 / 过曝 | ❌ 字轮定位失败 | ✅ **`1731.1800`** | `+0.263` | 🟢 `HIGH` |
| `sample_meter_C_fog.jpg` | 表盖起雾 / 模糊 | ⚠️ `31751.1800`（错 2 位） | ✅ **`1731.1800`** | `+0.203` | 🟡 `MEDIUM` |
| `sample_meter_D_dirty.jpg` | 污渍 + 网格阴影 | ❌ 字轮定位失败 | ✅ **`1731.1800`** | `+0.202` | 🟡 `MEDIUM` |

---

## 算法流程（v2.1 八步流水线）

| 步骤 | 核心函数 | 关键技术 |
| :---: | :--- | :--- |
| 0 | `resize_to_working_scale` / `normalize_illumination` | 统一短边 `480 px` 分辨率归一化 + Lab 亮度通道自适应 Gamma 校正与 CLAHE 局部直方图均衡 |
| 1 | `detect_dial_region` | HSV 蓝色外壳提取（动态比例核闭/开运算）→ 凸包差分挖表盘 → **距离变换求最大内切圆**（免疫强反光豁口） |
| 2 | `detect_roller_box_and_deskew` | 内切圆掩膜屏蔽外圈黑环 → 融合 **掩膜内 Otsu / 局部自适应阈值 / 黑帽水平闭合**三种候选 + Sobel-X 纹理打分 → 仿射摆正 + **列 `p20` 纯白间隙精裁（去 `H`/`m³`）与黑帽垂直滑窗精裁（去 `Qs=4.0m³/h`）** |
| 3 | `detect_and_read_pointers` | `(HSV红 ∩ 宽松Lab-a) ∪ 强Lab-a` 联合分割 + 面积/长宽比/凸度几何滤波剔除反光杂斑，从右到左匹配倍率 |
| 4 | `detect_and_read_pointers` | 欧氏距离变换求亚像素圆心 + 最远轮廓点簇求针尖 → `atan2` 计算顺时针角度与针尖突出比 |
| 5 | `detect_and_read_pointers` | 从低位 `×0.0001` 向高位 `×0.1` 执行**级联进位校正**，并计算每针进位残差评估可信度 |
| 6 | `_build_digit_templates` / `recognize_roller_digits` | 字轮局部 CLAHE + 反锐化掩膜 → 单槽黑帽拉伸 → **黑帽 + Sobel-X + Sobel-Y 三特征融合匹配** + **Top-3 判别差异区加权精比对**（显著拉大 `0/3`、`3/8` 等易混字分差） |
| 7 | `evaluate_meter_confidence` / `render_visualizations` | 汇总指针残差与字轮得分/分差输出整表可信等级（`HIGH`/`MEDIUM`/`LOW`）与复核告警，生成带可信度徽章的标注图、六步过程图与 `result.json` |

---

## 快速开始

### 1. 安装依赖

推荐使用 Python 3.10+ 虚拟环境：

```bash
pip install -r requirements.txt
```

依赖库：`opencv-python`、`numpy`、`pillow`、`matplotlib`。

### 2. 运行识别

```bash
# 识别默认示例图片（结果保存在 output/ 目录）
python water_meter_recognizer.py

# 指定图片与输出目录
python water_meter_recognizer.py images/sample_meter_A_dark.jpg -o output/test_A_dark
```

运行完成后会在输出目录生成：
- `result_annotated.png`：最终读数标注图
- `pipeline_steps.png`：六步中间过程可视化图
- `result.json`：结构化识别结果（倾角、4 个指针角度/读数、5 位字轮数字及匹配置信度）

---

## 目录结构

```text
water_meter_recognition/
├── water_meter_recognizer.py       # 主识别程序（v2.1 完整流水线）
├── ablation_study.py               # v2.1 模块消融实验脚本
├── versions/                       # 历史版本归档
│   ├── water_meter_recognizer_v1.py
│   └── water_meter_recognizer_v2.py
├── README.md                       # 项目说明与评测对比
├── requirements.txt                # Python 依赖列表
├── OpenCV_Guide.md                 # OpenCV 学习笔记
├── test_opencv.py / test_opencv2.py# 本地 OpenCV 环境测试脚本
├── images/                         # 测试图片集（原图 + A/B/C/D 困难场景）
└── output/                         # 识别结果图、演示视频与结构化 JSON
    ├── demo_pipeline.mp4           # 完整高清流水线演示视频
    ├── demo_pipeline.gif           # README 内嵌预览动图
    ├── test_A_dark/
    ├── test_B_glare/
    ├── test_C_fog/
    └── test_D_dirty/
```
