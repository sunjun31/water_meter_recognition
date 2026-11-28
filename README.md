# 水表读数识别（传统 OpenCV 图像处理）

基于传统 **OpenCV + NumPy + Pillow** 实现的机械水表自动读数识别项目，不依赖深度学习模型即可完成表盘定位、倾斜矫正、指针角度测算、级联进位校正与字轮整数识别。

- **适用表型**：5 位机械字轮整数 + 4 个红色小数指针（`×0.1` / `×0.01` / `×0.001` / `×0.0001`）
- **核心入口**：[`water_meter_recognizer.py`](water_meter_recognizer.py)

---

## 识别效果展示

对标准测试图 `images/sample_meter.jpg`（真值 `01731.1800 m³`）的识别结果与 6 步处理过程：

| 最终标注结果 | 六步处理过程拆解 |
| :---: | :---: |
| ![最终标注结果](output/result_annotated.png) | ![六步处理过程拆解](output/pipeline_steps.png) |

---

## 算法流程（7 步流水线）

| 步骤 | 核心函数 | 关键技术 |
| :---: | :--- | :--- |
| 1 | `detect_dial_region` | HSV 颜色空间提取蓝色水表外壳 → 闭运算补洞 → 凸包相减挖出圆形表盘（附霍夫圆检测兜底） |
| 2 | `detect_roller_box_and_deskew` | 表盘上半区 Otsu 自动二值化 → 最小外接旋转矩形（`minAreaRect`）测倾角 → 仿射变换摆正表盘 |
| 3 | `detect_and_read_pointers` | HSV 两段红色 + Lab `a` 通道联合分割 4 个红指针，按 X 坐标从右到左匹配 4 个倍率 |
| 4 | `detect_and_read_pointers` | 欧氏距离变换（`distanceTransform`）求亚像素圆心 + 最远轮廓点簇求针尖 → `atan2` 算顺时针角度 |
| 5 | `detect_and_read_pointers` | 从最低位 `×0.0001` 到最高位 `×0.1` 执行**级联进位校正**，解决指针逼近整格时的误判问题 |
| 6 | `_build_digit_templates` / `recognize_roller_digits` | 黑帽运算（`MORPH_BLACKHAT`）提取字轮暗色笔画 → 动态生成多字体固定画布字模 → 归一化互相关（`TM_CCOEFF_NORMED`）匹配 5 位整数 |
| 7 | `render_visualizations` | 合成最终吨数（m³），输出最终标注图、六步过程图与结构化 `result.json` |

---

## 快速开始

### 1. 环境准备

推荐使用 Python 3.10+ 虚拟环境，安装依赖：

```bash
pip install -r requirements.txt
```

依赖库包括：`opencv-python`、`numpy`、`pillow`、`matplotlib`。

### 2. 运行识别

```bash
# 识别默认示例图片（结果保存在 output/ 目录）
python water_meter_recognizer.py

# 指定图片与输出目录
python water_meter_recognizer.py images/sample_meter.jpg -o output
```

运行完成后会在输出目录生成：
- `result_annotated.png`：最终读数标注图
- `pipeline_steps.png`：六步中间过程可视化图
- `result.json`：结构化识别结果（倾角、4 个指针角度/读数、5 位字轮数字及匹配置信度）

---

## 目录结构

```text
water_meter_recognition/
├── water_meter_recognizer.py       # 主识别程序（完整 7 步流水线）
├── requirements.txt                # Python 依赖列表
├── OpenCV_Guide.md                 # OpenCV 学习笔记
├── test_opencv.py / test_opencv2.py# 本地 OpenCV 环境测试脚本
├── images/                         # 测试图片集
│   ├── sample_meter.jpg            # 标准光照示例图
│   ├── sample_meter_A_dark.jpg     # 困难样本 A：暗光 / 低照度
│   ├── sample_meter_B_glare.jpg    # 困难样本 B：强光反光 / 过曝
│   ├── sample_meter_C_fog.jpg      # 困难样本 C：表盖起雾 / 模糊
│   └── sample_meter_D_dirty.jpg    # 困难样本 D：污渍 + 网格阴影
└── output/                         # 识别输出图、JSON 与手机阅读版源码 PDF
```

---

## 当前 v1 基线评测与后续优化方向

真值均为 `01731.1800 m³`：

| 测试图 | 场景 | 表盘定位 | 字轮框定位 | 指针小数 | 字轮整数 | 备注 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `sample_meter.jpg` | 标准光照 | ✅ | ✅ | ✅ `0.1800` | ✅ `01731` | 完全准确 |
| `sample_meter_A_dark.jpg` | 暗光 | ✅ | ❌ | — | — | 全局 Otsu 将字轮与顶部阴影粘连 |
| `sample_meter_B_glare.jpg` | 强反光 | ✅ | ❌ | — | — | 过曝高光将字轮区域割裂 |
| `sample_meter_C_fog.jpg` | 起雾 | ✅ | ✅ | ✅ `0.1800` | ⚠️ `31751` | 指针 4/4 全对，水雾导致字轮错 2 位 |
| `sample_meter_D_dirty.jpg` | 污渍阴影 | ✅ | ❌ | — | — | 网格阴影与表盘边缘干扰全局阈值 |

**v2 计划优化点**：
- 引入 **CLAHE 局部光照均衡**与表盘内缩掩膜屏蔽外圈暗环；
- 改进字轮窗口定位策略（融合自适应阈值与几何约束），提升暗光/强反光/阴影鲁棒性；
- 入口分辨率自适应缩放，避免形态学核和面积阈值写死像素。
