# -*- coding: utf-8 -*-
"""
水表读数识别 v2.1 —— 消融实验脚本
=================================
1. 以 images/ 下 5 张真实测试图（标准/暗光/反光/起雾/污渍）为基础，生成保持读数不变的
   扰动增强测试集（旋转、缩放、噪声、模糊、JPEG 压缩、亮度变化），真值统一为 01731.1800。
2. 依次关闭 water_meter_recognizer.ABLATION 中的单个/成组模块（leave-one-out），
   在整个测试集上评估：流程成功率、整表准确率、字轮整数/逐位准确率、指针逐位准确率、
   平均字轮分差、平均进位残差、"静默错误率"（读错但未触发人工复核）。
3. 输出 ablation/results/ 下的 CSV、Markdown 汇总表与对比柱状图。

运行：
    .venv\\Scripts\\python.exe ablation_study.py            # 生成数据集 + 跑全部配置
    .venv\\Scripts\\python.exe ablation_study.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

import water_meter_recognizer as wm

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "images"
ABL_DIR = ROOT / "ablation"
DATA_DIR = ABL_DIR / "dataset"
RES_DIR = ABL_DIR / "results"

GT_INTEGER = "01731"
GT_POINTERS = [1, 8, 0, 0]  # ×0.1, ×0.01, ×0.001, ×0.0001
GT_TOTAL = 1731.18

SOURCES = {
    "std": "sample_meter.jpg",
    "dark": "sample_meter_A_dark.jpg",
    "glare": "sample_meter_B_glare.jpg",
    "fog": "sample_meter_C_fog.jpg",
    "dirty": "sample_meter_D_dirty.jpg",
}


# ==============================================================================
# 1. 增强测试集（保持读数不变的几何/光度扰动）
# ==============================================================================

def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _scale(img: np.ndarray, s: float) -> np.ndarray:
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=interp)


def _noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def _jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _gamma(img: np.ndarray, g: float) -> np.ndarray:
    lut = np.array([np.clip(((i / 255.0) ** g) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


AUGS = {
    "orig": lambda im, s: im.copy(),
    "rot-8": lambda im, s: _rotate(im, -8),
    "rot+8": lambda im, s: _rotate(im, 8),
    "scale0.6": lambda im, s: _scale(im, 0.6),
    "scale1.8": lambda im, s: _scale(im, 1.8),
    "noise10": lambda im, s: _noise(im, 10, s),
    "blur1.5": lambda im, s: _blur(im, 1.5),
    "jpeg20": lambda im, s: _jpeg(im, 20),
    "darker": lambda im, s: _gamma(im, 1.6),
    "brighter": lambda im, s: _gamma(im, 0.6),
}


def build_dataset(force: bool = False) -> List[Dict[str, str]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for si, (scene, fname) in enumerate(SOURCES.items()):
        src = wm.load_image(SRC_DIR / fname)
        for ai, (aug, fn) in enumerate(AUGS.items()):
            out = DATA_DIR / f"{scene}__{aug}.png"
            if force or not out.exists():
                wm.save_image(out, fn(src, 1000 * si + ai))
            items.append({"path": str(out), "scene": scene, "aug": aug})
    return items


# ==============================================================================
# 2. 消融配置
# ==============================================================================

def _off(*keys: str) -> Dict[str, bool]:
    return {k: False for k in keys}


CONFIGS: List[Tuple[str, str, str, Dict[str, bool]]] = [
    # (配置名, 所属阶段, 说明, 关闭的开关)
    ("full", "-", "完整 v2.1 流水线", {}),
    # 第 0 步
    ("-resize", "S0 预处理", "去掉短边 480 分辨率归一化", _off("resize")),
    ("-gamma", "S0 预处理", "去掉自适应 Gamma", _off("illum_gamma")),
    ("-clahe", "S0 预处理", "去掉全局 CLAHE", _off("illum_clahe")),
    ("-illum(all)", "S0 预处理", "去掉整个光照均衡 (Gamma+CLAHE)", _off("illum_gamma", "illum_clahe")),
    # 第 1 步
    ("-dt_incircle", "S1 表盘定位", "最大内切圆 → 最小外接圆", _off("dial_dt_incircle")),
    # 第 2 步
    ("-inner_mask", "S2 字轮定位", "去掉 0.84r 内圆掩膜", _off("roller_inner_mask")),
    ("-otsu", "S2 字轮定位", "去掉候选 A (掩膜内 Otsu)", _off("roller_otsu")),
    ("-adapt", "S2 字轮定位", "去掉候选 B (自适应阈值)", _off("roller_adapt")),
    ("-blackhat", "S2 字轮定位", "去掉候选 C (黑帽+水平闭合)", _off("roller_blackhat")),
    ("only_otsu", "S2 字轮定位", "仅保留 Otsu 单一候选", _off("roller_adapt", "roller_blackhat")),
    ("-texture", "S2 字轮定位", "去掉 Sobel-X 纹理打分", _off("roller_texture_score")),
    ("-deskew", "S2 字轮定位", "不做旋转摆正", _off("deskew")),
    ("-hcrop", "S2 字轮定位", "去掉水平白间隙精裁", _off("roller_hcrop")),
    ("-vcrop", "S2 字轮定位", "去掉垂直黑帽滑窗精裁", _off("roller_vcrop")),
    ("-finecrop(all)", "S2 字轮定位", "去掉全部精裁", _off("roller_hcrop", "roller_vcrop")),
    # 第 3~5 步
    ("-lab_fusion", "S3-5 指针", "红色分割仅用 HSV", _off("ptr_lab_fusion")),
    ("-geom_filter", "S3-5 指针", "去掉长宽比/凸度几何滤波", _off("ptr_geom_filter")),
    ("-dt_center", "S3-5 指针", "距离变换圆心 → 轮廓质心", _off("ptr_dt_center")),
    ("-tip_cluster", "S3-5 指针", "最远点簇 → 单最远点", _off("ptr_tip_cluster")),
    ("-carry", "S3-5 指针", "去掉级联进位校正 (floor)", _off("ptr_carry")),
    # 第 6 步
    ("-local_enh", "S6 字轮识别", "去掉局部 CLAHE+反锐化", _off("digit_local_enhance")),
    ("-slot_stretch", "S6 字轮识别", "去掉单槽分位数拉伸", _off("digit_slot_stretch")),
    ("-sobel", "S6 字轮识别", "仅黑帽亮度单特征匹配", _off("digit_sobel")),
    ("-discrim", "S6 字轮识别", "去掉 Top-3 判别区精比对", _off("digit_discrim")),
    ("-sobel-discrim", "S6 字轮识别", "单特征 + 无判别区 (v2.0 匹配)", _off("digit_sobel", "digit_discrim")),
    ("-multi_font", "S6 字轮识别", "仅 Arial 单字体模板", _off("digit_multi_font")),
    ("-fixed_canvas", "S6 字轮识别", "模板紧贴字形 (无统一画布)", _off("digit_fixed_canvas")),
    # 下界
    ("all_off", "下界", "关闭全部可选模块", {k: False for k in wm.ABLATION_DEFAULTS}),
]


# ==============================================================================
# 3. 单图评测（与 recognize_water_meter 相同的步骤，但不渲染可视化）
# ==============================================================================

def run_single(path: str) -> Dict:
    stage = "S0"
    try:
        raw = wm.load_image(path)
        orig = wm.resize_to_working_scale(raw, target_short=480)
        enh = wm.normalize_illumination(orig)
        stage = "S1"
        dial_cnt, dc, dr, _ = wm.detect_dial_region(enh)
        stage = "S2"
        _, desk_enh, dmask, rbox, tilt = wm.detect_roller_box_and_deskew(orig, enh, dial_cnt, dc, dr)
        stage = "S3-5"
        pointers, _ = wm.detect_and_read_pointers(desk_enh, dmask, rbox, dr)
        stage = "S6"
        digits, _, _ = wm.recognize_roller_digits(desk_enh, rbox)
        stage = "S7"
        conf, review, _ = wm.evaluate_meter_confidence(pointers, digits)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "fail_stage": stage, "error": f"{type(e).__name__}: {e}"[:160]}

    int_str = "".join(str(d.digit) for d in digits)
    ptr_digits = [p.digit for p in pointers]
    total = round(int(int_str) + sum(p.digit * p.scale_value for p in pointers), 4)
    roller_ok = sum(int(a == b) for a, b in zip(int_str, GT_INTEGER))
    ptr_ok = sum(int(a == b) for a, b in zip(ptr_digits, GT_POINTERS))
    full_ok = (int_str == GT_INTEGER) and (ptr_digits == GT_POINTERS)
    return {
        "ok": True,
        "fail_stage": "",
        "error": "",
        "reading": f"{int_str}.{''.join(map(str, ptr_digits))}",
        "total": total,
        "tilt": round(tilt, 2),
        "int_ok": int(int_str == GT_INTEGER),
        "roller_ok": roller_ok,
        "ptr_ok": ptr_ok,
        "full_ok": int(full_ok),
        "conf": conf,
        "review": int(review),
        "mean_margin": round(float(np.mean([d.margin for d in digits])), 4),
        "min_margin": round(float(np.min([d.margin for d in digits])), 4),
        "mean_residual": round(float(np.mean([p.carry_residual for p in pointers])), 4),
    }


def _worker(task: Tuple[str, Dict[str, bool], List[Dict[str, str]]]) -> Tuple[str, List[Dict], float]:
    name, overrides, items = task
    wm.ABLATION.clear()
    wm.ABLATION.update(wm.ABLATION_DEFAULTS)
    wm.ABLATION.update(overrides)
    t0 = time.perf_counter()
    rows = []
    for it in items:
        r = run_single(it["path"])
        r.update({"config": name, "scene": it["scene"], "aug": it["aug"], "image": Path(it["path"]).name})
        rows.append(r)
    return name, rows, (time.perf_counter() - t0) / max(1, len(items))


# ==============================================================================
# 4. 汇总与报告
# ==============================================================================

def summarize(rows: List[Dict]) -> Dict:
    n = len(rows)
    ok = [r for r in rows if r["ok"]]
    wrong_silent = sum(1 for r in ok if not r["full_ok"] and not r["review"])
    return {
        "n": n,
        "success": len(ok) / n,
        "full_acc": sum(r["full_ok"] for r in ok) / n,
        "int_acc": sum(r["int_ok"] for r in ok) / n,
        "roller_digit_acc": sum(r["roller_ok"] for r in ok) / (5 * n),
        "ptr_digit_acc": sum(r["ptr_ok"] for r in ok) / (4 * n),
        "orig_full_acc": (sum(r["full_ok"] for r in ok if r["aug"] == "orig")
                          / max(1, sum(1 for r in rows if r["aug"] == "orig"))),
        "mean_margin": float(np.mean([r["mean_margin"] for r in ok])) if ok else float("nan"),
        "mean_residual": float(np.mean([r["mean_residual"] for r in ok])) if ok else float("nan"),
        "high_rate": sum(1 for r in ok if r["conf"] == "HIGH") / n,
        "silent_err": wrong_silent / n,
        "fails_by_stage": {s: sum(1 for r in rows if r["fail_stage"] == s) for s in ("S0", "S1", "S2", "S3-5", "S6")},
    }


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def write_reports(all_rows: Dict[str, List[Dict]], timings: Dict[str, float], n_items: int) -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    # 4.1 逐图明细
    keys = ["config", "image", "scene", "aug", "ok", "fail_stage", "reading", "total", "tilt", "full_ok",
            "int_ok", "roller_ok", "ptr_ok", "conf", "review", "mean_margin", "min_margin", "mean_residual", "error"]
    with open(RES_DIR / "per_image.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for name, *_ in CONFIGS:
            for r in all_rows[name]:
                w.writerow(r)

    # 4.2 汇总
    summ = {name: summarize(all_rows[name]) for name, *_ in CONFIGS}
    base = summ["full"]
    with open(RES_DIR / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["config", "stage", "desc", "success", "full_acc", "delta_full", "int_acc", "roller_digit_acc",
                    "ptr_digit_acc", "orig5_full_acc", "mean_margin", "mean_residual", "high_rate", "silent_err",
                    "fail_S1", "fail_S2", "fail_S3-5", "sec_per_img"])
        for name, stage, desc, _ in CONFIGS:
            s = summ[name]
            w.writerow([name, stage, desc, f"{s['success']:.4f}", f"{s['full_acc']:.4f}",
                        f"{s['full_acc'] - base['full_acc']:+.4f}", f"{s['int_acc']:.4f}",
                        f"{s['roller_digit_acc']:.4f}", f"{s['ptr_digit_acc']:.4f}", f"{s['orig_full_acc']:.4f}",
                        f"{s['mean_margin']:.4f}", f"{s['mean_residual']:.4f}", f"{s['high_rate']:.4f}",
                        f"{s['silent_err']:.4f}", s["fails_by_stage"]["S1"], s["fails_by_stage"]["S2"],
                        s["fails_by_stage"]["S3-5"], f"{timings[name]:.3f}"])

    # 4.3 config × 扰动类型 整表准确率矩阵
    aug_names = list(AUGS.keys())
    scene_names = list(SOURCES.keys())

    def acc_by(rows, field, value):
        sub = [r for r in rows if r[field] == value]
        return sum(r.get("full_ok", 0) for r in sub if r["ok"]) / max(1, len(sub))

    # 4.4 Markdown
    md = []
    md.append("# 消融实验结果（自动生成）\n")
    md.append(f"- 测试集：5 张真实场景图 × {len(AUGS)} 种保读数扰动 = **{n_items} 张**，真值 `01731.1800 m³`")
    md.append("- 整表准确率 = 5 位字轮 + 4 个指针全部正确；静默错误率 = 读数错误且未触发 `LOW`/人工复核\n")
    md.append("## 1. 总表\n")
    md.append("| 配置 | 阶段 | 说明 | 成功率 | 整表准确率 | Δ vs full | 字轮整数 | 字轮逐位 | 指针逐位 | 原 5 图 | 平均分差 | 平均残差 | 静默错误 |")
    md.append("|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for name, stage, desc, _ in CONFIGS:
        s = summ[name]
        d = s["full_acc"] - base["full_acc"]
        dtxt = "—" if name == "full" else (f"**{100 * d:+.1f}**" if abs(d) >= 0.05 else f"{100 * d:+.1f}")
        md.append(f"| `{name}` | {stage} | {desc} | {pct(s['success'])} | {pct(s['full_acc'])} | {dtxt} | "
                  f"{pct(s['int_acc'])} | {pct(s['roller_digit_acc'])} | {pct(s['ptr_digit_acc'])} | "
                  f"{int(round(s['orig_full_acc'] * 5))}/5 | {s['mean_margin']:.3f} | {s['mean_residual']:.3f} | "
                  f"{pct(s['silent_err'])} |")

    md.append("\n## 2. 按扰动类型的整表准确率\n")
    md.append("| 配置 | " + " | ".join(aug_names) + " |")
    md.append("|:--|" + "--:|" * len(aug_names))
    for name, *_ in CONFIGS:
        md.append(f"| `{name}` | " + " | ".join(pct(acc_by(all_rows[name], 'aug', a)) for a in aug_names) + " |")

    md.append("\n## 3. 按原始场景的整表准确率\n")
    md.append("| 配置 | " + " | ".join(scene_names) + " |")
    md.append("|:--|" + "--:|" * len(scene_names))
    for name, *_ in CONFIGS:
        md.append(f"| `{name}` | " + " | ".join(pct(acc_by(all_rows[name], 'scene', s)) for s in scene_names) + " |")

    md.append("\n## 4. 失败阶段分布（流程中断次数）\n")
    md.append("| 配置 | S1 表盘 | S2 字轮框 | S3-5 指针 | S6 字轮 |")
    md.append("|:--|--:|--:|--:|--:|")
    for name, *_ in CONFIGS:
        fb = summ[name]["fails_by_stage"]
        if sum(fb.values()):
            md.append(f"| `{name}` | {fb['S1']} | {fb['S2']} | {fb['S3-5']} | {fb['S6']} |")
    (RES_DIR / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RES_DIR / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")

    _plot(summ)


def _plot(summ: Dict[str, Dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    names = [c[0] for c in CONFIGS]
    stages = [c[1] for c in CONFIGS]
    palette = {"-": "#2e7d32", "S0 预处理": "#1565c0", "S1 表盘定位": "#6a1b9a", "S2 字轮定位": "#ef6c00",
               "S3-5 指针": "#c62828", "S6 字轮识别": "#00838f", "下界": "#616161"}
    full = [summ[n]["full_acc"] * 100 for n in names]
    succ = [summ[n]["success"] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(15, 6.2))
    x = np.arange(len(names))
    ax.bar(x, succ, color="#e0e0e0", label="流程成功率", width=0.8)
    ax.bar(x, full, color=[palette[s] for s in stages], width=0.55, label="整表准确率")
    ax.axhline(summ["full"]["full_acc"] * 100, color="#2e7d32", ls="--", lw=1)
    for i, v in enumerate(full):
        ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=55, ha="right", fontsize=9)
    ax.set_ylabel("%")
    ax.set_ylim(0, 125)
    ax.set_title("消融实验：各模块移除后的整表准确率（灰底 = 流程成功率）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=s if s != "-" else "完整流水线") for s, c in palette.items()]
              + [Patch(color="#e0e0e0", label="流程成功率")], fontsize=8, ncol=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(RES_DIR / "ablation_full_acc.png", dpi=150)
    plt.close(fig)

    # 字轮分差 / 指针残差（只看能跑通的样本）
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, key, title in [(axes[0], "mean_margin", "字轮平均 Top1-Top2 分差（越大越稳）"),
                           (axes[1], "mean_residual", "指针平均进位残差 / 格（越小越准）")]:
        vals = [summ[n][key] for n in names]
        ax.bar(x, vals, color=[palette[s] for s in stages])
        ax.axhline(summ["full"][key], color="#2e7d32", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(RES_DIR / "ablation_margin_residual.png", dpi=150)
    plt.close(fig)


# ==============================================================================
# main
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="水表识别 v2.1 消融实验")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--rebuild", action="store_true", help="强制重新生成增强测试集")
    ap.add_argument("--only", nargs="*", help="只跑指定配置名（调试用）")
    args = ap.parse_args()

    items = build_dataset(force=args.rebuild)
    configs = [c for c in CONFIGS if not args.only or c[0] in args.only or c[0] == "full"]
    print(f"测试集 {len(items)} 张，配置 {len(configs)} 个，进程数 {args.workers}")

    t0 = time.perf_counter()
    tasks = [(name, ov, items) for name, _, _, ov in configs]
    all_rows: Dict[str, List[Dict]] = {}
    timings: Dict[str, float] = {}
    with Pool(args.workers) as pool:
        for name, rows, sec in pool.imap_unordered(_worker, tasks):
            all_rows[name] = rows
            timings[name] = sec
            s = summarize(rows)
            print(f"  {name:<16s} success={pct(s['success']):>6s}  full_acc={pct(s['full_acc']):>6s}  "
                  f"int={pct(s['int_acc']):>6s}  ptr={pct(s['ptr_digit_acc']):>6s}  ({sec:.2f}s/img)")

    if args.only:
        CONFIGS[:] = configs
    write_reports(all_rows, timings, len(items))
    print(f"完成，总耗时 {time.perf_counter() - t0:.1f}s，结果见 {RES_DIR}")


if __name__ == "__main__":
    main()
