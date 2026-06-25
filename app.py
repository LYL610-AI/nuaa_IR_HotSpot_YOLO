"""
光伏巡检系统 Pro v2.1
- 智能巡检工作台：单模型检测 + 全局 Z-Score + CLAHE 防御
- 模型效果对比：同一图像两模型并排对比（无预处理）
- 系统信息：指标表格 + 训练曲线图
"""

import os
import time
import sys
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.preprocess import apply_robust_defense_array, load_global_stats

# ============================================================
# 加载全局 Z-Score 统计量（推理时与训练保持一致）
# ============================================================
STATS_PATH = "dataset_defense/global_stats.json"
if os.path.exists(STATS_PATH):
    load_global_stats(STATS_PATH)
    print(f"[OK] Global Z-Score stats loaded from {STATS_PATH}")
else:
    print(f"[WARN] {STATS_PATH} not found, fallback to per-image Z-Score")

# ============================================================
# 模型指标
# ============================================================

MODEL_BENCHMARK = {
    "best.pt (YOLO11s-seg 原版)": {
        "params": "10.1M", "size": "20.7 MB", "gflops": "33.1",
        "box_mAP50": "—", "seg_mAP50": "—",
    },
    "best_improved.pt (YOLO11n-seg 改进)": {
        "params": "2.83M", "size": "6.2 MB", "gflops": "9.6",
        "box_mAP50": "77.7%", "seg_mAP50": "72.9%",
        "box_mAP50_95": "36.2%", "seg_mAP50_95": "29.1%",
    },
}

# ============================================================
# 模型加载
# ============================================================

MODEL_REGISTRY = {}

def load_models():
    global MODEL_REGISTRY
    for path, name in [
        ("best.pt", "best.pt (YOLO11s-seg 原版)"),
        ("best_improved.pt", "best_improved.pt (YOLO11n-seg 改进)"),
    ]:
        if os.path.exists(path):
            try:
                MODEL_REGISTRY[name] = {"model": YOLO(path), "path": path}
                print(f"✓ {name} ({os.path.getsize(path)/1e6:.1f} MB)")
            except Exception as e:
                print(f"✗ {name}: {e}")

load_models()
assert MODEL_REGISTRY, "未找到任何可用模型！"

# ============================================================
# Tab 1: 单模型检测（支持预处理）
# ============================================================

def detect_single(image, conf_threshold, model_name, enable_defense,
                  enable_temp_norm, enable_clahe, enable_denoise):
    if image is None:
        return None, "⚠️ 请先上传无人机巡检图像。"
    if model_name not in MODEL_REGISTRY:
        return None, f"⚠️ 模型 '{model_name}' 未加载。"

    model = MODEL_REGISTRY[model_name]["model"]
    benchmark = MODEL_BENCHMARK.get(model_name, {})
    start_time = time.time()

    if enable_defense:
        img_array = cv2.imread(image)
        img_array = apply_robust_defense_array(
            img_array,
            enable_temp_norm=enable_temp_norm,
            enable_clahe=enable_clahe,
            enable_denoise=enable_denoise,
        )
        cv2.imwrite("temp_defense.jpg", img_array)
        process_path = "temp_defense.jpg"
    else:
        process_path = image

    results = model.predict(source=process_path, conf=conf_threshold, verbose=False)
    result = results[0]
    t_ms = (time.time() - start_time) * 1000

    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    num = len(result.boxes) if result.boxes is not None else 0

    defense_parts = []
    if enable_defense:
        if enable_temp_norm: defense_parts.append("温度归一化")
        if enable_clahe: defense_parts.append("多尺度CLAHE")
        if enable_denoise: defense_parts.append("高斯去噪")
    defense_str = " + ".join(defense_parts) if defense_parts else "未启用"

    if num == 0:
        report = (
            f"✅ 正常 — 未发现热斑故障\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚙️ {model_name}\n"
            f"📦 参数: {benchmark.get('params','?')} | 模型: {benchmark.get('size','?')}\n"
            f"⏱️ 推理: {t_ms:.0f} ms | 🛡️ 防御: {defense_str}\n"
            f"🎯 阈值: {conf_threshold}"
        )
    else:
        confs = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else []
        avg_conf = np.mean(confs) * 100 if len(confs) > 0 else 0
        report = (
            f"🚨 告警 — 发现 {num} 处热斑故障区域\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚙️ {model_name}\n"
            f"📦 参数: {benchmark.get('params','?')} | 模型: {benchmark.get('size','?')}\n"
            f"📊 平均置信度: {avg_conf:.1f}%\n"
            f"⏱️ 推理: {t_ms:.0f} ms | 🛡️ 防御: {defense_str}\n"
            f"🎯 阈值: {conf_threshold}"
        )

    if enable_defense and os.path.exists("temp_defense.jpg"):
        os.remove("temp_defense.jpg")
    return annotated, report


# ============================================================
# Tab 2: 双模型并排对比（无预处理，固定阈值 0.25）
# ============================================================

def compare_models(image):
    if image is None:
        return None, None, "⚠️ 请先上传无人机巡检图像。"

    names = list(MODEL_REGISTRY.keys())
    if len(names) < 2:
        return None, None, "⚠️ 需要两个模型才能对比。"

    results_imgs = []
    report_lines = []

    for name in names:
        model = MODEL_REGISTRY[name]["model"]
        start = time.time()
        r = model.predict(source=image, conf=0.25, verbose=False)[0]
        t_ms = (time.time() - start) * 1000
        num = len(r.boxes) if r.boxes is not None else 0
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None and r.boxes.conf is not None else []
        avg = np.mean(confs) * 100 if len(confs) > 0 else 0

        annotated = cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)
        results_imgs.append(annotated)

        report_lines.append(
            f"**{name.split('(')[-1].replace(')','')}** | "
            f"检出: **{num}** 处 | "
            f"平均置信度: {avg:.1f}% | "
            f"推理耗时: {t_ms:.0f} ms"
        )

    report = "\n\n".join(report_lines)
    return results_imgs[0], results_imgs[1], report


# ============================================================
# 辅助
# ============================================================

def build_benchmark_table():
    old = MODEL_BENCHMARK["best.pt (YOLO11s-seg 原版)"]
    new = MODEL_BENCHMARK["best_improved.pt (YOLO11n-seg 改进)"]
    rows = [
        "| 指标 | best.pt (原版) | best_improved.pt (改进) |",
        "|------|:---:|:---:|",
        f"| 参数量 | {old['params']} | **{new['params']}** (↓73%) |",
        f"| 模型大小 | {old['size']} | **{new['size']}** (↓70%) |",
        f"| GFLOPs | {old['gflops']} | **{new['gflops']}** (↓71%) |",
        f"| Box mAP@0.5 | {old['box_mAP50']} | **{new['box_mAP50']}** |",
        f"| Seg mAP@0.5 | {old['seg_mAP50']} | **{new['seg_mAP50']}** |",
        f"| Box mAP@0.5:0.95 | — | **{new.get('box_mAP50_95','—')}** |",
        f"| Seg mAP@0.5:0.95 | — | **{new.get('seg_mAP50_95','—')}** |",
    ]
    return "\n".join(rows)


# 训练产出图片路径
TRAIN_DIR = "runs/segment/train_improved"

def img_path(name):
    p = os.path.join(TRAIN_DIR, name)
    return p if os.path.exists(p) else None


# ============================================================
# UI
# ============================================================

def build_ui():
    model_choices = list(MODEL_REGISTRY.keys())
    default_model = model_choices[-1] if model_choices else ""

    with gr.Blocks(title="光伏巡检系统 Pro v2.0") as demo:
        gr.Markdown("""
        # 🚁 光伏巡检系统 Pro v2.0
        ### 基于鲁棒防御与轻量化边缘计算的红外热斑智能检测
        """)

        with gr.Tabs():
            # ========== Tab 1: 巡检工作台 ==========
            with gr.Tab("🎯 智能巡检工作台"):
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.Markdown("### 📥 上传红外图像")
                        input_img = gr.Image(label="红外热成像图", type="filepath")

                        with gr.Accordion("⚙️ 模型选择", open=True):
                            model_dd = gr.Dropdown(
                                choices=model_choices, value=default_model,
                                label="推理引擎",
                            )

                        with gr.Accordion("🛡️ 抗干扰防御", open=True):
                            defense_enable = gr.Checkbox(label="启用抗干扰防御管线", value=True)
                            with gr.Row():
                                cb_temp = gr.Checkbox(label="温度归一化", value=True)
                                cb_clahe = gr.Checkbox(label="多尺度 CLAHE", value=True)
                                cb_denoise = gr.Checkbox(label="高斯去噪 (已默认关闭)", value=False)

                        with gr.Accordion("🎯 检测设置", open=True):
                            conf_slider = gr.Slider(0.1, 0.9, 0.25, step=0.05, label="置信度阈值")

                        submit_btn = gr.Button("🚀 一键分析", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        gr.Markdown("### 📊 诊断结果")
                        output_img = gr.Image(label="检测结果")
                        output_text = gr.Textbox(label="诊断报告", lines=8)

                submit_btn.click(
                    fn=detect_single,
                    inputs=[input_img, conf_slider, model_dd, defense_enable,
                            cb_temp, cb_clahe, cb_denoise],
                    outputs=[output_img, output_text],
                )

            # ========== Tab 2: 模型效果对比 ==========
            with gr.Tab("📊 模型效果对比"):
                gr.Markdown("""
                ### 双模型并排对比
                上传一张红外图像，查看 **best.pt (原版)** 与 **best_improved.pt (改进版)** 的识别效果对比。
                > 使用默认阈值 0.25，不启用预处理。
                """)
                cmp_input = gr.Image(label="上传红外图像", type="filepath")
                cmp_btn = gr.Button("🔍 开始对比", variant="primary")

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### best.pt (YOLO11s-seg 原版)")
                        cmp_img1 = gr.Image(label="原版模型结果")
                    with gr.Column():
                        gr.Markdown("#### best_improved.pt (YOLO11n-seg 改进)")
                        cmp_img2 = gr.Image(label="改进模型结果")

                cmp_report = gr.Markdown()

                cmp_btn.click(
                    fn=compare_models,
                    inputs=[cmp_input],
                    outputs=[cmp_img1, cmp_img2, cmp_report],
                )

            # ========== Tab 3: 系统信息 ==========
            with gr.Tab("🖥️ 系统信息"):
                gr.Markdown("### 📊 模型指标对比\n" + build_benchmark_table())

                gr.Markdown("---")
                gr.Markdown("### 📈 新模型训练曲线")

                # results.png —— 综合训练曲线
                rp = img_path("results.png")
                if rp:
                    gr.Markdown("#### 训练损失 & 指标曲线 (results.png)")
                    gr.Image(value=rp, label="训练过程")

                # PR Curves
                with gr.Row():
                    bp = img_path("BoxPR_curve.png")
                    mp = img_path("MaskPR_curve.png")
                    if bp: gr.Image(value=bp, label="Box PR Curve")
                    if mp: gr.Image(value=mp, label="Mask PR Curve")

                # F1 Curves
                with gr.Row():
                    bf = img_path("BoxF1_curve.png")
                    mf = img_path("MaskF1_curve.png")
                    if bf: gr.Image(value=bf, label="Box F1 Curve")
                    if mf: gr.Image(value=mf, label="Mask F1 Curve")

                # Confusion Matrix
                gr.Markdown("---")
                gr.Markdown("### 🔢 混淆矩阵")
                with gr.Row():
                    cm = img_path("confusion_matrix.png")
                    cmn = img_path("confusion_matrix_normalized.png")
                    if cm: gr.Image(value=cm, label="Confusion Matrix")
                    if cmn: gr.Image(value=cmn, label="Normalized")

                # 验证批次可视化
                gr.Markdown("---")
                gr.Markdown("### 🏷️ 验证集预测可视化")

                val_batches = []
                for i in range(3):
                    pred = img_path(f"val_batch{i}_pred.jpg")
                    labels = img_path(f"val_batch{i}_labels.jpg")
                    if pred and labels:
                        val_batches.append((pred, labels))

                for i, (pred, labels) in enumerate(val_batches):
                    with gr.Row():
                        gr.Image(value=labels, label=f"Batch {i} - Ground Truth")
                        gr.Image(value=pred, label=f"Batch {i} - Predictions")

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)
