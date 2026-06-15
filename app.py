"""
光伏巡检系统 Pro v2.0
- 支持多模型选择（旧 best.pt / 新版改进模型）
- 三层抗干扰预处理管线（温度归一化 + 多尺度 CLAHE + 去噪）
- 推理耗时统计
"""

import os
import time
import sys
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np

# 添加 utils 到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.preprocess import apply_robust_defense_array

# ============================================================
# 模型管理
# ============================================================

MODEL_REGISTRY = {}

def load_models():
    """加载所有可用模型。"""
    global MODEL_REGISTRY

    # 始终加载旧模型
    if os.path.exists("best.pt"):
        try:
            MODEL_REGISTRY["best.pt (YOLO11s-seg)"] = {
                "model": YOLO("best.pt"),
                "type": "YOLO11s-seg (10M params)",
                "path": "best.pt",
            }
        except Exception as e:
            print(f"best.pt 加载失败: {e}")

    # 尝试加载改进模型
    if os.path.exists("best_improved.pt"):
        try:
            MODEL_REGISTRY["best_improved.pt (改进版 轻量)"] = {
                "model": YOLO("best_improved.pt"),
                "type": "YOLO11n-seg-EMA (3M params, 带注意力+P2)",
                "path": "best_improved.pt",
            }
        except Exception as e:
            print(f"best_improved.pt 加载失败: {e}")

    # 同时检查 onnx 模型
    if os.path.exists("best_improved.onnx"):
        try:
            MODEL_REGISTRY["best_improved.onnx (ONNX)"] = {
                "model": YOLO("best_improved.onnx"),
                "type": "ONNX 导出 (边缘端优化)",
                "path": "best_improved.onnx",
            }
        except Exception as e:
            print(f"ONNX 模型加载失败: {e}")


load_models()
if not MODEL_REGISTRY:
    print("⚠️ 未找到任何可用模型！请确保 best.pt 存在，或运行 train.py 训练新模型。")


# ============================================================
# 核心检测逻辑
# ============================================================

def detect_fault(image, conf_threshold, model_name, enable_defense,
                 enable_temp_norm, enable_clahe, enable_denoise):
    """
    核心检测函数。
    """
    if image is None:
        return None, "⚠️ 请先上传无人机巡检图像。"

    if model_name not in MODEL_REGISTRY:
        return None, f"⚠️ 模型 {model_name} 未加载。"

    model_entry = MODEL_REGISTRY[model_name]
    model = model_entry["model"]
    model_type = model_entry["type"]

    start_time = time.time()

    # 图像预处理
    if enable_defense:
        img_array = cv2.imread(image)
        if img_array is None:
            return None, "⚠️ 无法读取图像文件。"
        img_array = apply_robust_defense_array(
            img_array,
            enable_temp_norm=enable_temp_norm,
            enable_clahe=enable_clahe,
            enable_denoise=enable_denoise,
        )
        temp_path = "temp_robust_defense.jpg"
        cv2.imwrite(temp_path, img_array)
        process_path = temp_path
    else:
        process_path = image

    # 推理
    results = model.predict(source=process_path, conf=conf_threshold, verbose=False)
    result = results[0]

    inference_time = (time.time() - start_time) * 1000  # ms

    # 可视化
    annotated_img = result.plot()
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    # 生成报告
    num_faults = len(result.boxes) if result.boxes is not None else 0
    defense_status = []
    if enable_defense:
        if enable_temp_norm:
            defense_status.append("温度归一化 ✓")
        if enable_clahe:
            defense_status.append("多尺度 CLAHE ✓")
        if enable_denoise:
            defense_status.append("高斯去噪 ✓")
    defense_str = ", ".join(defense_status) if defense_status else "未启用"

    if num_faults == 0:
        report = (
            f"✅ 正常 — 未发现热斑故障。\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⚙️ 推理引擎: {model_type}\n"
            f"⏱️ 推理耗时: {inference_time:.0f} ms\n"
            f"🛡️ 抗干扰防御: {defense_str}\n"
            f"🎯 置信度阈值: {conf_threshold}"
        )
    else:
        report = (
            f"🚨 告警 — 发现 {num_faults} 处热斑故障区域！\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⚙️ 推理引擎: {model_type}\n"
            f"⏱️ 推理耗时: {inference_time:.0f} ms\n"
            f"🛡️ 抗干扰防御: {defense_str}\n"
            f"🎯 置信度阈值: {conf_threshold}"
        )

    # 清理临时文件
    if enable_defense and os.path.exists("temp_robust_defense.jpg"):
        os.remove("temp_robust_defense.jpg")

    return annotated_img_rgb, report


# ============================================================
# Gradio UI
# ============================================================

def build_ui():
    model_choices = list(MODEL_REGISTRY.keys())
    default_model = model_choices[0] if model_choices else ""

    with gr.Blocks(title="光伏巡检系统 Pro v2.0") as demo:
        gr.Markdown("""
        # 🚁 光伏巡检系统 Pro v2.0
        ### 基于鲁棒防御与轻量化边缘计算的红外热斑智能检测
        """)

        with gr.Tabs():
            with gr.Tab("🎯 智能巡检工作台"):
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.Markdown("### 📥 数据输入")
                        input_img = gr.Image(label="上传红外热成像图", type="filepath")

                        with gr.Accordion("⚙️ 模型选择", open=True):
                            model_dropdown = gr.Dropdown(
                                choices=model_choices,
                                value=default_model,
                                label="推理引擎",
                            )

                        with gr.Accordion("🛡️ 抗干扰防御设置", open=True):
                            defense_enable = gr.Checkbox(
                                label="启用抗干扰防御管线",
                                value=True,
                            )
                            with gr.Row():
                                temp_norm_checkbox = gr.Checkbox(
                                    label="温度归一化 (Z-Score)",
                                    value=True,
                                )
                                clahe_checkbox = gr.Checkbox(
                                    label="多尺度 CLAHE",
                                    value=True,
                                )
                                denoise_checkbox = gr.Checkbox(
                                    label="高斯去噪",
                                    value=True,
                                )

                        with gr.Accordion("🎯 检测设置", open=True):
                            conf_slider = gr.Slider(
                                minimum=0.1, maximum=0.9, value=0.25, step=0.05,
                                label="置信度阈值",
                            )

                        submit_btn = gr.Button("🚀 一键分析", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        gr.Markdown("### 📊 诊断结果")
                        output_img = gr.Image(label="AI 实例分割掩膜图")
                        output_text = gr.Textbox(label="系统诊断报告", lines=8)

            with gr.Tab("🖥️ 系统信息"):
                model_info = ""
                for name, entry in MODEL_REGISTRY.items():
                    size_mb = os.path.getsize(entry["path"]) / (1024 * 1024)
                    model_info += f"- **{name}**: {entry['type']} ({size_mb:.1f} MB)\n"
                if not model_info:
                    model_info = "无可用模型"

                gr.Markdown(f"""
                ### 当前系统状态

                **可用模型:**
                {model_info}

                **抗干扰防御能力:**
                - 自适应温度归一化 (消除不同时段/天气的温度偏差)
                - 多尺度 CLAHE 对比度增强 (3×3 尺度组合)
                - 高斯滤波去噪 (降低传感器噪声)

                **边缘端部署:**
                - 支持 ONNX / TensorRT / OpenVINO 导出
                - 适配 Jetson Nano/Orin 系列边缘计算设备
                """)

        # 事件绑定
        submit_btn.click(
            fn=detect_fault,
            inputs=[
                input_img, conf_slider, model_dropdown,
                defense_enable, temp_norm_checkbox, clahe_checkbox, denoise_checkbox,
            ],
            outputs=[output_img, output_text],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
    )
