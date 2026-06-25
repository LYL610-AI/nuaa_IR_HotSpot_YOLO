"""
模型导出脚本
支持 ONNX / TensorRT / OpenVINO 格式导出，用于边缘端部署。
"""

import os
import torch
from ultralytics import YOLO


def export_to_onnx(model_path: str, output_path: str = "../best_improved.onnx",
                   imgsz: int = 1280, half: bool = True):
    """
    导出 ONNX 格式（通用边缘端）。
    """
    model = YOLO(model_path)
    model.export(
        format="onnx",
        imgsz=imgsz,
        half=half,
        optimize=True,
        simplify=True,
        opset=12,
    )
    # ultralytics 默认输出名称为 model_path 替换扩展名
    default_output = model_path.replace(".pt", ".onnx")
    if default_output != output_path and os.path.exists(default_output):
        os.rename(default_output, output_path)
    print(f"ONNX 模型已导出: {output_path}")


def export_to_tensorrt(model_path: str, output_path: str = "../best_improved.engine",
                       imgsz: int = 1280, half: bool = True):
    """
    导出 TensorRT 引擎（NVIDIA Jetson / GPU 边缘设备）。
    需要安装 TensorRT。
    """
    model = YOLO(model_path)
    try:
        model.export(
            format="engine",
            imgsz=imgsz,
            half=half,
            device=0,  # GPU
        )
        default_output = model_path.replace(".pt", ".engine")
        if default_output != output_path and os.path.exists(default_output):
            os.rename(default_output, output_path)
        print(f"TensorRT 引擎已导出: {output_path}")
    except Exception as e:
        print(f"TensorRT 导出失败 (可能未安装 TensorRT): {e}")
        print("请尝试: pip install tensorrt")
        print("或运行 export_to_onnx() 导出 ONNX 后手动转换为 TensorRT。")


def export_to_openvino(model_path: str, output_path: str = "../best_improved_openvino",
                       imgsz: int = 1280, half: bool = True):
    """
    导出 OpenVINO 格式（Intel 边缘设备）。
    """
    model = YOLO(model_path)
    model.export(
        format="openvino",
        imgsz=imgsz,
        half=half,
    )
    print(f"OpenVINO 模型已导出到: {output_path}_openvino_model/")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="模型导出工具")
    parser.add_argument("--model", type=str, default="../best_improved.pt", help="模型路径")
    parser.add_argument("--format", type=str, nargs="+",
                        default=["onnx", "engine", "openvino"],
                        choices=["onnx", "engine", "openvino"],
                        help="导出格式")
    parser.add_argument("--imgsz", type=int, default=1280, help="输入尺寸")
    parser.add_argument("--fp16", action="store_true", default=True, help="FP16 半精度")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"模型文件不存在: {args.model}")
        print("请先运行 train.py 训练模型，或使用已有 best.pt")
        return

    for fmt in args.format:
        print(f"\n导出 {fmt.upper()} 格式...")
        if fmt == "onnx":
            export_to_onnx(args.model, imgsz=args.imgsz, half=args.fp16)
        elif fmt == "engine":
            export_to_tensorrt(args.model, imgsz=args.imgsz, half=args.fp16)
        elif fmt == "openvino":
            export_to_openvino(args.model, imgsz=args.imgsz, half=args.fp16)


if __name__ == "__main__":
    main()
