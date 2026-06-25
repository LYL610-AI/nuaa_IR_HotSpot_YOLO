"""
模型评估与对比脚本
- 在验证集上评估新旧模型
- 生成对比报告
- 鲁棒性测试（噪声/亮度/模糊/分辨率）
"""

import os
import time
import torch
import numpy as np
import cv2
from ultralytics import YOLO
from pathlib import Path


def evaluate_model(model_path: str, data_yaml: str = "../dataset.yaml",
                   imgsz: int = 1280, device: str = "cuda") -> dict:
    """在验证集上评估模型并返回指标。"""
    model = YOLO(model_path)
    results = model.val(data=data_yaml, imgsz=imgsz, device=device, verbose=True)
    return {
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "seg_map50": float(results.seg.map50) if results.seg is not None else 0.0,
        "seg_map50_95": float(results.seg.map) if results.seg is not None else 0.0,
    }


def measure_inference_speed(model_path: str, imgsz: int = 1280,
                            device: str = "cuda", warmup: int = 10, iters: int = 100) -> dict:
    """测量推理速度。"""
    model = YOLO(model_path)
    dummy_input = torch.randn(1, 3, imgsz, imgsz).to(device)

    # Warmup
    for _ in range(warmup):
        model.predict(dummy_input, imgsz=imgsz, device=device, verbose=False)

    # 计时
    start = time.time()
    for _ in range(iters):
        model.predict(dummy_input, imgsz=imgsz, device=device, verbose=False)
    elapsed = time.time() - start

    fps = iters / elapsed
    ms_per_img = (elapsed / iters) * 1000

    return {"fps": fps, "ms_per_img": ms_per_img}


def get_model_info(model_path: str) -> dict:
    """获取模型参数量和大小。"""
    model = YOLO(model_path)
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)

    # 估算 GFLOPs (仅 CNN 部分)
    try:
        from thop import profile
        dummy_input = torch.randn(1, 3, 1280, 1280)
        flops, _ = profile(model.model, inputs=(dummy_input,), verbose=False)
        gflops = flops / 1e9
    except ImportError:
        gflops = 0.0

    return {
        "params_M": total_params / 1e6,
        "trainable_M": trainable_params / 1e6,
        "file_size_MB": file_size_mb,
        "GFLOPs": gflops,
    }


# ============================================================
# 鲁棒性测试
# ============================================================

def test_robustness(model_path: str, image_dir: str, device: str = "cuda") -> dict:
    """
    在验证集上施加不同扰动，检测模型鲁棒性。
    """
    model = YOLO(model_path)
    image_files = list(Path(image_dir).glob("*.jpg"))
    if not image_files:
        return {}

    def eval_with_transform(transform_fn):
        results = {"total_objects": 0, "detected": 0, "count": 0}
        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            perturbed = transform_fn(img)
            temp_path = "temp_robust_test.jpg"
            cv2.imwrite(temp_path, perturbed)
            r = model.predict(temp_path, verbose=False)[0]
            num_detected = len(r.boxes) if r.boxes is not None else 0
            results["total_objects"] += 1
            results["detected"] += 1 if num_detected > 0 else 0
            results["count"] += 1
        if os.path.exists(temp_path):
            os.remove(temp_path)
        if results["count"] == 0:
            return {}
        return {
            "detection_rate": results["detected"] / results["count"] if results["count"] else 0,
        }

    # 测试项
    tests = {
        "clean": lambda x: x,
        "noise_001": lambda x: (x.astype(np.float32) + np.random.normal(0, 0.01 * 255, x.shape)).clip(0, 255).astype(np.uint8),
        "noise_003": lambda x: (x.astype(np.float32) + np.random.normal(0, 0.03 * 255, x.shape)).clip(0, 255).astype(np.uint8),
        "brightness_plus": lambda x: cv2.convertScaleAbs(x, alpha=1.0, beta=30),
        "brightness_minus": lambda x: cv2.convertScaleAbs(x, alpha=1.0, beta=-30),
        "blur_3x3": lambda x: cv2.GaussianBlur(x, (3, 3), 0),
        "blur_5x5": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
        "resize_640": lambda x: cv2.resize(cv2.resize(x, (640, 640)), (1280, 1280)),
    }

    results = {}
    for name, fn in tests.items():
        results[name] = eval_with_transform(fn)
    return results


# ============================================================
# 主函数
# ============================================================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}\n")

    # 模型路径
    old_model = "../best.pt"
    new_model = "../best_improved.pt"

    # 检查新模型是否存在
    if not os.path.exists(new_model):
        print(f"新模型 {new_model} 不存在，仅评估旧模型")
        models = {"best.pt (YOLO11s-seg)": old_model}
    else:
        models = {
            "best.pt (YOLO11s-seg)": old_model,
            "best_improved.pt (改进版)": new_model,
        }

    print("=" * 70)
    print("1. 模型基本信息对比")
    print("=" * 70)
    for name, path in models.items():
        info = get_model_info(path)
        print(f"\n{name}:")
        print(f"  参数量: {info['params_M']:.2f}M")
        print(f"  文件大小: {info['file_size_MB']:.2f}MB")
        if info['GFLOPs'] > 0:
            print(f"  GFLOPs: {info['GFLOPs']:.2f}")

    print("\n" + "=" * 70)
    print("2. 验证集精度对比 (mAP)")
    print("=" * 70)
    for name, path in models.items():
        metrics = evaluate_model(path, device=device)
        print(f"\n{name}:")
        print(f"  Box mAP@0.5:    {metrics['mAP50']:.4f}")
        print(f"  Box mAP@0.5:0.95: {metrics['mAP50_95']:.4f}")
        print(f"  Precision:      {metrics['precision']:.4f}")
        print(f"  Recall:         {metrics['recall']:.4f}")
        print(f"  Seg mAP@0.5:    {metrics['seg_map50']:.4f}")
        print(f"  Seg mAP@0.5:0.95: {metrics['seg_map50_95']:.4f}")

    print("\n" + "=" * 70)
    print("3. 推理速度对比")
    print("=" * 70)
    for name, path in models.items():
        speed = measure_inference_speed(path, device=device)
        print(f"\n{name}:")
        print(f"  FPS: {speed['fps']:.2f}")
        print(f"  每图耗时: {speed['ms_per_img']:.2f} ms")

    print("\n" + "=" * 70)
    print("4. 鲁棒性测试 (val 集)")
    print("=" * 70)
    for name, path in models.items():
        print(f"\n{name}:")
        robust = test_robustness(path, "../images/val", device=device)
        for test_name, result in robust.items():
            rate = result.get("detection_rate", 0) * 100
            print(f"  {test_name:20s}: 检出率 {rate:.1f}%")


if __name__ == "__main__":
    main()
