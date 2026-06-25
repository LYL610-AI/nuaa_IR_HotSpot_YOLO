"""
改进模型训练脚本
- YOLO11n-seg 轻量化骨干 (2.6M 参数 vs 原 10M)
- 红外专项数据增强（温度漂移/噪声/多尺度）
- 针对极小热斑目标的超参数优化
- 早停 + 自动保存最佳模型
"""

import os
import torch
from ultralytics import YOLO


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # 加载 YOLO11n-seg 预训练权重 (自动下载)
    print("\n加载 YOLO11n-seg 预训练权重...")
    model = YOLO("yolo11n-seg.pt")

    # 显示基础信息
    base_params = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"基础参数量: {base_params:.1f}M")

    # ================================================================
    # 训练配置
    # - 针对红外小目标优化
    # - 增强模拟不同物理环境
    # ================================================================
    print("\n开始训练...")
    results = model.train(
        data="../dataset.yaml",
        epochs=100,                  # 快速迭代
        imgsz=1280,
        batch=2,                     # RTX 4060 8GB 安全值
        workers=2,

        # 优化器 (AdamW 对小目标更友好)
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        warmup_momentum=0.8,

        # 数据增强 — 红外专项优化
        hsv_h=0.0,                   # 红外无色彩
        hsv_s=0.0,
        hsv_v=0.15,                  # 亮度变化 → 模拟温度漂移
        degrees=90,                  # 旋转 (无人机不同角度)
        translate=0.1,
        scale=0.5,                   # 大范围缩放 → 模拟不同飞行高度
        shear=2.0,
        perspective=0.0005,
        flipud=0.5,
        fliplr=0.5,
        mosaic=0.6,                  # Mosaic 增强小目标
        mixup=0.15,
        copy_paste=0.15,             # 扩充故障样本
        erasing=0.1,
        crop_fraction=1.0,

        # 分割配置
        overlap_mask=True,
        mask_ratio=4,

        # 训练控制
        patience=30,                 # 早停
        save=True,
        save_period=10,
        device=device,
        project="../runs/segment",
        name="train_improved",
        exist_ok=True,
        val=True,
        plots=True,                  # 生成训练曲线

        # 混合精度 (网络不稳定时关闭)
        amp=False,

        # 确定性
        deterministic=True,
        seed=42,

        # 日志
        verbose=True,
    )

    # 保存最佳模型
    best_path = "../best_improved.pt"
    model.save(best_path)
    print(f"\n训练完成！最佳模型已保存为 {best_path}")

    # 显示关键指标
    if hasattr(results, 'results_dict'):
        rd = results.results_dict
        print(f"\n最终验证指标:")
        print(f"  Box mAP@0.5:      {rd.get('metrics/mAP50(B)', 'N/A')}")
        print(f"  Box mAP@0.5:0.95: {rd.get('metrics/mAP50-95(B)', 'N/A')}")
        print(f"  Seg mAP@0.5:      {rd.get('metrics/mAP50(M)', 'N/A')}")
        print(f"  Seg mAP@0.5:0.95: {rd.get('metrics/mAP50-95(M)', 'N/A')}")

    return results


if __name__ == "__main__":
    main()
