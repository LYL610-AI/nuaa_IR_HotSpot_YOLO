"""
防御模型 v3 训练脚本 — 五项改进全部落地:
1. 全局 Z-Score (保留跨图温度差异)
2. 去掉高斯去噪 (保留小目标边界)
3. Mosaic 0.6 → 0.3 (减少与逐图归一化的冲突)
4. 两阶段训练 (预处理图 → 原始图微调)
5. 公平评估 (防御模型在预处理验证集上评估)
"""

import os, sys, json
from pathlib import Path
import torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from utils.preprocess import load_global_stats

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ============================================================
    # 加载全局统计量
    # ============================================================
    STATS_PATH = BASE / "dataset_defense" / "global_stats.json"
    if STATS_PATH.exists():
        stats = load_global_stats(str(STATS_PATH))
        print(f"Global stats: μ={stats['mean']:.1f}, σ={stats['std']:.1f}")

    # ============================================================
    # 通用训练参数（与改进模型一致）
    # ============================================================
    COMMON_ARGS = dict(
        epochs=100, imgsz=1280, batch=2, workers=2,
        optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005,
        cos_lr=True, warmup_epochs=3, warmup_momentum=0.8,
        hsv_h=0, hsv_s=0, hsv_v=0.15,
        degrees=90, translate=0.1, scale=0.5, shear=2.0, perspective=0.0005,
        flipud=0.5, fliplr=0.5,
        mixup=0.15, copy_paste=0.15, erasing=0.1,
        overlap_mask=True, mask_ratio=4,
        patience=30, save=True, save_period=10,
        close_mosaic=10,
        device=device, val=True, plots=True, amp=False,
        deterministic=True, seed=42, verbose=True,
    )

    # ============================================================
    # Stage 1: 在预处理数据集上训练（Mosaic=0.3）
    # ============================================================
    print("\n" + "=" * 60)
    print("Stage 1/2: Train on preprocessed data (Mosaic=0.3)")
    print("=" * 60)

    model = YOLO(str(BASE / "training/yolo11n-seg.pt"))

    results_s1 = model.train(
        data=str(BASE / "dataset_defense/dataset.yaml"),
        mosaic=0.3,                # 关键修改: 0.6 → 0.3
        project=str(BASE / "runs/segment"),
        name="train_defense_v3_stage1",
        exist_ok=True,
        **COMMON_ARGS,
    )

    # 保存 Stage 1 最佳模型
    stage1_best = BASE / "best_defense_v3_stage1.pt"
    model.save(str(stage1_best))
    print(f"\nStage 1 best model saved: {stage1_best}")

    # ============================================================
    # Stage 2: 在原始数据集上微调（小学习率，让模型学习跨域不变特征）
    # ============================================================
    print("\n" + "=" * 60)
    print("Stage 2/2: Fine-tune on original data (lr=0.0001)")
    print("=" * 60)

    # 重新加载 Stage 1 最佳权重
    model = YOLO(str(stage1_best))

    results_s2 = model.train(
        data=str(BASE / "dataset.yaml"),
        epochs=30,                 # 短时微调
        lr0=0.0001,                # 小学习率，避免灾难性遗忘
        lrf=0.001,
        mosaic=0.3,                # 保持一致
        project=str(BASE / "runs/segment"),
        name="train_defense_v3_stage2",
        exist_ok=True,
        **{k: v for k, v in COMMON_ARGS.items()
           if k not in ('epochs', 'lr0', 'lrf')},
    )

    # 保存最终模型
    final_best = BASE / "best_defense_v3.pt"
    model.save(str(final_best))
    print(f"\nFinal model saved: {final_best}")

    # ============================================================
    # 公平评估: 在预处理验证集上评估（与训练域一致）
    # ============================================================
    print("\n" + "=" * 60)
    print("Evaluation: Defense model on preprocessed val set (in-domain)")
    print("=" * 60)

    model = YOLO(str(final_best))
    r_defense = model.val(
        data=str(BASE / "dataset_defense/dataset.yaml"),
        imgsz=1280, device=device, verbose=False,
    )

    # 同时评估在原始验证集上的表现（跨域对比）
    print("\n--- Cross-domain: Defense model on original val set ---")
    r_orig = model.val(
        data=str(BASE / "dataset.yaml"),
        imgsz=1280, device=device, verbose=False,
    )

    # 汇总
    metrics = {
        "stage1_box_mAP50": round(float(results_s1.results_dict.get('metrics/mAP50(B)', 0)), 4),
        "stage2_box_mAP50": round(float(results_s2.results_dict.get('metrics/mAP50(B)', 0)), 4),
        "final_box_mAP50_defense_val": round(float(r_defense.box.map50), 4),
        "final_box_mAP50_original_val": round(float(r_orig.box.map50), 4),
        "final_seg_mAP50_defense_val": round(float(r_defense.seg.map50) if r_defense.seg is not None else 0, 4),
        "final_seg_mAP50_original_val": round(float(r_orig.seg.map50) if r_orig.seg is not None else 0, 4),
    }

    print("\n" + "=" * 60)
    print("Training Complete — Metrics Summary")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # 保存指标
    (BASE / "comparison_charts").mkdir(exist_ok=True)
    (BASE / "comparison_charts/defense_v3_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n[Done] Model: {final_best}")
    print(f"[Done] Metrics: comparison_charts/defense_v3_metrics.json")


if __name__ == "__main__":
    main()
