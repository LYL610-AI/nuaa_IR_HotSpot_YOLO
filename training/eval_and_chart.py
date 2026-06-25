"""快速模型评估 + 图表生成 — 防御模型域内公平对比"""
import json, numpy as np, time, os, sys
from pathlib import Path
import torch
from ultralytics import YOLO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent  # 项目根目录
OUT = BASE / "comparison_charts"
OUT.mkdir(exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

for font in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    try:
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        break
    except: pass

MODELS = {
    "原始基准": {
        "path": str(BASE / "best.pt"),
        "data": str(BASE / "dataset.yaml"),
        "color": "#3498db",
    },
    "模型优化": {
        "path": str(BASE / "best_improved.pt"),
        "data": str(BASE / "dataset.yaml"),
        "color": "#27ae60",
    },
    "防御训练 v3": {
        "path": str(BASE / "best_defense_v3.pt"),
        "data": str(BASE / "dataset_defense/dataset.yaml"),   # 域内公平评估
        "data_cross": str(BASE / "dataset.yaml"),              # 跨域参考
        "color": "#e74c3c",
    },
}

print("Evaluating models (defense model in its training domain)...")
all_m = {}
for name, cfg in MODELS.items():
    print(f"  {name}...")
    if not os.path.exists(cfg["path"]):
        print(f"    SKIP: model not found at {cfg['path']}")
        continue
    model = YOLO(cfg["path"])
    # val (in-domain for defense, original for others)
    r = model.val(data=cfg["data"], imgsz=1280, device=DEVICE, verbose=False)
    # cross-domain for defense model
    r_cross = None
    if "data_cross" in cfg:
        r_cross = model.val(data=cfg["data_cross"], imgsz=1280, device=DEVICE, verbose=False)
    # speed
    dummy = torch.rand(1, 3, 1280, 1280).to(DEVICE)
    for _ in range(10): model.predict(dummy, verbose=False)
    if DEVICE == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50): model.predict(dummy, verbose=False)
    if DEVICE == "cuda": torch.cuda.synchronize()
    ms = (time.time() - t0) / 50 * 1000
    # info
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    size = os.path.getsize(cfg["path"]) / 1e6
    all_m[name] = {
        "box_p": round(float(r.box.mp), 4), "box_r": round(float(r.box.mr), 4),
        "box_mAP50": round(float(r.box.map50), 4), "box_mAP50_95": round(float(r.box.map), 4),
        "seg_p": round(float(r.seg.mp) if r.seg and r.seg.mp is not None else 0, 4),
        "seg_r": round(float(r.seg.mr) if r.seg and r.seg.mr is not None else 0, 4),
        "seg_mAP50": round(float(r.seg.map50) if r.seg is not None else 0, 4),
        "seg_mAP50_95": round(float(r.seg.map) if r.seg is not None else 0, 4),
        "params_M": round(params, 2), "size_MB": round(size, 1),
        "ms_per_img": round(ms, 1), "fps": round(1000/ms, 1),
    }
    # 跨域指标（防御模型在原始验证集上的表现）
    if r_cross is not None:
        all_m[name]["cross_box_mAP50"] = round(float(r_cross.box.map50), 4)
        all_m[name]["cross_seg_mAP50"] = round(float(r_cross.seg.map50) if r_cross.seg is not None else 0, 4)
    print(f"    Box mAP50={all_m[name]['box_mAP50']:.4f}  Seg mAP50={all_m[name]['seg_mAP50']:.4f}  {all_m[name]['ms_per_img']:.1f}ms")
    if r_cross is not None:
        print(f"    Cross-domain: Box mAP50={all_m[name]['cross_box_mAP50']:.4f}  Seg mAP50={all_m[name]['cross_seg_mAP50']:.4f}")

# Save JSON
(OUT / "all_metrics.json").write_text(json.dumps(all_m, indent=2, ensure_ascii=False), encoding="utf-8")

# ---- Charts ----
names = list(all_m.keys())
short = [n.replace(" v3", "").replace(" (YOLO11s-seg)", "") for n in names]  # dynamic labels
colors = [MODELS[n]["color"] for n in names if n in MODELS]
if len(colors) < len(names):
    colors = ["#3498db", "#27ae60", "#e74c3c"][:len(names)]

# 1. mAP comparison
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(4); w = 0.25
for i, n in enumerate(names):
    vals = [all_m[n][k] for k in ["box_mAP50", "box_mAP50_95", "seg_mAP50", "seg_mAP50_95"]]
    bars = ax.bar(x + i*w, vals, w, label=short[i], color=colors[i], edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x + w)
ax.set_xticklabels(["Box mAP@0.5", "Box mAP@0.5:0.95", "Seg mAP@0.5", "Seg mAP@0.5:0.95"])
ax.set_title("模型检测&分割 mAP 对比（防御模型域内评估）", fontsize=14, fontweight="bold")
ax.legend(); ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout(); plt.savefig(OUT/"box_map_comparison.png", dpi=150); plt.close()

# 2. Precision & Recall
fig, ax = plt.subplots(figsize=(12, 6))
for i, n in enumerate(names):
    vals = [all_m[n][k] for k in ["box_p", "box_r", "seg_p", "seg_r"]]
    bars = ax.bar(x + i*w, vals, w, label=short[i], color=colors[i], edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.002, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x + w)
ax.set_xticklabels(["Box Precision", "Box Recall", "Seg Precision", "Seg Recall"])
ax.set_title("三模型 Precision & Recall 对比", fontsize=14, fontweight="bold")
ax.legend(); ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout(); plt.savefig(OUT/"precision_recall_comparison.png", dpi=150); plt.close()

# 3. Speed & Size
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
x2 = np.arange(len(names))
# Speed
b1 = ax1.bar(x2 - 0.2, [all_m[n]["ms_per_img"] for n in names], 0.4, label="推理延迟 (ms)", color="#e74c3c")
b2 = ax1.bar(x2 + 0.2, [all_m[n]["fps"] for n in names], 0.4, label="FPS", color="#3498db")
for b, v in zip(b1, [all_m[n]["ms_per_img"] for n in names]): ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
for b, v in zip(b2, [all_m[n]["fps"] for n in names]): ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
ax1.set_xticks(x2); ax1.set_xticklabels(short); ax1.set_title("推理速度"); ax1.legend(fontsize=8)
# Size
b3 = ax2.bar(x2 - 0.2, [all_m[n]["size_MB"] for n in names], 0.4, label="模型大小 (MB)", color="#f39c12")
b4 = ax2.bar(x2 + 0.2, [all_m[n]["params_M"] for n in names], 0.4, label="参数量 (M)", color="#9b59b6")
for b, v in zip(b3, [all_m[n]["size_MB"] for n in names]): ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
for b, v in zip(b4, [all_m[n]["params_M"] for n in names]): ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
ax2.set_xticks(x2); ax2.set_xticklabels(short); ax2.set_title("模型规格"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT/"speed_size_comparison.png", dpi=150); plt.close()

# 4. Radar
dims = ["Box\nmAP@0.5", "Box\nmAP@0.5:0.95", "Seg\nmAP@0.5", "Seg\nmAP@0.5:0.95", "Box\nPrecision", "Box\nRecall"]
keys = ["box_mAP50", "box_mAP50_95", "seg_mAP50", "seg_mAP50_95", "box_p", "box_r"]
angles = np.linspace(0, 2*np.pi, len(dims), endpoint=False).tolist() + [0]
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
for i, n in enumerate(names):
    vals = [all_m[n][k] / max(all_m[nn][k] for nn in names) for k in keys] + [all_m[n][keys[0]] / max(all_m[nn][keys[0]] for nn in names)]
    ax.fill(angles, vals, alpha=0.1, color=colors[i])
    ax.plot(angles, vals, "o-", linewidth=2, label=short[i], color=colors[i], markersize=6)
ax.set_xticks(angles[:-1]); ax.set_xticklabels(dims); ax.set_title("综合能力雷达图 (归一化)", fontsize=14, fontweight="bold", pad=25)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
plt.tight_layout(); plt.savefig(OUT/"radar_comparison.png", dpi=150); plt.close()

# 5. Detection test (val2, val3) — defense model uses preprocessed images
sys.path.insert(0, str(BASE))
from utils.preprocess import apply_robust_defense_array, load_global_stats
# 加载全局统计量用于推理时预处理
stats_path = BASE / "dataset_defense/global_stats.json"
if stats_path.exists():
    load_global_stats(str(stats_path))

for test_name, test_dir in [("val2", "images/val2"), ("val3", "images/val3")]:
    for n in names:
        model = YOLO(MODELS[n]["path"])
        imgs = sorted((BASE / test_dir).glob("*.jpg"))
        dets = []
        for p in imgs:
            img_path = str(p)
            # 防御模型：对测试图也做预处理（与训练域一致）
            if "data_cross" in MODELS.get(n, {}):
                import cv2
                img = cv2.imread(img_path)
                if img is not None:
                    img = apply_robust_defense_array(img, enable_temp_norm=True, enable_clahe=True, enable_denoise=False)
                    cv2.imwrite("temp_eval_defense.jpg", img)
                    img_path = "temp_eval_defense.jpg"
            r = model.predict(img_path, conf=0.25, verbose=False)[0]
            dets.append(len(r.boxes or []))
        all_m[n][f"{test_name}_avg"] = round(np.mean(dets), 1) if dets else 0
        all_m[n][f"{test_name}_empty"] = sum(1 for d in dets if d == 0)
        print(f"  {n} × {test_name}: avg={all_m[n][f'{test_name}_avg']}/img, empty={all_m[n][f'{test_name}_empty']}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, tn in zip(axes, ["val2", "val3"]):
    vals = [all_m[n][f"{tn}_avg"] for n in names]
    ax.bar(short, vals, color=colors)
    for i, v in enumerate(vals): ax.text(i, v+0.05, str(v), ha="center", fontweight="bold")
    ax.set_title(f"{tn} 平均检出/图"); ax.grid(axis="y", alpha=0.2)
plt.tight_layout(); plt.savefig(OUT/"detection_test_comparison.png", dpi=150); plt.close()

# Save updated JSON
(OUT / "all_metrics.json").write_text(json.dumps(all_m, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nCharts saved to {OUT}/")
for p in sorted(OUT.glob("*.png")): print(f"  {p.name}")
# cleanup temp file
temp_eval = Path("temp_eval_defense.jpg")
if temp_eval.exists(): temp_eval.unlink()
print("Done!")
