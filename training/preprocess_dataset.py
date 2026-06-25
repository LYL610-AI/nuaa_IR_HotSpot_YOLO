"""预处理所有训练/验证图像，生成 YOLO 标准格式防御数据集（全局 Z-Score）"""
import cv2, os, shutil, sys, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.preprocess import (
    apply_robust_defense_array,
    compute_global_stats,
    set_global_stats,
    save_global_stats,
)

BASE = Path(__file__).resolve().parent.parent  # 项目根目录
DST = BASE / "dataset_defense"
STATS_PATH = DST / "global_stats.json"


def imread_cn(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_cn(path, img):
    cv2.imencode('.jpg', img)[1].tofile(str(path))


# ============================================================
# 第 1 步：计算训练集全局 μ/σ
# ============================================================
print("=" * 50)
print("Step 1: 计算全局 Z-Score 统计量 (Welford 在线算法)")
print("=" * 50)

train_images = sorted((BASE / "images" / "train").glob("*.jpg"))
stats = compute_global_stats(train_images)
set_global_stats(stats)           # 激活全局统计量
save_global_stats(stats, str(STATS_PATH))

print(f"  训练图: {stats['n_images']} 张")
print(f"  全局 L 均值 (μ): {stats['mean']:.2f}")
print(f"  全局 L 标准差 (σ): {stats['std']:.2f}")
print(f"  映射范围: [{stats['clip_range'][0]}σ, {stats['clip_range'][1]}σ] → [0, 255]")
print(f"  统计量已保存: {STATS_PATH}")

# ============================================================
# 第 2 步：预处理所有图像（使用全局 μ/σ）
# ============================================================
print("\n" + "=" * 50)
print("Step 2: 预处理数据集 (全局 Z-Score + CLAHE)")
print("=" * 50)

for split in ['train', 'val', 'val2', 'val3']:
    src_img = BASE / 'images' / split
    src_lbl = BASE / 'labels' / split
    dst_img = DST / 'images' / split
    dst_lbl = DST / 'labels' / split
    dst_img.mkdir(parents=True, exist_ok=True)

    has_labels = src_lbl.exists()
    if has_labels:
        dst_lbl.mkdir(parents=True, exist_ok=True)
        # 复制标注
        for f in src_lbl.glob('*.txt'):
            shutil.copy(f, dst_lbl / f.name)

    # 预处理图像（全局 Z-Score + CLAHE，无高斯去噪）
    imgs = sorted(src_img.glob('*.jpg'))
    ok = 0
    for f in imgs:
        img = imread_cn(f)
        if img is None:
            print(f'  SKIP: {f.name}')
            continue
        img_def = apply_robust_defense_array(
            img, enable_temp_norm=True, enable_clahe=True, enable_denoise=False)
        imwrite_cn(dst_img / f.name, img_def)
        ok += 1
    label_info = f' + {len(list(src_lbl.glob("*.txt")))} 标注' if has_labels else ' (无标注)'
    print(f'  {split}: {ok}/{len(imgs)} 张完成{label_info}')

# ============================================================
# 第 3 步：生成 YAML
# ============================================================
yaml_path = DST / 'dataset.yaml'
yaml_path.write_text(f'''path: {DST}
train: images/train
val: images/val
names:
  0: hotspot
nc: 1
''', encoding='utf-8')

for split in ['train', 'val', 'val2', 'val3']:
    n_img = len(list((DST / 'images' / split).glob('*.jpg')))
    n_lbl = len(list((DST / 'labels' / split).glob('*.txt'))) if (DST / 'labels' / split).exists() else 0
    print(f'  {split}: {n_img} images, {n_lbl} labels')

print(f'\nYAML: {yaml_path}')
print(f'Stats: {STATS_PATH}')
print('\n[OK] dataset_defense generation complete (global Z-Score + CLAHE, no Gaussian)')
