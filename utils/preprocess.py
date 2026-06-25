"""
二层抗干扰预处理管线:
1. 全局 Z-Score 温度归一化（基于全数据集统计量，保留跨图温度差异）
2. 多尺度 CLAHE 对比度增强
(已移除高斯滤波去噪 — 对小目标分割精度有负面影响)

使用方式:
  # 训练前先计算全局统计量
  from utils.preprocess import compute_global_stats, set_global_stats
  stats = compute_global_stats(train_image_paths)
  set_global_stats(stats)

  # 之后 normalize_temperature 自动使用全局 μ/σ
  img_norm = normalize_temperature(img)
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple


# ============================================================
# 全局统计量（惰性加载）
# ============================================================
_global_stats: Optional[dict] = None


def set_global_stats(stats: dict):
    """设置全局 Z-Score 统计量。"""
    global _global_stats
    _global_stats = stats


def get_global_stats() -> Optional[dict]:
    """获取当前全局统计量。"""
    return _global_stats


def save_global_stats(stats: dict, path: str):
    """将统计量保存为 JSON。"""
    Path(path).write_text(json.dumps(stats, indent=2), encoding="utf-8")


def load_global_stats(path: str) -> dict:
    """从 JSON 加载统计量并激活。"""
    stats = json.loads(Path(path).read_text(encoding="utf-8"))
    set_global_stats(stats)
    return stats


def compute_global_stats(image_paths: list) -> dict:
    """
    遍历所有训练图像，计算 L 通道的全局 μ 和 σ。
    使用 Welford 在线算法避免内存溢出。

    参数:
        image_paths: 训练图像路径列表
    返回:
        {"mean": float, "std": float, "n_images": int, "clip_range": [low, high]}
    """
    n = 0
    mean = 0.0
    m2 = 0.0

    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)

        # Welford 在线更新
        for pixel in l_channel.flat:
            n += 1
            delta = pixel - mean
            mean += delta / n
            delta2 = pixel - mean
            m2 += delta * delta2

    if n == 0:
        return {"mean": 128.0, "std": 64.0, "n_images": 0, "clip_range": [0, 255]}

    std = np.sqrt(m2 / n)
    return {
        "mean": round(float(mean), 4),
        "std": round(float(std), 4),
        "n_images": len(image_paths),
        "clip_range": [-2, 2],          # ±2σ
        "scale_factor": round(255.0 / 4, 4),  # 63.75
    }


# ============================================================
# 归一化
# ============================================================

def normalize_temperature(img: np.ndarray,
                          global_mean: Optional[float] = None,
                          global_std: Optional[float] = None) -> np.ndarray:
    """
    Z-Score 温度归一化。
    - 如果提供 global_mean/global_std，使用全局统计量（保留跨图温度差异）
    - 否则回退到逐图统计（向后兼容）
    - 如果通过 set_global_stats() 设置了全局统计量，自动使用

    img: BGR 或灰度图像 (H, W, C) 或 (H, W), uint8
    返回: 归一化后的 uint8 图像
    """
    # 优先使用显式参数，其次使用全局统计量
    stats = _global_stats
    if global_mean is not None and global_std is not None:
        mean, std = global_mean, global_std
    elif stats is not None:
        mean, std = stats["mean"], stats["std"]
    else:
        # 回退：逐图计算
        if img.ndim == 3:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            mean, std = lab[:, :, 0].astype(np.float32).mean(), lab[:, :, 0].astype(np.float32).std()
        else:
            mean, std = img.astype(np.float32).mean(), img.astype(np.float32).std()

    if std < 1e-6:
        std = 1.0

    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)
        l_norm = (l_channel - mean) / std
        l_norm = np.clip((l_norm + 2) * 63.75, 0, 255).astype(np.uint8)
        lab[:, :, 0] = l_norm
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        img_f = img.astype(np.float32)
        img_norm = (img_f - mean) / std
        img_norm = np.clip((img_norm + 2) * 63.75, 0, 255).astype(np.uint8)
        return img_norm


# ============================================================
# CLAHE & Denoise
# ============================================================

def multi_scale_clahe(img: np.ndarray) -> np.ndarray:
    """
    多尺度 CLAHE：三个 clipLimit + 三个 tileGridSize 并行处理，中值融合。
    """
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
    else:
        l_channel = img

    clip_limits = [1.0, 1.5, 2.0]
    tile_sizes = [(4, 4), (8, 8), (16, 16)]

    enhanced_channels = []
    for clip_limit in clip_limits:
        for tile_size in tile_sizes:
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
            enhanced_channels.append(clahe.apply(l_channel))

    fused = np.median(np.stack(enhanced_channels, axis=0), axis=0).astype(np.uint8)

    if img.ndim == 3:
        return cv2.cvtColor(cv2.merge([fused, a, b]), cv2.COLOR_LAB2BGR)
    else:
        return fused


def denoise_gaussian(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """轻量高斯滤波，去除红外传感器高频噪点。"""
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


# ============================================================
# 完整管线
# ============================================================

def apply_robust_defense(img_path: str, enable_temp_norm: bool = True,
                         enable_clahe: bool = True, enable_denoise: bool = False) -> str:
    """
    完整的抗干扰防御管线。
    参数:
        img_path: 输入图像路径
        enable_temp_norm: 是否开启温度归一化
        enable_clahe: 是否开启多尺度 CLAHE
        enable_denoise: 是否开启高斯去噪（默认关闭）
    返回: 处理后图像的临时路径
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {img_path}")

    if enable_temp_norm:
        img = normalize_temperature(img)

    if enable_clahe:
        img = multi_scale_clahe(img)

    if enable_denoise:
        img = denoise_gaussian(img, kernel_size=3)

    temp_path = "temp_robust_defense.jpg"
    cv2.imwrite(temp_path, img)
    return temp_path


def apply_robust_defense_array(img: np.ndarray, enable_temp_norm: bool = True,
                               enable_clahe: bool = True, enable_denoise: bool = False) -> np.ndarray:
    """与 apply_robust_defense 相同，但接收/返回 numpy 数组。"""
    if enable_temp_norm:
        img = normalize_temperature(img)
    if enable_clahe:
        img = multi_scale_clahe(img)
    if enable_denoise:
        img = denoise_gaussian(img, kernel_size=3)
    return img
