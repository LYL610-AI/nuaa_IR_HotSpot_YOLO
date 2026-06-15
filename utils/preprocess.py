"""
三层抗干扰预处理管线:
1. 自适应温度归一化 (Z-Score per-image)
2. 多尺度 CLAHE 对比度增强
3. 高斯滤波去噪
"""

import cv2
import numpy as np


def normalize_temperature(img: np.ndarray) -> np.ndarray:
    """
    逐图 Z-Score 归一化，消除不同时间/天气下的绝对温度偏差。
    img: BGR 或灰度图像 (H, W, C) 或 (H, W), uint8
    返回: 归一化后的 uint8 图像
    """
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0].astype(np.float32)
        mean, std = l_channel.mean(), l_channel.std()
        if std < 1e-6:
            std = 1.0
        l_norm = (l_channel - mean) / std
        # 映射回 [0, 255]
        l_norm = np.clip((l_norm + 2) * 63.75, 0, 255).astype(np.uint8)
        lab[:, :, 0] = l_norm
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        img_f = img.astype(np.float32)
        mean, std = img_f.mean(), img_f.std()
        if std < 1e-6:
            std = 1.0
        img_norm = (img_f - mean) / std
        img_norm = np.clip((img_norm + 2) * 63.75, 0, 255).astype(np.uint8)
        return img_norm


def multi_scale_clahe(img: np.ndarray) -> np.ndarray:
    """
    多尺度 CLAHE：三个 clipLimit + 三个 tileGridSize 并行处理，加权融合。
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

    # 取多尺度的中值融合
    fused = np.median(np.stack(enhanced_channels, axis=0), axis=0).astype(np.uint8)

    if img.ndim == 3:
        return cv2.cvtColor(cv2.merge([fused, a, b]), cv2.COLOR_LAB2BGR)
    else:
        return fused


def denoise_gaussian(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """轻量高斯滤波，去除红外传感器高频噪点。"""
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


def apply_robust_defense(img_path: str, enable_temp_norm: bool = True,
                         enable_clahe: bool = True, enable_denoise: bool = True) -> str:
    """
    完整的抗干扰防御管线。
    参数:
        img_path: 输入图像路径
        enable_temp_norm: 是否开启温度归一化
        enable_clahe: 是否开启多尺度 CLAHE
        enable_denoise: 是否开启高斯去噪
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
                               enable_clahe: bool = True, enable_denoise: bool = True) -> np.ndarray:
    """与 apply_robust_defense 相同，但接收/返回 numpy 数组。"""
    if enable_temp_norm:
        img = normalize_temperature(img)
    if enable_clahe:
        img = multi_scale_clahe(img)
    if enable_denoise:
        img = denoise_gaussian(img, kernel_size=3)
    return img
