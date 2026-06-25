"""
红外光伏图像专项数据增强

针对无人机红外巡检场景，模拟不同物理环境下的成像变化：
- 温度漂移（不同时段/天气）
- 传感器噪声（不同飞行高度）
- 几何变换（不同飞行角度）
- Copy-Paste（扩充故障样本）

所有增强函数兼容 YOLO 的 Albumentations 集成方式，
也可作为独立预处理管线使用。
"""

import cv2
import numpy as np
import random
from typing import Tuple, List, Optional


class ThermalAugmentation:
    """
    红外专项增强管线。
    使用方法:
        aug = ThermalAugmentation()
        augmented_img, labels = aug(image, labels)
    labels 为 YOLO 分割格式的归一化多边形列表。
    """

    def __init__(
        self,
        temp_drift_range: Tuple[int, int] = (-15, 15),
        temp_scale_range: Tuple[float, float] = (0.8, 1.2),
        noise_std_range: Tuple[float, float] = (0.005, 0.03),
        blur_kernel_range: Tuple[int, int] = (1, 5),
        flip_prob: float = 0.5,
        rotate_prob: float = 0.3,
        copy_paste_prob: float = 0.2,
    ):
        self.temp_drift_range = temp_drift_range
        self.temp_scale_range = temp_scale_range
        self.noise_std_range = noise_std_range
        self.blur_kernel_range = blur_kernel_range
        self.flip_prob = flip_prob
        self.rotate_prob = rotate_prob
        self.copy_paste_prob = copy_paste_prob

    def __call__(self, img: np.ndarray, labels: Optional[np.ndarray] = None):
        img = img.astype(np.float32) / 255.0

        # 1. 温度漂移模拟
        if random.random() < 0.7:
            drift = random.uniform(*self.temp_drift_range) / 255.0
            img = img + drift

        # 2. 温度缩放（对比度）
        if random.random() < 0.5:
            scale = random.uniform(*self.temp_scale_range)
            img = img * scale

        # 3. 高斯噪声
        if random.random() < 0.6:
            noise_std = random.uniform(*self.noise_std_range)
            noise = np.random.normal(0, noise_std, img.shape)
            img = img + noise

        # 4. 模糊（模拟运动模糊/离焦）
        if random.random() < 0.3:
            ksize = random.randrange(*self.blur_kernel_range)
            if ksize % 2 == 0:
                ksize += 1
            img_uint8 = np.clip(img * 255, 0, 255).astype(np.uint8)
            img_uint8 = cv2.GaussianBlur(img_uint8, (ksize, ksize), 0)
            img = img_uint8.astype(np.float32) / 255.0

        img = np.clip(img, 0, 1)

        # 5. 几何变换应用于图像和标签
        if labels is not None and len(labels) > 0:
            img, labels = self._geometric_augment(img, labels)

        img = (img * 255).astype(np.uint8)
        return img, labels

    def _geometric_augment(self, img: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]

        # 水平翻转
        if random.random() < self.flip_prob:
            img = img[:, ::-1, :] if img.ndim == 3 else img[:, ::-1]
            if labels is not None:
                for i in range(len(labels)):
                    labels[i][0][1::2] = 1 - labels[i][0][1::2]  # 仅镜像 x 坐标
                    # labels 格式: [[[x1,y1, x2,y2, ...]], class_id] (需要适配实际格式)
                    # 简化: 仅处理多边形坐标
                    coords = labels[i][1:]  # 跳过 class_id
                    for j in range(0, len(coords), 2):
                        coords[j] = 1.0 - coords[j]

        # 90度旋转
        if random.random() < self.rotate_prob:
            k = random.choice([1, 3])  # 90° 或 270°
            img = np.rot90(img, k)
            # 旋转标签
            if labels is not None:
                for i in range(len(labels)):
                    coords = labels[i][1:]
                    for _ in range(k):
                        new_coords = []
                        for j in range(0, len(coords), 2):
                            x, y = coords[j], coords[j + 1]
                            new_coords.extend([1.0 - y, x])
                        coords = new_coords
                    for j in range(len(coords)):
                        labels[i][j + 1] = coords[j]

        return img, labels


def copy_paste_augment(img: np.ndarray, mask: np.ndarray, num_pastes: int = 2) -> np.ndarray:
    """
    Copy-Paste 增强: 从 mask 中随机提取故障区域，粘贴到图像其他区域。
    有效扩充稀少的故障样本。

    Args:
        img: 原始图像 (H, W, C), uint8
        mask: 分割掩码 (H, W), uint8 (0/255)
        num_pastes: 每个图像粘贴的最大次数
    Returns:
        augmented image
    """
    h, w = img.shape[:2]
    result = img.copy()
    mask_bin = (mask > 0).astype(np.uint8)

    # 找连通域
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) < 2:
        return result

    paste_count = min(num_pastes, len(contours))
    for _ in range(paste_count):
        cnt = random.choice(contours)
        x, y, bw, bh = cv2.boundingRect(cnt)

        if bw < 5 or bh < 5:
            continue

        # 提取故障区域
        roi_img = img[y:y + bh, x:x + bw].copy()
        roi_mask = mask_bin[y:y + bh, x:x + bw]

        # 随机粘贴位置（避免覆盖原区域）
        new_x = random.randint(0, w - bw - 1)
        new_y = random.randint(0, h - bh - 1)

        # Alpha 融合
        alpha = roi_mask.astype(np.float32) / 255.0
        alpha = np.expand_dims(alpha, -1) if result.ndim == 3 else alpha

        result[new_y:new_y + bh, new_x:new_x + bw] = (
            alpha * roi_img + (1 - alpha) * result[new_y:new_y + bh, new_x:new_x + bw]
        ).astype(np.uint8)

    return result


def create_yolo_augmentation_config() -> dict:
    """
    生成与 ultralytics YOLO 兼容的 Albumentations 增强配置。
    可直接传入 model.train(augment=...) 或写入 dataset.yaml。
    """
    return {
        "hsv_h": 0.0,       # 红外无色彩，关闭色调调整
        "hsv_s": 0.0,        # 关闭饱和度调整
        "hsv_v": 0.1,        # 亮度小幅调整（模拟温度变化）
        "degrees": 90,       # 旋转角度
        "translate": 0.1,    # 平移
        "scale": 0.3,        # 缩放（模拟不同飞行高度）
        "shear": 2.0,        # 剪切
        "perspective": 0.0,  # 透视变换
        "flipud": 0.5,       # 垂直翻转
        "fliplr": 0.5,       # 水平翻转
        "mosaic": 0.5,       # Mosaic 增强
        "mixup": 0.1,        # MixUp 增强
        "copy_paste": 0.1,   # Copy-Paste 增强
        "erasing": 0.1,      # 随机擦除
        "crop_fraction": 1.0,
    }
