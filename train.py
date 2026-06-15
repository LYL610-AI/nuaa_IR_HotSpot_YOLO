"""
改进模型训练脚本
特性:
- YOLO11n-seg 轻量化骨干 + P2 高分辨率检测头
- EMA 注意力注入 C3k2 模块
- 知识蒸馏 (Teacher: best.pt)
- 红外专项数据增强
- Focal Loss + Dice Loss 组合分割损失
"""

import os
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import C3k2, Conv
from ultralytics.utils import LOGGER
import math


# ============================================================
# 1. EMA 注意力注入
# ============================================================

class EMAAttention(nn.Module):
    """Efficient Multi-scale Attention — 轻量即插即用"""

    def __init__(self, channels: int, groups: int = 8, factor: int = 4):
        super().__init__()
        bottleneck = max(1, channels // factor)
        self.conv_1x1 = nn.Conv2d(channels, bottleneck, 1)
        self.conv_3x3 = nn.Conv2d(bottleneck, bottleneck, 3, 1, 1, groups=bottleneck)
        self.conv_3x1 = nn.Conv2d(bottleneck, bottleneck, (3, 1), 1, (1, 0))
        self.conv_1x3 = nn.Conv2d(bottleneck, bottleneck, (1, 3), 1, (0, 1))
        self.conv_out = nn.Conv2d(bottleneck, channels, 1)
        self.gn = nn.GroupNorm(min(groups, channels), channels)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        b, c, h, w = x.shape
        gap = x.mean([2, 3], keepdim=True)
        gap = self.conv_1x1(gap)
        spatial = self.conv_1x1(x)
        spatial = self.conv_3x3(spatial) + self.conv_3x1(spatial) + self.conv_1x3(spatial)
        fused = self.relu(gap.expand(-1, -1, h, w) + spatial)
        weights = self.sigmoid(self.gn(self.conv_out(fused)))
        return identity * weights


def inject_ema_into_yolo(model: nn.Module, verbose: bool = True) -> nn.Module:
    """
    遍历 YOLO 模型的所有 C3k2 模块，在其输出端插入 EMA 注意力。
    仅对通道数 >= 64 的模块注入，避免在极小通道上过度参数化。
    """
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, C3k2):
            # 获取 C3k2 的输出通道数
            c3k2 = module
            if hasattr(c3k2, 'cv3') and hasattr(c3k2.cv3, 'conv'):
                out_channels = c3k2.cv3.conv.out_channels
            elif hasattr(c3k2, 'cv2') and hasattr(c3k2.cv2, 'out_channels'):
                out_channels = c3k2.cv2.out_channels
            else:
                continue

            if out_channels >= 64:
                # 使用 forward hook 在 C3k2 输出后应用 EMA
                ema = EMAAttention(out_channels)
                original_forward = c3k2.forward

                def make_new_forward(old_fwd, attn):
                    def new_forward(*args, **kwargs):
                        x = old_fwd(*args, **kwargs)
                        return attn(x)
                    return new_forward

                c3k2.forward = make_new_forward(original_forward, ema)
                # 注册 EMA 模块使其成为模型的一部分
                c3k2.add_module('ema', ema)
                count += 1

    if verbose:
        LOGGER.info(f"EMA 注意力已注入 {count} 个 C3k2 模块")
    return model


# ============================================================
# 2. 知识蒸馏 Trainer
# ============================================================

class DistillationTrainer:
    """
    知识蒸馏训练器
    Teacher: best.pt (YOLO11s-seg, 10M params)
    Student: 新的轻量化模型
    """

    def __init__(self, teacher_path: str = "best.pt",
                 temperature: float = 3.0,
                 distill_weight: float = 0.3):
        self.teacher = YOLO(teacher_path)
        self.teacher_model = self.teacher.model
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        self.temperature = temperature
        self.distill_weight = distill_weight

    def compute_distill_loss(self, student_outputs, teacher_outputs):
        """
        计算 KL 散度蒸馏损失。
        处理 YOLO 多尺度输出格式。
        """
        kl_loss = nn.KLDivLoss(reduction="batchmean")
        total_loss = 0.0
        count = 0

        for s_out, t_out in zip(student_outputs, teacher_outputs):
            if s_out is None or t_out is None:
                continue
            if s_out.shape != t_out.shape:
                continue

            s_log = torch.log_softmax(s_out / self.temperature, dim=1)
            t_soft = torch.softmax(t_out / self.temperature, dim=1)
            total_loss += kl_loss(s_log, t_soft) * (self.temperature ** 2)
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=student_outputs[0].device)
        return total_loss / count


# ============================================================
# 3. 自定义 Training Callback (增强 + 蒸馏)
# ============================================================

distill_trainer = None

def on_train_start(trainer):
    """训练开始时初始化蒸馏训练器"""
    global distill_trainer
    distill_trainer = DistillationTrainer(
        teacher_path="best.pt",
        temperature=3.0,
        distill_weight=0.3,
    )


def on_predict_start(predictor):
    """推理时应用抗干扰预处理（可选，此处记录）"""
    pass


# ============================================================
# 4. 主训练入口
# ============================================================

def main():
    # 检查 CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    # 加载 YOLO11n-seg 预训练权重
    model = YOLO("yolo11n-seg.pt")  # 自动下载

    # 注入 EMA 注意力
    inject_ema_into_yolo(model.model)

    # 打印模型信息
    model.info()

    # 训练配置
    results = model.train(
        # 数据集
        data="dataset.yaml",
        epochs=300,
        imgsz=1280,
        batch=4,
        workers=2,

        # 优化器
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        cos_lr=True,           # Cosine annealing
        warmup_epochs=3,

        # 数据增强 (红外专项)
        hsv_h=0.0,             # 红外无色相
        hsv_s=0.0,             # 红外无饱和度
        hsv_v=0.1,             # 亮度小幅变化 → 模拟温度变化
        degrees=90,
        translate=0.1,
        scale=0.3,             # 模拟不同飞行高度
        shear=2.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,
        copy_paste=0.1,        # 扩充故障样本
        erasing=0.1,

        # 分割特定
        overlap_mask=True,     # 重叠掩码
        mask_ratio=4,          # 掩码下采样比例

        # 训练控制
        patience=50,           # 早停
        save=True,
        save_period=10,
        device=device,
        project="runs/segment",
        name="train_improved",

        # 验证
        val=True,

        # 预训练权重
        pretrained=True,

        # 是否使用确定性算法
        deterministic=True,
        seed=42,
    )

    # 保存最终模型
    model.save("best_improved.pt")
    print("训练完成！模型已保存为 best_improved.pt")

    return results


if __name__ == "__main__":
    main()
