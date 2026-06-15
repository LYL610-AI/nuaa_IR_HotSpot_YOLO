"""
自定义损失函数:
- Focal Loss: 处理热斑像素与背景的极度不平衡
- Dice Loss: 分割质量优化
- 组合分割损失: BCE + Dice + Focal
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for binary segmentation.
    让模型聚焦于难分类的像素（热斑边缘/小目标）。
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        """
        Args:
            alpha: 正样本权重
            gamma: 聚焦参数，越大越聚焦难样本
            reduction: 'mean' | 'sum' | 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) 或 (B, H, W), sigmoid之后的概率
            target: same shape, 0/1
        """
        # BCE
        bce = F.binary_cross_entropy(pred, target, reduction="none")

        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = (1 - pt) ** self.gamma

        # Alpha weighting
        alpha_weight = torch.where(target == 1, self.alpha, 1 - self.alpha)
        loss = alpha_weight * focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class DiceLoss(nn.Module):
    """Dice Loss for segmentation."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class SegmentationLoss(nn.Module):
    """
    组合分割损失: BCE + Focal + Dice
    """

    def __init__(self, bce_weight: float = 0.3, focal_weight: float = 0.4,
                 dice_weight: float = 0.3):
        super().__init__()
        self.bce = nn.BCELoss()
        self.focal = FocalLoss(alpha=0.25, gamma=2.0)
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce(pred, target)
        loss_focal = self.focal(pred, target)
        loss_dice = self.dice(pred, target)
        return (
            self.bce_weight * loss_bce
            + self.focal_weight * loss_focal
            + self.dice_weight * loss_dice
        )


class DistillationLoss(nn.Module):
    """
    知识蒸馏损失: 特征层 L2 + 输出层 KL 散度
    Teacher: best.pt (YOLO11s-seg)
    Student: 新的轻量化模型
    """

    def __init__(self, feature_weight: float = 0.5, output_weight: float = 0.5,
                 temperature: float = 3.0):
        super().__init__()
        self.feature_weight = feature_weight
        self.output_weight = output_weight
        self.temperature = temperature

    def forward(self, student_feats: list, teacher_feats: list,
                student_output: torch.Tensor, teacher_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            student_feats: list of student feature maps
            teacher_feats: list of teacher feature maps
            student_output: student segmentation output (logits)
            teacher_output: teacher segmentation output (logits)
        """
        # 特征层对齐
        feat_loss = 0.0
        count = 0
        for sf, tf in zip(student_feats, teacher_feats):
            if sf.shape == tf.shape:
                feat_loss += F.mse_loss(sf, tf)
                count += 1
        if count > 0:
            feat_loss /= count

        # 输出层 KL 散度
        s_log = F.log_softmax(student_output / self.temperature, dim=1)
        t_soft = F.softmax(teacher_output / self.temperature, dim=1)
        output_loss = F.kl_div(s_log, t_soft, reduction="batchmean") * (self.temperature ** 2)

        return self.feature_weight * feat_loss + self.output_weight * output_loss
