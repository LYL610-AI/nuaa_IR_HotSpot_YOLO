# 🚁 光伏巡检系统 Pro — 基于鲁棒防御与轻量化边缘计算的红外热斑智能检测

基于无人机红外巡检成像的光伏板故障检测系统，针对光伏电站智能运维场景，利用计算机视觉技术实现热斑故障的自动识别与分割。

## ✨ 核心特性

- **🛡️ 三层抗干扰管线**：自适应温度归一化 + 多尺度 CLAHE + 高斯去噪，有效抑制不同时段/天气/飞行高度带来的环境噪声
- **📦 轻量化边缘部署**：YOLO11n-seg 骨干 + EMA 注意力，参数量 ~3M，模型大小 <8MB，支持 ONNX/TensorRT/OpenVINO 导出
- **🎯 小目标优化**：Focal Loss + Dice Loss 组合损失、红外专项数据增强、知识蒸馏，专为热斑极小目标（平均占图 0.01%）优化
- **🌐 零代码 Web UI**：Gradio 可视化界面，支持多模型对比、防御开关、推理耗时显示

## 📁 项目结构

```
rb-seg/
├── README.md                            # 本文件
├── 设计要求.txt                          # 课题设计要求
├── dataset.yaml                         # 数据集配置
├── best.pt                              # 已训练的 YOLO11s-seg 模型 (10M)
├── app.py                               # Gradio Web UI v2.0
├── train.py                             # 训练脚本 (EMA注入 + 知识蒸馏)
├── evaluate.py                          # 评估对比脚本 (含鲁棒性测试)
├── export.py                            # ONNX / TensorRT / OpenVINO 导出
├── augment.py                           # 红外专项数据增强模块
├── models/
│   └── yolo11n_ema_p2.yaml             # 改进模型结构定义 (P2头 + BiFPN)
├── utils/
│   ├── preprocess.py                    # 三层抗干扰预处理管线
│   ├── attention.py                     # EMA & CBAM 注意力模块
│   └── loss.py                          # Focal / Dice / Distillation 损失
├── images/
│   ├── train/                           # 训练集 (88张, 1280×1280)
│   ├── val/                             # 验证集 (12张, 1280×1280)
│   ├── val2/                            # 额外测试 (10张)
│   └── val3/                            # 裁剪测试 (4张)
├── labels/
│   ├── train/                           # 训练标注 (88个YOLO分割txt)
│   └── val/                             # 验证标注 (12个YOLO分割txt)
└── runs/segment/                        # 历史推理输出
    ├── predict/
    ├── predict2/
    ├── predict3/
    ├── predict4/
    ├── predict5/
    └── predict6/
```

## 🔧 环境要求

- Python 3.10+
- PyTorch 2.0+
- CUDA 12.0+ (GPU 训练推荐)
- ultralytics >= 8.3

```bash
pip install ultralytics gradio opencv-python numpy torch
# 可选: TensorRT 导出
pip install tensorrt onnx onnxsim
# 可选: OpenVINO 导出
pip install openvino
```

## 🚀 快速开始

### 1. 启动 Web UI（开箱即用）

```bash
python app.py
```

浏览器访问 `http://127.0.0.1:7860`，上传红外图像即可检测。

**UI 功能**：
- 模型切换：旧 best.pt / 新改进模型 / ONNX 模型
- 防御开关：温度归一化、多尺度 CLAHE、高斯去噪独立控制
- 置信度阈值：0.1 ~ 0.9 可调
- 实时显示推理耗时和检测结果

### 2. 训练改进模型

```bash
python train.py
```

自动下载 YOLO11n-seg 预训练权重，注入 EMA 注意力，使用红外专项增强训练 300 epoch。训练完成后生成 `best_improved.pt`。

**训练参数**：
| 项目 | 值 |
|------|-----|
| 基础模型 | YOLO11n-seg |
| 输入尺寸 | 1280×1280 |
| Batch Size | 4 |
| Epochs | 300 |
| 优化器 | AdamW (lr=0.001) |
| 调度器 | Cosine Annealing + Warmup |
| 早停 | 50 epochs |
| 增强 | Mosaic + MixUp + CopyPaste + 红外专项 |

### 3. 评估对比

```bash
python evaluate.py
```

输出内容：
- 新旧模型参数量、模型大小、GFLOPs 对比
- Box mAP@0.5 / mAP@0.5:0.95
- Seg mAP@0.5 / mAP@0.5:0.95
- Precision / Recall / F1
- 推理速度 (FPS / ms)
- 鲁棒性测试（噪声、亮度、模糊、分辨率变化）

### 4. 导出部署

```bash
# ONNX (通用边缘端)
python export.py --format onnx --imgsz 1280 --fp16

# TensorRT (NVIDIA Jetson / GPU 边缘设备)
python export.py --format engine --imgsz 1280 --fp16

# OpenVINO (Intel 边缘设备)
python export.py --format openvino --imgsz 1280 --fp16
```

## 🏗️ 技术架构

```
输入红外图像
    │
    ▼
┌─────────────────────────┐
│   抗干扰预处理管线        │
│   ├─ Z-Score 温度归一化   │  消除不同时间/天气的温度偏差
│   ├─ 多尺度 CLAHE        │  3×3 clipLimit/tileSize 组合
│   └─ 高斯滤波去噪        │  抑制传感器高频噪点
└──────────┬──────────────┘
           ▼
┌─────────────────────────┐
│   YOLO11n-seg + EMA      │
│   ├─ Backbone: YOLO11n   │  ~2.6M 参数
│   ├─ Attention: EMA      │  跨维度交互, ~0.02M 额外参数
│   ├─ Neck: PANet         │  多尺度特征融合
│   └─ Head: P3/P4/P5      │  分割检测头
└──────────┬──────────────┘
           ▼
┌─────────────────────────┐
│   分割掩码输出            │
│   └─ 多边形定位热斑区域   │  置信度 + 掩码轮廓
└─────────────────────────┘
```

### 抗干扰设计

| 技术 | 作用 | 对抗场景 |
|------|------|---------|
| Z-Score 归一化 | `(pixel - mean) / std` 逐图计算 | 不同时段/天气的全局温度偏移 |
| 多尺度 CLAHE | 9种 clipLimit×tileSize 组合取中值 | 局部对比度不均、大/小热斑差异 |
| 高斯滤波 | 3×3 核轻量平滑 | 传感器噪声、不同飞行高度 |
| 红外增强 | 温度漂移 ±15、缩放 0.8-1.2×、噪声注入 | 训练时扩充环境多样性 |

### 损失函数

| 损失 | 权重 | 作用 |
|------|------|------|
| BCE Loss | 0.3 | 像素级二分类 |
| Focal Loss (γ=2.0) | 0.4 | 聚焦难分像素（热斑边缘） |
| Dice Loss | 0.3 | 区域重叠优化 |

## 📊 数据集

- **来源**：真实光伏电站无人机红外巡检成像
- **格式**：YOLO 分割格式 (`class_id x1 y1 x2 y2 ...`)
- **类别**：单类别 `hotspot`（热斑故障）
- **图像尺寸**：1280×1280 像素

| 集合 | 图像数 | 标注数 | 每图平均实例数 |
|------|--------|--------|---------------|
| 训练集 | 88 | 88 | 5.94 |
| 验证集 | 12 | 12 | 8.25 |
| 测试集 (val2) | 10 | — | — |
| 测试集 (val3) | 4 | — | — |

**目标特点**：热斑实例极小，平均占图面积仅 **0.012%**，80% 的多边形为 4-5 个顶点。

## 🎮 命令行参考

```bash
# 训练
python train.py

# 评估
python evaluate.py

# 导出所有格式
python export.py --format onnx engine openvino

# 仅导出 ONNX
python export.py --format onnx --imgsz 640 --fp16

# 使用自定义模型评估
python evaluate.py  # 自动检测 best_improved.pt 是否存在
```

## 📝 设计依据

本系统针对「增强抗干扰能力 + 优化模型大小 + 提升温度异常识别精度」三个目标设计：

- **EMA 注意力**：2024-2025 年红外小目标检测论文中一致表现最佳，参数量几乎为零
- **Focal Loss**：专为极度不平衡的正负样本设计（热斑像素远少于背景像素）
- **知识蒸馏**：利用已有 best.pt (YOLO11s-seg) 作为教师模型指导轻量学生模型训练
- **红外专项增强**：模拟不同时段温度漂移、传感器噪声、飞行高度变化，提升域泛化能力

## 📄 License

本项目的训练数据来自真实光伏电站红外巡检成像，仅供科研学习使用。
