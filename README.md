# 🚁 光伏巡检系统 Pro — 基于鲁棒防御与轻量化边缘计算的红外热斑智能检测

基于无人机红外巡检成像的光伏板故障检测系统，针对光伏电站智能运维场景，利用计算机视觉技术实现热斑故障的自动识别与分割。

## ✨ 核心特性

- **🛡️ 全局 Z-Score + CLAHE 抗干扰管线**：全数据集统一 μ/σ 归一化 + 多尺度 CLAHE 对比度增强，保留跨图温度差异的同时抑制环境噪声
- **📦 轻量化边缘部署**：YOLO11n-seg 骨干 (2.84M 参数, 5.9MB)，支持 ONNX/TensorRT/OpenVINO 导出
- **🎯 小目标优化**：红外专项数据增强（温度漂移/Mosaic/CopyPaste/MixUp），专为热斑极小目标优化（平均占图 0.01%）
- **🔬 两阶段防御训练**：预处理域训练 → 原始域微调，学习跨域不变特征
- **🌐 零代码 Web UI**：Gradio 可视化界面，单模型检测 + 双模型并排对比 + 训练指标展示

## 📁 项目结构

```
rb-seg/
├── app.py                      # Gradio Web UI（自动加载全局 Z-Score 统计量）
├── best.pt                     # 原始基准 — YOLO11s-seg (19.7MB)
├── best_improved.pt            # 模型优化 — YOLO11n-seg (6.0MB) ★推荐
├── best_defense_v3_stage1.pt   # 防御训练 v3 Stage1 — YOLO11n-seg (6.0MB)
├── best_defense_v3.pt          # 防御训练 v3 最终 — YOLO11n-seg (6.0MB)
├── dataset.yaml                # 原始数据集配置
├── images/                     # 原始红外图像 (train=88, val=12, val2=10, val3=4)
├── labels/                     # 原始分割标注 (train=88, val=12)
├── dataset_defense/            # 全局 Z-Score + CLAHE 预处理数据集
│   ├── global_stats.json       #   全局 μ/σ 统计量（推理时复用）
│   ├── images/  (train=88, val=12, val2=10, val3=4)
│   ├── labels/  (train=88, val=12; val2/val3 仅推理无标注)
│   └── dataset.yaml
├── utils/                      # 核心模块
│   ├── preprocess.py           #   全局 Z-Score + CLAHE 管线
│   ├── attention.py            #   EMA & CBAM 注意力模块
│   └── loss.py                 #   Focal / Dice / Distillation 损失函数
├── training/                   # 训练 · 评估 · 导出 · 预处理
│   ├── yolo11n-seg.pt          #   YOLO11n-seg COCO 预训练权重
│   ├── train.py                #   改进模型训练脚本
│   ├── train_defense_v3.py     #   防御模型 v3 训练（两阶段）
│   ├── preprocess_dataset.py   #   批量预处理 → dataset_defense/（train/val/val2/val3）
│   ├── eval_and_chart.py       #   模型评估 + 图表生成
│   ├── evaluate.py             #   鲁棒性测试
│   ├── augment.py              #   红外专项数据增强模块
│   ├── export.py               #   ONNX / TensorRT / OpenVINO 导出
│   └── models/                 #   自定义模型结构 (yaml)
├── comparison_charts/          # 对比图表 + JSON
└── runs/segment/
    └── train_improved/         # 改进模型训练产出
```

## 🚀 快速开始

### 环境安装

```bash
pip install ultralytics gradio opencv-python numpy torch matplotlib
# 可选: 模型导出
pip install tensorrt onnx onnxsim openvino
```

### 启动 Web UI

```bash
python app.py
```

浏览器访问 `http://127.0.0.1:7860`，提供三个标签页：

| 标签页 | 功能 |
|--------|------|
| 🎯 智能巡检工作台 | 单模型检测 + 防御开关 + 置信度调节 |
| 📊 模型效果对比 | 同一张图两模型并排对比 |
| 🖥️ 系统信息 | 指标对比表 + 训练曲线 + PR/F1 + 混淆矩阵 + 可视化 |

### 训练

```bash
# 改进模型（原始图训练）
python training/train.py

# 防御模型 v3（两阶段：预处理图 → 原始图微调）
python training/preprocess_dataset.py   # 先生成预处理数据集
python training/train_defense_v3.py     # 两阶段训练
```

### 评估

```bash
python training/eval_and_chart.py
```

### 模型导出

```bash
cd training
python export.py --format onnx --fp16      # ONNX 通用边缘端
python export.py --format engine --fp16    # TensorRT (Jetson)
python export.py --format openvino --fp16  # OpenVINO (Intel)
```

---

## 🏗️ 技术架构

```
输入红外图像 (1280×1280)
    │
    ▼
┌─────────────────────────────────┐
│  抗干扰预处理管线（推理时可选）    │
│  ├─ 全局 Z-Score 温度归一化      │  全数据集统一 μ/σ，保留跨图温度差异
│  └─ 多尺度 CLAHE (9种组合中值)    │  增强局部对比度
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  YOLO11n-seg 检测分割网络        │
│  ├─ Backbone: 2.84M params      │  轻量骨干
│  ├─ Neck: PANet                 │  多尺度特征融合
│  └─ Head: P3/P4/P5 分割检测头    │  掩码 + 检测框
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  输出: 分割掩码 + 检测框 + 置信度  │
│  └─ 多边形定位热斑区域            │
└─────────────────────────────────┘
```

### 抗干扰管线详解

| 步骤 | 算法 | 参数 | 对抗场景 |
|------|------|------|---------|
| **全局温度归一化** | 全训练集统一 Z-Score：`(pixel - μ_global) / σ_global`，映射到 [0,255] | `μ=130.45, σ=46.31, clip ±2σ → ×63.75` | 不同时段/天气的全局温度偏移，**保留跨图温度差异** |
| **对比度增强** | 多尺度 CLAHE，9 种 `clipLimit×tileSize` 取中值 | `clip=[1.0,1.5,2.0]` × `tile=[4,8,16]` | 局部对比度不均、大/小热斑差异 |

> **设计决策**：
> 
> - **逐图 Z-Score → 全局 Z-Score** — 逐图归一化会将每张图拉伸到相同范围，丢失"含热斑的图整体偏亮"这个跨图信号。全局 μ/σ 保留了各图之间的真实温度差异

### 训练增强策略

| 增强方式 | 参数 | 模拟场景 |
|---------|------|---------|
| 亮度抖动 | `hsv_v=0.15` | 不同时段温度漂移 |
| 大范围缩放 | `scale=0.5` | 不同飞行高度 |
| 大角度旋转 | `degrees=90` | 不同航向角 |
| Mosaic | `p=0.6 (改进) / 0.3 (防御)` | 多尺度小目标拼合 |
| Copy-Paste | `p=0.15` | 扩充稀缺故障样本 |
| MixUp | `p=0.15` | 提升泛化能力 |
| 随机擦除 | `p=0.1` | 模拟部分遮挡 |
| 色相/饱和度 | `hsv_h=0, hsv_s=0` | 红外无色彩，关闭无效增强 |

> **防御模型 Mosaic=0.3**：全局 Z-Score 归一化后，Mosaic 拼接 4 张独立归一化的图会在拼接边界产生像素统计不一致。降低 Mosaic 概率缓解此问题。

### 防御模型训练策略 (v3)

```
Stage 1: 预处理数据集 (全局 Z-Score + CLAHE)
    ├─ epochs=100, lr=0.001, mosaic=0.3
    └─ 输出: best_defense_v3_stage1.pt  ← ★ 推荐防御推理

Stage 2: 原始数据集微调（学习跨域不变特征）
    ├─ epochs=30, lr=0.0001, mosaic=0.3
    └─ 输出: best_defense_v3.pt
```

> **实验发现**：Stage 2 微调后预处理域 mAP 从 0.704 降至 0.555（跨域遗忘），但原始域从 0.592 提升至 0.638。若以防御抗干扰为目标，**推荐直接使用 Stage 1 模型**。若需单一模型兼顾两域，可使用 Stage 2 最终模型。

---

## 📊 模型对比

三种方案各有自己的推理范式——**每个模型都应在其设计域内评估**：

| 方案 | 模型文件 | 推理管线 |
|------|---------|------|
| **原始基准** | `best.pt` | 原始图 → YOLO11s-seg |
| **模型优化** | `best_improved.pt` ★ | 原始图 → YOLO11n-seg |
| **防御训练 v3** | `best_defense_v3_stage1.pt` | 原始图 → **Z-Score + CLAHE** → YOLO11n-seg |

> ⚠️ 防御模型必须搭配预处理使用，正如训练时一样。不预处理相当于让它看从未见过的数据分布。
>
> 评估设备：RTX 4060 8GB | 图像尺寸：1280×1280 | 置信度阈值：0.25

### 模型规格

| 指标 | 原始基准 | 模型优化 | 防御训练 v3 |
|------|:---:|:---:|:---:|
| 架构 | YOLO11s-seg | YOLO11n-seg | YOLO11n-seg |
| 参数量 | 10.07M | **2.83M** ↓72% | **2.83M** ↓72% |
| 模型大小 | 19.7 MB | **6.0 MB** ↓70% | **6.0 MB** ↓70% |
| GFLOPs | 32.8 | **9.6** ↓71% | **9.6** ↓71% |
| 推理延迟 | 41.3 ms | **33.4 ms** | 30.7 ms + 预处理 ~15ms |
| 推理管线 | 原始图 → 模型 | 原始图 → 模型 | 原始图 → Z-Score+CLAHE → 模型 |

### 验证集精度（域内评估）

| 指标 | 原始基准 (原始图) | 模型优化 (原始图) | 防御训练 v3 (预处理图) |
|------|:---:|:---:|:---:|
| Box mAP@0.5 | **0.840** | 0.777 | 0.704 |
| Box mAP@0.5:0.95 | **0.396** | 0.362 | 0.288 |
| Seg mAP@0.5 | **0.824** | 0.729 | 0.718 |
| Seg mAP@0.5:0.95 | **0.368** | 0.291 | 0.288 |

> 评估设备：RTX 4060 Laptop 8GB | 图像尺寸：1280×1280 | 置信度阈值：0.25
> 
> 每个模型在其设计域内评估：原始基准和模型优化在原始验证集上评估，防御模型在预处理验证集上评估。跨域评估结果见下表。

### 跨域评估对比

防御模型的泛化能力 — 在不同数据域上的表现：

| 模型 | 原始图 Box mAP@0.5 | 预处理图 Box mAP@0.5 |
|------|:---:|:---:|
| 原始基准 YOLO11s-seg | **0.840** | 0.460 |
| 模型优化 YOLO11n-seg | 0.777 | 0.460 |
| 防御 Stage1 YOLO11n-seg | 0.592 | **0.704** |
| 防御最终 YOLO11n-seg | 0.638 | 0.555 |

> **结论**：
> - 原始域模型在预处理图上精度骤降（0.777→0.460），证明预处理改变了数据分布
> - 防御 Stage1 在预处理域最佳（0.704），Stage2 微调后预处理域性能下降（0.555）
> - **推荐 `best_defense_v3_stage1.pt` 作为防御推理模型**

---

## 📊 数据集

- **来源**：真实光伏电站无人机红外巡检成像
- **格式**：YOLO 分割格式 (`class_id x1 y1 x2 y2 ...`)
- **类别**：单类别 `hotspot`
- **图像尺寸**：1280×1280 像素

| 集合 | 图像数 | 总实例数 | 每图平均实例 |
|------|:---:|:---:|:---:|
| 训练集 (train) | 88 | ~523 | 5.94 |
| 验证集 (val) | 12 | 99 | 8.25 |
| 测试集 (val2) | 10 | — | — |
| 测试集 (val3) | 4 | — | — |

**难点**：热斑实例极小，平均占图面积仅 **0.012%**，最小仅 0.0007%。
