# Mini-ResNet from Scratch (PyTorch)

[English](README.md) | 简体中文

基于 PyTorch 从零实现的残差网络（`ResBlock` + 可配置深度的 `MiniResNet`），在 Fashion-MNIST 数据集上通过控制变量的深度与残差消融实验，复现并验证深度网络中的 **退化现象（Degradation Problem）** 与跳线连接（Skip Connection）的作用。

## 架构与实验协议
- **核心模块**：`ResBlock`（两层 `3×3` Conv-BN + 恒等映射 / `1×1` 投影捷径）与三阶段 `MiniResNet`（通道数 `16 → 32 → 64`，`AdaptiveAvgPool2d`，线性分类头）。
- **零泄漏数据划分**：严格从 Fashion-MNIST 官方训练集中无重叠采样 `8,000` 条训练样本与 `2,000` 条验证样本；完整的 `10,000` 条官方测试集全程锁死，仅在最终阶段使用验证集 loss 最低的模型权重（`copy.deepcopy`）评估一次。
- **训练配置**：`AdamW (lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR (T_max=8, eta_min=1e-5)`，`batch_size=128`，`epochs=8`，固定随机种子 `seed=42`，在 Apple Silicon (`mps`) 上训练。

## 深度与残差消融实验结果

| 模型配置 | 深度 | 残差连接 | 最终 Train Loss | 最佳 Val Loss | Test Loss | Test Acc (10k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `blocks=2`, Plain | 14 层 | 无 | 0.1774 | 0.3607 | 0.3448 | 87.82% |
| `blocks=2`, ResNet | 14 层 | 有 | 0.1791 | 0.3541 | 0.3637 | 87.12% |
| `blocks=5`, Plain | 32 层 | 无 | **0.3035** | 0.4025 | 0.4066 | **85.73%** |
| `blocks=5`, ResNet | 32 层 | 有 | **0.1308** | **0.3372** | **0.3365** | **88.24%** |

![训练损失与验证准确率曲线](results_curves.png)

## 核心结论
- **14 层（浅层）**：仅依靠 `BatchNorm2d` 即可使 Plain CNN 保持可训练状态，性能与 ResNet 接近。
- **32 层（深层）**：Plain CNN 出现典型的**优化退化**（训练损失从 `0.1774` 恶化至 `0.3035`，测试准确率从 `87.82%` 下降至 `85.73%`）；加入残差跳线连接后梯度流动恢复，优化效果（`0.1308`）与泛化能力（**`88.24%`**，较同深度 Plain 网络提升 `+2.51%`）均同步提升。

## 快速开始
```bash
pip install -r requirements.txt
python mini_resnet.py
```

## 说明
所有核心模型模块（`ResBlock`、`MiniResNet`）及训练/评估循环均在 AI 引导下使用 PyTorch 手动编写完成，作为自学实践项目。绘图脚本与 README 文档由 AI 协助完成。
