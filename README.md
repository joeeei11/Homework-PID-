![Language](https://img.shields.io/badge/language-Python-blue) ![Framework](https://img.shields.io/badge/framework-PyTorch-orange) ![Control](https://img.shields.io/badge/control-Neuro--Fuzzy%20PID-green)

# Homework-PID-

**基于模糊逻辑、PID 控制与神经网络自学习的火炉温度控制系统，支持 0-200 摄氏度范围内的温度跟踪仿真、训练和可视化分析。**

## 功能特性

- 传统 PID、专家模糊 PID、神经模糊 PID 三种控制器对比
- 一阶惯性、执行器滞后、扰动和噪声共同作用的火炉模型
- 自动生成仿真训练数据，不依赖外部数据集下载
- 使用 PyTorch 学习模糊规则、隶属度中心和隶属度宽度
- 导出训练后的神经模糊 PID 模型和规则表
- 自动生成温度跟踪曲线、控制量曲线、训练损失曲线、隶属度图和规则热力图
- 提供完整 Markdown 实验报告，包含程序分析、算法原理、图表和结果分析

## 快速开始

### 环境要求

- Python >= 3.10
- numpy
- matplotlib
- torch

### 安装步骤

```bash
git clone https://github.com/joeeei11/Homework-PID-.git
cd Homework-PID-
pip install -r requirements.txt
```

### 基础用法

一键完成训练、仿真和结果绘图：

```bash
python main.py
```

也可以分步运行：

```bash
python train.py
python simulate.py
```

## 项目结构

```text
Homework-PID-
├── main.py
├── train.py
├── simulate.py
├── requirements.txt
├── 神经模糊PID火炉温度控制实验报告.md
├── data/
├── results/
└── src/
    ├── furnace.py
    ├── controllers.py
    ├── neuro_fuzzy.py
    └── simulation.py
```

## 运行结果

本项目会在 `results/` 目录下生成主要结果文件：

| 文件 | 说明 |
|---|---|
| `metrics.csv` | PID、Fuzzy-PID、Neuro-Fuzzy-PID 指标对比 |
| `temperature_tracking.png` | 温度跟踪曲线 |
| `control_signal.png` | 加热控制量曲线 |
| `training_loss.png` | 神经模糊 PID 训练损失曲线 |
| `learned_memberships.png` | 学习后的隶属度函数图 |
| `learned_rule_heatmaps.png` | 学习后的规则热力图 |
| `learned_pid_gains.png` | 神经模糊 PID 自适应增益曲线 |
| `neuro_fuzzy_pid.pt` | 训练后的 PyTorch 模型 |

本次默认运行指标如下：

| 控制器 | MAE | RMSE | 超调量 | 能耗 | 调节时间 |
|---|---:|---:|---:|---:|---:|
| PID | 22.7701 | 29.0060 | 48.2166 | 254.5323 | 560 |
| Fuzzy-PID | 16.2702 | 24.4562 | 62.2931 | 280.8724 | 560 |
| Neuro-Fuzzy-PID | 16.2787 | 24.4606 | 62.2759 | 280.8355 | 560 |

## 实验报告

完整实验报告见：

```text
神经模糊PID火炉温度控制实验报告.md
```

报告内容包括项目概述、运行环境、数据集说明、程序结构分析、算法原理、实验图表、结果分析、改进建议和结论。
