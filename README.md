# ECG-DSP-Lab

基于经典数字信号处理的 ECG 预处理、R 波检测与心率分析实验框架。  
使用 MIT-BIH 心律失常数据库，实现滤波去噪、Pan-Tompkins 风格 QRS 检测，以及与专家标注的定量对比。

> 纯 DSP 实现，不含机器学习 / 深度学习。

## 数据集

本项目**不包含** ECG 数据，请自行下载 [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)（PhysioNet）。

下载后解压到项目下的 `data/` 目录，例如：

```
ECG-DSP-Lab/
└── data/
    └── mit-bih-arrhythmia-database-1.0.0/
        ├── 100.hea
        ├── 100.dat
        ├── 100.atr
        └── ...
```

也可通过环境变量指定路径：

```bash
export ECG_DATA_DIR=/path/to/mit-bih-arrhythmia-database-1.0.0
```

WFDB 读取说明：<https://www.physionet.org/content/wfdb/>

## 环境

```bash
conda env create -f environment.yml
conda activate DSP
```

或：

```bash
pip install -r requirements.txt
```

## 快速开始

```bash
# 单条记录分析
python main.py --record 100 --duration 10 --save

# 批量评估（16 条记录，60 s）
python main.py --batch --duration 60 --save

# FIR / IIR 对比
python main.py --compare-fir-iir --record 100 --duration 60 --save

# 消融实验（record 100 + 207）
python main.py --ablation --duration 60 --save

# 噪声注入实验
python main.py --noise-experiment --record 100 --duration 60 --save

# 交互 Demo
streamlit run app.py
```

## 处理流程

```
原始 ECG → 去直流 → 高通(0.5Hz) → 陷波(50/60Hz) → 带通(0.5–40Hz)
         → 微分 → 平方 → 移动积分 → 自适应阈值 → R 峰校正 → 心率/HRV
```

## 项目结构

```
├── main.py              # CLI
├── app.py               # Streamlit Demo
├── src/
│   ├── data_loader.py   # WFDB 读数
│   ├── filters.py       # 滤波器
│   ├── pan_tompkins.py  # R 波检测
│   ├── metrics.py       # 评估指标
│   ├── experiments.py   # 批量/消融/对比实验
│   ├── pipeline.py
│   └── visualization.py
└── outputs/             # 运行后生成（已 gitignore）
```

## 输出

`--save` 会在 `outputs/figures/` 和 `outputs/results/` 写入图像与 CSV，文件名含 record 与时长，避免互相覆盖。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。

## 参考

- Pan & Tompkins, IEEE TBME, 1985
- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)
- [SciPy signal](https://docs.scipy.org/doc/scipy/reference/signal.html)
