#!/usr/bin/env python3
# streamlit run app.py

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.data_loader import (
    DataLoadError,
    get_record_info,
    scan_available_records,
    validate_data_dir,
)
from src.pipeline import run_analysis
from src import visualization
from src.filters import compare_offline_vs_causal, run_noise_injection_experiment  # noqa: F401
from src.utils import ensure_output_dirs, record_figure_filename

st.set_page_config(
    page_title="ECG DSP Demo",
    page_icon="❤️",
    layout="wide",
)

st.title("基于数字信号处理的 ECG 去噪与 R 波检测系统")
st.markdown(
    """
    本 Demo 展示完整 **数字信号处理（DSP）** 流水线：滤波去噪 → 频谱分析 →
    Pan-Tompkins R 波检测 → 心率/HRV 计算 → MIT-BIH 标注评估。
    **不使用机器学习/深度学习。**
    """
)

# ---------- 侧边栏参数 ----------
with st.sidebar:
    st.header("参数设置")

    try:
        validate_data_dir()
        records = scan_available_records()
    except DataLoadError as e:
        st.error(str(e))
        st.stop()

    record = st.selectbox("Record", records, index=records.index("100") if "100" in records else 0)

    try:
        info = get_record_info(record)
        channels = info["channels"]
        ch_idx = channels.index("MLII") if "MLII" in channels else 0
    except Exception:
        info = {"duration_sec": 1800, "fs": 360, "channels": ["0"]}
        channels = ["0"]
        ch_idx = 0

    channel = st.selectbox("Channel", channels, index=ch_idx)
    start_sec = st.slider("Start (s)", 0.0, float(min(info.get("duration_sec", 1800) - 1, 300)), 0.0)
    duration_sec = st.slider("Duration (s)", 5.0, 60.0, 10.0)
    powerline_choice = st.selectbox("Notch Frequency", ["60", "50", "None"])
    powerline_hz = None if powerline_choice == "None" else float(powerline_choice)
    filter_type = st.selectbox("Bandpass Filter", ["iir", "fir"],
                               format_func=lambda x: f"{x.upper()} ({'Butterworth' if x=='iir' else 'FIR window'})")
    run_btn = st.button("运行分析", type="primary")

# ---------- DSP 原理说明 ----------
with st.expander("DSP 原理说明", expanded=False):
    st.markdown(
        f"""
        ### 信号处理流程

        1. **去直流**: $x - \\bar{{x}}$
        2. **高通滤波** ({config.HIGHPASS_CUTOFF_HZ} Hz): 去除呼吸/运动引起的基线漂移
        3. **陷波滤波** (50/60 Hz): 抑制工频干扰 (`scipy.signal.iirnotch`)
        4. **带通滤波** ({config.BANDPASS_LOW_HZ}–{config.BANDPASS_HIGH_HZ} Hz): 保留 ECG 有效频段
        5. **Pan-Tompkins**:
           - QRS 带通 ({config.QRS_BANDPASS_LOW_HZ}–{config.QRS_BANDPASS_HIGH_HZ} Hz)
           - 五点微分 → 平方 → 移动积分 ({config.INTEGRATION_WINDOW_MS} ms, FIR 滑动平均)
           - 自适应阈值 + {config.REFRACTORY_PERIOD_MS} ms 不应期
           - R 峰校正 (±{config.PEAK_SEARCH_WINDOW_MS} ms)

        ### 关键概念

        - **Nyquist 频率** = $f_s/2$ = {info.get('fs', 360)/2:.0f} Hz（本记录 fs={info.get('fs', 360)} Hz）
        - **filtfilt**: 零相位离线滤波，不适合严格实时系统
        - **FIR vs IIR**: FIR 线性相位但阶数高；IIR 效率高但需 filtfilt 补偿相位
        """
    )

if run_btn:
    with st.spinner("正在分析..."):
        try:
            result = run_analysis(
                record_name=record,
                start_sec=start_sec,
                duration_sec=duration_sec,
                channel=channel,
                powerline_hz=powerline_hz,
                filter_type=filter_type,
                save_outputs=False,
                show_plots=False,
            )
            st.session_state["result"] = result
        except Exception as e:
            st.error(f"分析失败: {e}")
            st.stop()

if "result" not in st.session_state:
    st.info("请在左侧设置参数后点击「运行分析」。")
    st.stop()

result = st.session_state["result"]
m = result.detection_metrics
hrv = result.hrv_metrics

# ---------- 指标卡片 ----------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("R Peaks", len(result.r_peaks))
if m.get("sensitivity") is not None:
    col2.metric("Sensitivity", f"{m['sensitivity']:.3f}")
    col3.metric("Precision", f"{m['precision']:.3f}")
    col4.metric("F1", f"{m['f1_score']:.3f}")
    col5.metric("Timing Err", f"{m['mean_timing_error_ms']:.1f} ms")
else:
    col2.metric("Sensitivity", "N/A")

col6, col7, col8 = st.columns(3)
col6.metric("Mean HR", f"{hrv['mean_hr_bpm']:.1f} BPM")
col7.metric("SDNN", f"{hrv['sdnn_sec']*1000:.1f} ms")
col8.metric("RMSSD", f"{hrv['rmssd_sec']*1000:.1f} ms")

# ---------- 时域波形 ----------
st.subheader("时域波形")
tab1, tab2, tab3 = st.tabs(["原始 ECG", "滤波后 ECG", "对比"])

with tab1:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(result.time_axis, result.raw_signal, color="#1f77b4", lw=0.8)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (mV)")
    ax.set_title("Raw ECG"); ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close()

with tab2:
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(result.time_axis, result.filtered_signal, color="#2ca02c", lw=0.8)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (mV)")
    ax.set_title(f"Filtered ({result.filter_type.upper()})"); ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close()

with tab3:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(result.time_axis, result.raw_signal, alpha=0.6, label="Raw")
    ax.plot(result.time_axis, result.filtered_signal, alpha=0.8, label="Filtered")
    ax.legend(); ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (mV)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig); plt.close()

# ---------- 频谱与滤波器响应 ----------
ensure_output_dirs()
st.subheader("频域分析")
c1, c2 = st.columns(2)
with c1:
    fig = plt.figure(figsize=(6, 4))
    visualization.plot_spectrum_comparison(result)
    st.image(str(config.FIGURES_DIR / record_figure_filename(
        "spectrum_comparison", result.record_name, result.duration_sec)))
    plt.close("all")
with c2:
    fig = plt.figure(figsize=(6, 4))
    visualization.plot_filter_frequency_response(result)
    st.image(str(config.FIGURES_DIR / record_figure_filename(
        "filter_frequency_response", result.record_name, result.duration_sec)))
    plt.close("all")

# ---------- R 波检测 ----------
st.subheader("R 波检测 (Pan-Tompkins)")
c3, c4 = st.columns(2)
with c3:
    fig = plt.figure(figsize=(6, 4))
    visualization.plot_pan_tompkins_stages(result)
    st.image(str(config.FIGURES_DIR / record_figure_filename(
        "pan_tompkins_stages", result.record_name, result.duration_sec)))
    plt.close("all")
with c4:
    fig = plt.figure(figsize=(6, 4))
    visualization.plot_r_peak_detection(result)
    st.image(str(config.FIGURES_DIR / record_figure_filename(
        "r_peak_detection", result.record_name, result.duration_sec)))
    plt.close("all")

# ---------- 评估与心率 ----------
st.subheader("检测评估 & 心率")
c5, c6 = st.columns(2)
with c5:
    fig = plt.figure(figsize=(6, 4))
    visualization.plot_evaluation_result(result)
    st.image(str(config.FIGURES_DIR / record_figure_filename(
        "evaluation_result", result.record_name, result.duration_sec)))
    plt.close("all")
with c6:
    fig = plt.figure(figsize=(6, 4))
    visualization.plot_heart_rate_curve(result)
    st.image(str(config.FIGURES_DIR / record_figure_filename(
        "heart_rate_curve", result.record_name, result.duration_sec)))
    plt.close("all")

# ---------- 指标表格 ----------
st.subheader("评估指标表")
metrics_data = {
    "Metric": ["TP", "FP", "FN", "Sensitivity", "Precision", "F1-score",
               "Mean Timing Error (ms)", "Mean HR (BPM)", "SDNN (ms)", "RMSSD (ms)"],
    "Value": [
        m.get("tp"), m.get("fp"), m.get("fn"),
        m.get("sensitivity"), m.get("precision"), m.get("f1_score"),
        m.get("mean_timing_error_ms"),
        hrv.get("mean_hr_bpm"), hrv.get("sdnn_sec", 0) * 1000,
        hrv.get("rmssd_sec", 0) * 1000,
    ],
}
st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)

# ---------- 加分功能 ----------
with st.expander("加分功能：噪声注入 / 实时模拟"):
    sub1, sub2 = st.tabs(["噪声注入实验", "因果 vs 离线滤波"])
    with sub1:
        exp = run_noise_injection_experiment(
            result.raw_signal, result.fs,
            result.powerline_hz or 60, result.filter_type,
            reference_peaks=result.reference_peaks,
        )
        st.write(f"SNR before: **{exp['snr_before_db']:.2f} dB**")
        st.write(f"SNR after: **{exp['snr_after_db']:.2f} dB**")
        st.write(f"Improvement: **{exp['snr_improvement_db']:.2f} dB**")
    with sub2:
        cmp = compare_offline_vs_causal(
            result.raw_signal, result.fs,
            result.powerline_hz, result.filter_type,
        )
        st.write(f"离线 filtfilt vs 因果 lfilter RMSE: **{cmp['rmse']:.4f}**")
        st.caption(cmp["note"])
