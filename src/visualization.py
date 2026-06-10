"""ECG DSP 可视化模块。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import config
from .filters import compute_fft_spectrum, compute_frequency_response
from .utils import AnalysisResult, ensure_output_dirs, record_figure_path

# 中文字体回退
plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "SimHei", "DejaVu Sans", "sans-serif"
]
plt.rcParams["axes.unicode_minus"] = False


def _save_or_show(fig, path: Path, show: bool) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_raw_ecg(result: AnalysisResult, show: bool = False) -> Path:
    """原始 ECG 时域波形。"""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(result.time_axis, result.raw_signal, color="#1f77b4", linewidth=0.8)
    ax.set_title(f"Raw ECG — Record {result.record_name} ({result.channel_name})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.grid(True, alpha=0.3)
    path = record_figure_path("raw_ecg", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_filtered_ecg(result: AnalysisResult, show: bool = False) -> Path:
    """滤波后 ECG 时域波形。"""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(
        result.time_axis, result.filtered_signal, color="#2ca02c", linewidth=0.8
    )
    ax.set_title(
        f"Filtered ECG ({result.filter_type.upper()}) — "
        f"Record {result.record_name}"
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.grid(True, alpha=0.3)
    path = record_figure_path("filtered_ecg", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_raw_vs_filtered(result: AnalysisResult, show: bool = False) -> Path:
    """原始与滤波后波形对比。"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(result.time_axis, result.raw_signal, color="#1f77b4", lw=0.8)
    axes[0].set_ylabel("Amplitude (mV)")
    axes[0].set_title("Raw ECG")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(
        result.time_axis, result.filtered_signal, color="#2ca02c", lw=0.8
    )
    axes[1].set_ylabel("Amplitude (mV)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title(f"Filtered ECG ({result.filter_type.upper()})")
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(f"Record {result.record_name} — Raw vs Filtered")
    path = record_figure_path("raw_vs_filtered", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_spectrum_comparison(result: AnalysisResult, show: bool = False) -> Path:
    """原始与滤波后 FFT 幅度谱对比。"""
    fs = result.fs
    freqs_raw, mag_raw = compute_fft_spectrum(result.raw_signal, fs)
    freqs_filt, mag_filt = compute_fft_spectrum(result.filtered_signal, fs)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freqs_raw, mag_raw, alpha=0.7, label="Raw", color="#1f77b4")
    ax.plot(freqs_filt, mag_filt, alpha=0.7, label="Filtered", color="#2ca02c")
    ax.set_xlim(0, min(80, fs / 2))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title(
        f"Spectrum Comparison — fs={fs} Hz, Nyquist={fs/2:.0f} Hz"
    )
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5, label="0.5 Hz")
    if result.powerline_hz:
        ax.axvline(
            x=result.powerline_hz,
            color="red",
            linestyle="--",
            alpha=0.5,
            label=f"{result.powerline_hz} Hz",
        )
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = record_figure_path("spectrum_comparison", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_filter_frequency_response(
    result: AnalysisResult, show: bool = False
) -> Path:
    """滤波器频率响应（带通 + 陷波）。"""
    fs = result.fs
    info = result.filter_info
    b, a = info["b"], info["a"]
    freqs, mag_db = compute_frequency_response(b, a, fs)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # 带通频率响应
    axes[0].plot(freqs, mag_db, color="#2ca02c")
    axes[0].set_xlim(0, min(80, fs / 2))
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_title(
        f"Bandpass Filter Response ({result.filter_type.upper()}) — "
        f"Order/Taps: {info.get('order') or info.get('numtaps')}"
    )
    axes[0].axvline(x=config.BANDPASS_LOW_HZ, color="gray", linestyle="--", alpha=0.5)
    axes[0].axvline(x=config.BANDPASS_HIGH_HZ, color="gray", linestyle="--", alpha=0.5)
    axes[0].grid(True, alpha=0.3)

    # 陷波频率响应
    if result.powerline_hz:
        from .filters import design_notch
        bn, an = design_notch(fs, result.powerline_hz)
        freqs_n, mag_n = compute_frequency_response(bn, an, fs)
        axes[1].plot(freqs_n, mag_n, color="#d62728")
        axes[1].set_title(f"Notch Filter @ {result.powerline_hz} Hz")
    else:
        axes[1].text(0.5, 0.5, "Notch filter disabled", ha="center", va="center",
                     transform=axes[1].transAxes)
        axes[1].set_title("Notch Filter — Disabled")
    axes[1].set_xlim(0, min(80, fs / 2))
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = record_figure_path("filter_frequency_response", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_pan_tompkins_stages(result: AnalysisResult, show: bool = False) -> Path:
    """Pan-Tompkins 各阶段中间信号。"""
    stages = result.pan_stages
    t = result.time_axis
    fs = result.fs

    fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True)

    plots = [
        (stages.bandpassed, "QRS Bandpass (5-15 Hz)", "#1f77b4"),
        (stages.differentiated, "Derivative", "#ff7f0e"),
        (stages.squared, "Squaring", "#2ca02c"),
        (stages.integrated, "Moving Window Integration", "#d62728"),
    ]
    for ax, (sig, title, color) in zip(axes[:4], plots):
        ax.plot(t, sig, color=color, linewidth=0.8)
        ax.set_ylabel("Amplitude")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    axes[4].plot(t, stages.integrated, color="#d62728", linewidth=0.8, label="Integrated")
    axes[4].plot(
        t, stages.threshold, color="black", linewidth=1.0,
        linestyle="--", label="Adaptive Threshold"
    )
    if len(stages.detected_peaks) > 0:
        axes[4].scatter(
            t[stages.detected_peaks],
            stages.integrated[stages.detected_peaks],
            color="blue", s=30, zorder=5, label="Detected"
        )
    axes[4].set_xlabel("Time (s)")
    axes[4].set_title("Integration + Threshold")
    axes[4].legend(loc="upper right")
    axes[4].grid(True, alpha=0.3)

    fig.suptitle("Pan-Tompkins Algorithm Stages")
    fig.tight_layout()
    path = record_figure_path("pan_tompkins_stages", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_r_peak_detection(result: AnalysisResult, show: bool = False) -> Path:
    """ECG 波形上标注检测 R 峰与参考标注。"""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        result.time_axis, result.filtered_signal, color="#2ca02c",
        linewidth=0.8, label="Filtered ECG"
    )

    if len(result.r_peaks) > 0:
        ax.scatter(
            result.time_axis[result.r_peaks],
            result.filtered_signal[result.r_peaks],
            color="red", s=50, marker="v", zorder=5, label="Detected R"
        )

    if result.reference_peaks is not None and len(result.reference_peaks) > 0:
        ax.scatter(
            result.time_axis[result.reference_peaks],
            result.filtered_signal[result.reference_peaks],
            color="blue", s=40, marker="o", facecolors="none",
            edgecolors="blue", zorder=4, label="Reference (MIT-BIH)"
        )

    ax.set_title(f"R Peak Detection — Record {result.record_name}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = record_figure_path("r_peak_detection", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_heart_rate_curve(result: AnalysisResult, show: bool = False) -> Path:
    """瞬时心率曲线。"""
    if len(result.rr_intervals_sec) == 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "Insufficient R peaks for HR curve",
                ha="center", va="center", transform=ax.transAxes)
    else:
        # 心率对应每个 RR 间期结束时刻
        rr_times = result.time_axis[result.r_peaks[1:]]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(rr_times, result.heart_rates_bpm, "o-", color="#d62728", markersize=4)
        hrv = result.hrv_metrics
        ax.axhline(
            y=hrv["mean_hr_bpm"], color="gray", linestyle="--",
            label=f"Mean HR = {hrv['mean_hr_bpm']:.1f} BPM"
        )
        ax.set_ylabel("Heart Rate (BPM)")
        ax.legend()

    ax.set_xlabel("Time (s)")
    ax.set_title(f"Instantaneous Heart Rate — Record {result.record_name}")
    ax.grid(True, alpha=0.3)
    path = record_figure_path("heart_rate_curve", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def plot_evaluation_result(result: AnalysisResult, show: bool = False) -> Path:
    """TP / FP / FN 评估可视化。"""
    m = result.detection_metrics
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        result.time_axis, result.filtered_signal, color="#cccccc",
        linewidth=0.8, label="Filtered ECG"
    )

    tp_pairs = m.get("tp_pairs", [])
    fp_idx = m.get("fp_indices", [])
    fn_idx = m.get("fn_indices", [])

    if tp_pairs:
        tp_det = [p[0] for p in tp_pairs]
        ax.scatter(
            result.time_axis[tp_det],
            result.filtered_signal[tp_det],
            color="green", s=60, marker="^", zorder=5, label=f"TP ({len(tp_det)})"
        )

    if fp_idx:
        ax.scatter(
            result.time_axis[fp_idx],
            result.filtered_signal[fp_idx],
            color="red", s=60, marker="x", zorder=5, label=f"FP ({len(fp_idx)})"
        )

    if fn_idx:
        ax.scatter(
            result.time_axis[fn_idx],
            result.filtered_signal[fn_idx],
            color="orange", s=60, marker="o", facecolors="none",
            edgecolors="orange", zorder=5, label=f"FN ({len(fn_idx)})"
        )

    sens = m.get("sensitivity")
    prec = m.get("precision")
    f1 = m.get("f1_score")
    title_extra = ""
    if sens is not None:
        title_extra = (
            f" — Sens={sens:.3f}, Prec={prec:.3f}, F1={f1:.3f}"
        )
    ax.set_title(f"Detection Evaluation{title_extra}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = record_figure_path("evaluation_result", result.record_name, result.duration_sec)
    _save_or_show(fig, path, show)
    return path


def generate_all_figures(result: AnalysisResult, show: bool = False) -> list[Path]:
    """生成单记录分析所需的全部图像。"""
    ensure_output_dirs()
    paths = [
        plot_raw_ecg(result, show),
        plot_filtered_ecg(result, show),
        plot_raw_vs_filtered(result, show),
        plot_spectrum_comparison(result, show),
        plot_filter_frequency_response(result, show),
        plot_pan_tompkins_stages(result, show),
        plot_r_peak_detection(result, show),
        plot_heart_rate_curve(result, show),
        plot_evaluation_result(result, show),
    ]
    return paths


def plot_batch_metrics(df, show: bool = False) -> list[Path]:
    """批量评估 F1 柱状图与 Sensitivity/Precision 散点图。"""
    ensure_output_dirs()
    if "error" in df.columns:
        valid = df[df["error"].isna() & df["f1"].notna()]
    else:
        valid = df.dropna(subset=["f1"])
    paths = []

    fig, ax = plt.subplots(figsize=(12, 5))
    if len(valid) > 0:
        ax.bar(valid["record"].astype(str), valid["f1"], color="#4c72b0", alpha=0.85)
        ax.set_ylim(0, 1.05)
    ax.set_xlabel("Record")
    ax.set_ylabel("F1-score")
    ax.set_title("Batch Evaluation — F1 by Record")
    ax.grid(True, axis="y", alpha=0.3)
    p1 = config.FIGURES_DIR / "batch_f1_bar.png"
    _save_or_show(fig, p1, show)
    paths.append(p1)

    fig, ax = plt.subplots(figsize=(8, 6))
    if len(valid) > 0:
        ax.scatter(valid["sensitivity"], valid["precision"], s=60, c="#55a868", alpha=0.8)
        for _, row in valid.iterrows():
            ax.annotate(str(row["record"]), (row["sensitivity"], row["precision"]),
                        fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Sensitivity")
    ax.set_ylabel("Precision")
    ax.set_title("Batch Evaluation — Sensitivity vs Precision")
    ax.grid(True, alpha=0.3)
    p2 = config.FIGURES_DIR / "batch_sensitivity_precision.png"
    _save_or_show(fig, p2, show)
    paths.append(p2)
    return paths


def plot_ablation_comparison(df, show: bool = False) -> Path:
    """消融实验分组柱状图：横轴为 config，按 record 分组着色。"""
    ensure_output_dirs()
    configs = list(config.ABLATION_CONFIGS)
    records = sorted(df["record"].astype(str).unique())
    x = np.arange(len(configs))
    n_rec = len(records)
    width = 0.8 / max(n_rec, 1)
    colors = ["#4c72b0", "#c44e52", "#55a868", "#8172b3"]

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, rec in enumerate(records):
        sub = df[df["record"].astype(str) == rec].set_index("config")
        f1_vals = [float(sub.loc[c, "f1"]) if c in sub.index else 0.0 for c in configs]
        offset = (i - (n_rec - 1) / 2) * width
        ax.bar(
            x + offset, f1_vals, width, label=f"Record {rec}",
            color=colors[i % len(colors)], alpha=0.85,
        )

    short_labels = [c.replace("full_pan_tompkins_", "full_").replace("_", "\n") for c in configs]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=12, ha="right", fontsize=8)
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Processing Configuration")
    ax.set_ylim(0, 1.05)
    ax.set_title("Ablation Study — F1 by Configuration and Record")
    ax.legend(title="Record")
    ax.grid(True, axis="y", alpha=0.3)
    path = config.FIGURES_DIR / "ablation_f1_comparison.png"
    _save_or_show(fig, path, show)
    return path


def plot_fir_iir_waveform(
    time_axis, raw, iir_sig, fir_sig, record_name, show: bool = False
) -> Path:
    """FIR 与 IIR 滤波后波形对比（局部放大）。"""
    ensure_output_dirs()
    n_show = min(len(time_axis), int(5 * 360))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(time_axis[:n_show], iir_sig[:n_show], color="#2ca02c", lw=0.8, label="IIR")
    axes[0].plot(time_axis[:n_show], fir_sig[:n_show], color="#d62728", lw=0.8,
                 alpha=0.7, label="FIR")
    axes[0].set_ylabel("Amplitude (mV)")
    axes[0].set_title(f"FIR vs IIR Filtered Waveform — Record {record_name} (first 5 s)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    diff = iir_sig[:n_show] - fir_sig[:n_show]
    axes[1].plot(time_axis[:n_show], diff, color="#9467bd", lw=0.8)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Difference (mV)")
    axes[1].set_title("IIR − FIR")
    axes[1].grid(True, alpha=0.3)
    path = config.FIGURES_DIR / "fir_iir_waveform_comparison.png"
    _save_or_show(fig, path, show)
    return path


def plot_fir_iir_frequency_response(
    b_iir, a_iir, taps_fir, fs, show: bool = False
) -> Path:
    """FIR 与 IIR 幅频响应对比。"""
    ensure_output_dirs()
    f_iir, mag_iir = compute_frequency_response(b_iir, a_iir, fs)
    f_fir, mag_fir = compute_frequency_response(taps_fir, np.array([1.0]), fs)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(f_iir, mag_iir, label=f"IIR (order={config.IIR_BANDPASS_ORDER})", color="#2ca02c")
    ax.plot(f_fir, mag_fir, label=f"FIR ({config.FIR_NUMTAPS} taps, {config.FIR_WINDOW_TYPE})",
            color="#d62728", alpha=0.85)
    ax.set_xlim(0, min(80, fs / 2))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("FIR vs IIR Bandpass Frequency Response")
    ax.axvline(config.BANDPASS_LOW_HZ, color="gray", ls="--", alpha=0.5)
    ax.axvline(config.BANDPASS_HIGH_HZ, color="gray", ls="--", alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = config.FIGURES_DIR / "fir_iir_frequency_response.png"
    _save_or_show(fig, path, show)
    return path


def plot_noise_robustness(df, show: bool = False) -> Path:
    """噪声强度 vs SNR / F1 曲线。"""
    ensure_output_dirs()
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(df["gaussian_snr_db"], df["snr_before_db"], "o-", label="SNR before", color="#1f77b4")
    ax1.plot(df["gaussian_snr_db"], df["snr_after_db"], "s-", label="SNR after (filtered domain)",
             color="#2ca02c")
    ax1.set_xlabel("Injected Gaussian SNR (dB)")
    ax1.set_ylabel("SNR (dB)")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    if "f1" in df.columns and df["f1"].notna().any():
        ax2.plot(df["gaussian_snr_db"], df["f1"], "^--", label="F1-score", color="#d62728")
        ax2.set_ylabel("F1-score")
        ax2.set_ylim(0, 1.05)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")
    ax1.set_title("Noise Robustness — SNR and Detection F1 vs Noise Level")
    path = config.FIGURES_DIR / "noise_robustness.png"
    _save_or_show(fig, path, show)
    return path


def plot_offline_vs_causal(
    time_axis, offline, causal, record_name, rmse,
    duration_sec: float = 10.0, show: bool = False,
) -> Path:
    """离线零相位 vs 因果滤波波形对比。"""
    ensure_output_dirs()
    n_show = min(len(time_axis), int(5 * 360))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(time_axis[:n_show], offline[:n_show], label="Offline (filtfilt)", color="#2ca02c", lw=0.8)
    axes[0].plot(time_axis[:n_show], causal[:n_show], label="Causal (lfilter)", color="#ff7f0e", lw=0.8)
    axes[0].set_ylabel("Amplitude (mV)")
    axes[0].set_title(f"Offline Zero-Phase vs Causal Filter — Record {record_name}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(time_axis[:n_show], offline[:n_show] - causal[:n_show], color="#9467bd", lw=0.8)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Difference (mV)")
    axes[1].set_title(f"Difference (RMSE on steady segment ≈ {rmse:.4f})")
    axes[1].grid(True, alpha=0.3)
    path = record_figure_path("offline_vs_causal_comparison", record_name, duration_sec)
    _save_or_show(fig, path, show)
    return path
