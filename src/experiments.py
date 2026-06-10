"""批量跑实验、出图、写 CSV。"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, visualization
from .data_loader import load_record
from .filters import (
    compare_offline_vs_causal,
    design_bandpass_fir,
    design_bandpass_iir,
    offline_zero_phase_filter,
    preprocess_ecg,
    run_noise_injection_experiment,
)
from .metrics import compute_detection_metrics
from .pan_tompkins import detect_ablation
from .pipeline import run_analysis
from .utils import ensure_output_dirs

logger = logging.getLogger(__name__)


def run_batch_evaluation(
    records: list[str] | None = None,
    start_sec: float = 0.0,
    duration_sec: float = None,
    powerline_hz: float = 60.0,
    filter_type: str = "iir",
    data_dir: Path | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    多记录批量评估，单条失败不中断，结果写入 batch_metrics.csv。
    """
    ensure_output_dirs()
    recs = records or config.BATCH_RECORDS
    dur = duration_sec if duration_sec is not None else config.DEFAULT_BATCH_DURATION_SEC
    rows = []

    for rec in recs:
        try:
            result = run_analysis(
                record_name=rec,
                start_sec=start_sec,
                duration_sec=dur,
                powerline_hz=powerline_hz,
                filter_type=filter_type,
                data_dir=data_dir,
                save_outputs=False,
            )
            m = result.detection_metrics
            rows.append({
                "record": rec,
                "duration_sec": dur,
                "tp": m.get("tp"),
                "fp": m.get("fp"),
                "fn": m.get("fn"),
                "sensitivity": m.get("sensitivity"),
                "precision": m.get("precision"),
                "f1": m.get("f1_score") if m.get("f1_score") is not None else 0.0,
                "mean_abs_error_ms": m.get("mean_timing_error_ms"),
                "median_abs_error_ms": m.get("median_timing_error_ms"),
                "num_ref_beats": m.get("num_ref_beats"),
                "num_detected_beats": m.get("num_detected_beats"),
                "error": None,
            })
        except Exception as e:
            warnings.warn(f"Record {rec} 评估失败: {e}")
            logger.warning("Record %s failed: %s", rec, e)
            rows.append({
                "record": rec,
                "duration_sec": dur,
                "error": str(e),
            })

    df = pd.DataFrame(rows)
    if save:
        out = config.RESULTS_DIR / "batch_metrics.csv"
        df.to_csv(out, index=False)
        visualization.plot_batch_metrics(df)
    return df


def _run_ablation_on_record(
    rec: str,
    start_sec: float,
    dur: float,
    powerline_hz: float,
    data_dir: Path | None,
) -> list[dict]:
    """在单条记录上运行全部消融配置。"""
    ecg = load_record(rec, start_sec, dur, data_dir=data_dir)
    rows = []
    for cfg_name in config.ABLATION_CONFIGS:
        peaks = detect_ablation(cfg_name, ecg.signal, ecg.fs, powerline_hz)
        m = compute_detection_metrics(peaks, ecg.reference_peaks, ecg.fs)
        rows.append({
            "record": rec,
            "duration_sec": dur,
            "config": cfg_name,
            "tp": m.get("tp"),
            "fp": m.get("fp"),
            "fn": m.get("fn"),
            "sensitivity": m.get("sensitivity"),
            "precision": m.get("precision"),
            "f1": m.get("f1_score") if m.get("f1_score") is not None else 0.0,
            "mean_abs_error_ms": m.get("mean_timing_error_ms"),
        })
    return rows


def run_ablation_study(
    records: list[str] | None = None,
    start_sec: float = 0.0,
    duration_sec: float = None,
    powerline_hz: float = 60.0,
    data_dir: Path | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    多记录消融实验：对比不同 DSP 配置在各记录上的检测性能。

    默认在 record 100（较干净）与 record 207（较困难）上运行。
    """
    ensure_output_dirs()
    recs = records or config.ABLATION_RECORDS
    dur = duration_sec if duration_sec is not None else config.DEFAULT_BATCH_DURATION_SEC
    rows = []

    for rec in recs:
        try:
            rows.extend(
                _run_ablation_on_record(rec, start_sec, dur, powerline_hz, data_dir)
            )
        except Exception as e:
            warnings.warn(f"消融实验 record {rec} 失败: {e}")
            logger.warning("Ablation record %s failed: %s", rec, e)

    df = pd.DataFrame(rows)
    if save and not df.empty:
        df.to_csv(config.RESULTS_DIR / "ablation_metrics.csv", index=False)
        visualization.plot_ablation_comparison(df)
    return df


def run_filter_comparison_experiment(
    record_name: str = None,
    start_sec: float = 0.0,
    duration_sec: float = None,
    powerline_hz: float = 60.0,
    data_dir: Path | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """FIR vs IIR 对比：指标、阶数、耗时、波形与频响。"""
    ensure_output_dirs()
    rec = record_name or config.DEFAULT_RECORD
    dur = duration_sec if duration_sec is not None else config.DEFAULT_BATCH_DURATION_SEC
    ecg = load_record(rec, start_sec, dur, data_dir=data_dir)
    fs = ecg.fs
    rows = []
    filtered_signals = {}

    for ft in ("iir", "fir"):
        result = run_analysis(
            record_name=rec,
            start_sec=start_sec,
            duration_sec=dur,
            powerline_hz=powerline_hz,
            filter_type=ft,
            data_dir=data_dir,
            save_outputs=False,
        )
        info = result.filter_info
        m = result.detection_metrics
        filtered_signals[ft] = result.filtered_signal
        rows.append({
            "record": rec,
            "filter_type": ft,
            "design": info.get("design"),
            "order": info.get("order"),
            "numtaps": info.get("numtaps"),
            "window": info.get("window"),
            "low_hz": info.get("low_hz"),
            "high_hz": info.get("high_hz"),
            "filter_time_sec": info.get("elapsed_sec"),
            "sensitivity": m.get("sensitivity"),
            "precision": m.get("precision"),
            "f1": m.get("f1_score") if m.get("f1_score") is not None else 0.0,
            "mean_abs_error_ms": m.get("mean_timing_error_ms"),
        })

    df = pd.DataFrame(rows)
    if save:
        df.to_csv(config.RESULTS_DIR / "filter_comparison.csv", index=False)
        time_axis = np.arange(len(ecg.signal)) / fs
        visualization.plot_fir_iir_waveform(
            time_axis, ecg.signal, filtered_signals["iir"], filtered_signals["fir"], rec
        )
        b_iir, a_iir = design_bandpass_iir(fs)
        taps_fir = design_bandpass_fir(fs)
        visualization.plot_fir_iir_frequency_response(
            b_iir, a_iir, taps_fir, fs
        )
    return df


def run_noise_robustness_experiment(
    record_name: str = None,
    start_sec: float = 0.0,
    duration_sec: float = None,
    powerline_hz: float = 60.0,
    filter_type: str = "iir",
    data_dir: Path | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """多档高斯噪声强度下的 SNR 与 F1 变化。"""
    ensure_output_dirs()
    rec = record_name or config.DEFAULT_RECORD
    dur = duration_sec if duration_sec is not None else config.DEFAULT_BATCH_DURATION_SEC
    ecg = load_record(rec, start_sec, dur, data_dir=data_dir)
    snr_levels = [25.0, 20.0, 15.0, 10.0, 5.0]
    rows = []

    for snr_db in snr_levels:
        exp = run_noise_injection_experiment(
            ecg.signal,
            ecg.fs,
            powerline_hz=powerline_hz,
            filter_type=filter_type,
            gaussian_snr_db=snr_db,
            reference_peaks=ecg.reference_peaks,
        )
        rows.append({
            "record": rec,
            "duration_sec": dur,
            "gaussian_snr_db": snr_db,
            "snr_before_db": exp["snr_before_db"],
            "snr_after_db": exp["snr_after_db"],
            "snr_improvement_db": exp["snr_improvement_db"],
            "f1": exp["f1_score"],
        })

    df = pd.DataFrame(rows)
    if save:
        df.to_csv(config.RESULTS_DIR / "noise_injection_results.csv", index=False)
        visualization.plot_noise_robustness(df)
    return df


def run_offline_causal_experiment(
    record_name: str = None,
    start_sec: float = 0.0,
    duration_sec: float = 10.0,
    powerline_hz: float = 60.0,
    filter_type: str = "iir",
    data_dir: Path | None = None,
    save: bool = True,
) -> dict:
    """离线零相位 vs 因果滤波对比实验。"""
    ensure_output_dirs()
    rec = record_name or config.DEFAULT_RECORD
    ecg = load_record(rec, start_sec, duration_sec, data_dir=data_dir)
    cmp = compare_offline_vs_causal(
        ecg.signal, ecg.fs, powerline_hz, filter_type
    )
    if save:
        time_axis = np.arange(len(ecg.signal)) / ecg.fs
        visualization.plot_offline_vs_causal(
            time_axis, cmp["offline"], cmp["causal"], rec, cmp["rmse"],
            duration_sec=duration_sec,
        )
    return cmp
