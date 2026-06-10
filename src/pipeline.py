"""单条记录的分析流水线。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config
from .data_loader import load_record
from .filters import preprocess_ecg
from .metrics import (
    compute_detection_metrics,
    compute_heart_rates,
    compute_hrv_metrics,
    compute_rr_intervals,
    metrics_to_dataframe,
)
from .pan_tompkins import detect_r_peaks
from .utils import AnalysisResult, ensure_output_dirs


def run_analysis(
    record_name: str = config.DEFAULT_RECORD,
    start_sec: float = config.DEFAULT_START_SEC,
    duration_sec: float = config.DEFAULT_DURATION_SEC,
    channel: str | int | None = None,
    powerline_hz: float | None = config.DEFAULT_POWERLINE_HZ,
    filter_type: str = config.DEFAULT_FILTER_TYPE,
    data_dir: Path | None = None,
    save_outputs: bool = False,
    show_plots: bool = False,
) -> AnalysisResult:
    ensure_output_dirs()

    ecg = load_record(record_name, start_sec, duration_sec, channel, data_dir)
    fs = ecg.fs
    time_axis = np.arange(len(ecg.signal)) / fs

    filtered, filter_info = preprocess_ecg(
        ecg.signal, fs, powerline_hz=powerline_hz, filter_type=filter_type
    )
    r_peaks, pan_stages = detect_r_peaks(filtered, fs)

    rr = compute_rr_intervals(r_peaks, fs)
    hr = compute_heart_rates(rr)
    hrv = compute_hrv_metrics(rr)
    det = compute_detection_metrics(r_peaks, ecg.reference_peaks, fs)

    result = AnalysisResult(
        record_name=record_name, fs=fs, channel_name=ecg.channel_name,
        start_sec=start_sec, duration_sec=duration_sec, time_axis=time_axis,
        raw_signal=ecg.signal, filtered_signal=filtered,
        filter_type=filter_type, powerline_hz=powerline_hz,
        r_peaks=r_peaks, reference_peaks=ecg.reference_peaks,
        rr_intervals_sec=rr, heart_rates_bpm=hr,
        hrv_metrics=hrv, detection_metrics=det,
        pan_stages=pan_stages, filter_info=filter_info,
    )

    if save_outputs or show_plots:
        from . import visualization
        import pandas as pd

        visualization.generate_all_figures(result, show=show_plots)

        metrics_to_dataframe(det, extra={
            "record": record_name, "channel": ecg.channel_name,
            "start_sec": start_sec, "duration_sec": duration_sec,
            "filter_type": filter_type, "powerline_hz": powerline_hz, **hrv,
        }).to_csv(config.RESULTS_DIR / "metrics.csv", index=False)

        pd.DataFrame({
            "r_peak_sample": r_peaks,
            "r_peak_time_sec": r_peaks / fs,
        }).to_csv(config.RESULTS_DIR / "r_peaks.csv", index=False)

        if len(rr) > 0:
            pd.DataFrame({
                "rr_interval_sec": rr, "heart_rate_bpm": hr,
            }).to_csv(config.RESULTS_DIR / "rr_intervals.csv", index=False)

    return result
