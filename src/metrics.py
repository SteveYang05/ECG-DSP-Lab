"""R 波检测评估、心率与 HRV 指标计算。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import config


def match_peaks_one_to_one(
    detected: np.ndarray,
    reference: np.ndarray,
    fs: float,
    tolerance_sec: float = None,
) -> dict[str, Any]:
    """
    一对一匹配检测峰与参考标注。

    容忍窗口默认 150 ms：|t_detect - t_ref| <= tolerance 视为匹配。
    每个真实 R 波最多匹配一个检测峰，每个检测峰最多匹配一个真实 R 波。

    Returns
    -------
    dict with keys: tp, fp, fn, tp_pairs, fp_indices, fn_indices, timing_errors_ms
    """
    tol = tolerance_sec or config.MATCH_TOLERANCE_SEC
    tol_samples = int(round(tol * fs))

    detected = np.sort(detected.astype(int))
    reference = np.sort(reference.astype(int))

    matched_det = set()
    matched_ref = set()
    tp_pairs = []  # (detected_idx, reference_idx, error_ms)
    timing_errors = []

    for ref_pk in reference:
        # 在容忍窗口内找最近的未匹配检测峰
        distances = np.abs(detected - ref_pk)
        candidates = np.where(distances <= tol_samples)[0]
        best_det = None
        best_dist = tol_samples + 1

        for c in candidates:
            if c in matched_det:
                continue
            d = abs(detected[c] - ref_pk)
            if d < best_dist:
                best_dist = d
                best_det = c

        if best_det is not None:
            matched_det.add(best_det)
            matched_ref.add(ref_pk)
            error_ms = (detected[best_det] - ref_pk) / fs * 1000.0
            timing_errors.append(error_ms)
            tp_pairs.append((int(detected[best_det]), int(ref_pk), error_ms))

    tp = len(tp_pairs)
    fn_indices = [int(r) for r in reference if r not in matched_ref]
    fp_indices = [int(detected[i]) for i in range(len(detected)) if i not in matched_det]
    fp = len(fp_indices)
    fn = len(fn_indices)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tp_pairs": tp_pairs,
        "fp_indices": fp_indices,
        "fn_indices": fn_indices,
        "timing_errors_ms": timing_errors,
    }


def compute_detection_metrics(
    detected: np.ndarray,
    reference: np.ndarray | None,
    fs: float,
) -> dict[str, Any]:
    """
    计算 R 波检测性能指标。

    Sensitivity = TP / (TP + FN)
    Precision = TP / (TP + FP)
    F1 = 2 * P * R / (P + R)
    Mean absolute timing error (ms)
    """
    if reference is None or len(reference) == 0:
        return {
            "tp": None,
            "fp": None,
            "fn": None,
            "sensitivity": None,
            "precision": None,
            "f1_score": None,
            "mean_timing_error_ms": None,
            "note": "无参考标注，跳过评估",
        }

    match_result = match_peaks_one_to_one(detected, reference, fs)
    tp = match_result["tp"]
    fp = match_result["fp"]
    fn = match_result["fn"]

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )

    timing_errors = match_result["timing_errors_ms"]
    abs_errors = [abs(e) for e in timing_errors]
    mean_timing_error = float(np.mean(abs_errors)) if abs_errors else None
    median_timing_error = float(np.median(abs_errors)) if abs_errors else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "sensitivity": sensitivity,
        "precision": precision,
        "f1_score": f1,
        "mean_timing_error_ms": mean_timing_error,
        "median_timing_error_ms": median_timing_error,
        "num_ref_beats": len(reference),
        "num_detected_beats": len(detected),
        "tp_pairs": match_result["tp_pairs"],
        "fp_indices": match_result["fp_indices"],
        "fn_indices": match_result["fn_indices"],
        "timing_errors_ms": timing_errors,
    }


def compute_rr_intervals(r_peaks: np.ndarray, fs: float) -> np.ndarray:
    """计算 RR 间期（秒）。"""
    if len(r_peaks) < 2:
        return np.array([])
    return np.diff(r_peaks) / fs


def compute_heart_rates(rr_intervals_sec: np.ndarray) -> np.ndarray:
    """由 RR 间期计算瞬时心率 (BPM)。"""
    if len(rr_intervals_sec) == 0:
        return np.array([])
    return 60.0 / rr_intervals_sec


def compute_hrv_metrics(rr_intervals_sec: np.ndarray) -> dict[str, float]:
    """
    计算基础 HRV 指标。

    - mean_rr: 平均 RR 间期 (s)
    - sdnn: RR 间期标准差 (s)
    - rmssd: 相邻 RR 差值均方根的平方根 (s)
    """
    if len(rr_intervals_sec) == 0:
        return {
            "mean_rr_sec": np.nan,
            "sdnn_sec": np.nan,
            "rmssd_sec": np.nan,
            "mean_hr_bpm": np.nan,
            "min_hr_bpm": np.nan,
            "max_hr_bpm": np.nan,
        }

    hr = compute_heart_rates(rr_intervals_sec)
    diff_rr = np.diff(rr_intervals_sec)

    return {
        "mean_rr_sec": float(np.mean(rr_intervals_sec)),
        "sdnn_sec": float(np.std(rr_intervals_sec, ddof=1)) if len(rr_intervals_sec) > 1 else 0.0,
        "rmssd_sec": float(np.sqrt(np.mean(diff_rr ** 2))) if len(diff_rr) > 0 else 0.0,
        "mean_hr_bpm": float(np.mean(hr)),
        "min_hr_bpm": float(np.min(hr)),
        "max_hr_bpm": float(np.max(hr)),
    }


def metrics_to_dataframe(metrics: dict[str, Any], extra: dict | None = None) -> pd.DataFrame:
    """将指标字典转为单行 DataFrame。"""
    row = {**metrics}
    if extra:
        row.update(extra)
    # 移除不可序列化的字段
    for key in ("tp_pairs", "fp_indices", "fn_indices", "timing_errors_ms", "note"):
        row.pop(key, None)
    return pd.DataFrame([row])


def sensitivity_analysis(
    record_name: str,
    start_sec: float = 0.0,
    duration_sec: float = 10.0,
    powerline_hz: float = 60.0,
    data_dir=None,
) -> pd.DataFrame:
    """
    参数敏感性分析：带通截止频率、积分窗长、阈值系数。
    """
    from .data_loader import load_record
    from .filters import preprocess_ecg
    from .pan_tompkins import detect_r_peaks

    ecg = load_record(record_name, start_sec, duration_sec, data_dir=data_dir)
    rows = []

    bandpass_configs = [(0.5, 30), (0.5, 40), (1.0, 40)]
    integration_windows = [100, 150, 200]
    threshold_factors = [0.25, 0.35, 0.45]

    for low, high in bandpass_configs:
        for win_ms in integration_windows:
            for thresh in threshold_factors:
                filtered, _ = preprocess_ecg(
                    ecg.signal, ecg.fs, powerline_hz, "iir", low, high
                )
                peaks, _ = detect_r_peaks(
                    filtered,
                    ecg.fs,
                    integration_window_ms=win_ms,
                    threshold_factor=thresh,
                )
                m = compute_detection_metrics(
                    peaks, ecg.reference_peaks, ecg.fs
                )
                rows.append({
                    "bandpass_low_hz": low,
                    "bandpass_high_hz": high,
                    "integration_window_ms": win_ms,
                    "threshold_factor": thresh,
                    "f1_score": m.get("f1_score"),
                    "sensitivity": m.get("sensitivity"),
                    "precision": m.get("precision"),
                })

    return pd.DataFrame(rows)
