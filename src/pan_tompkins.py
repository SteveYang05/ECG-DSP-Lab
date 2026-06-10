"""Pan-Tompkins 风格的 QRS 检测。"""

from __future__ import annotations

import numpy as np
from scipy import signal

from . import config
from .filters import apply_qrs_bandpass
from .utils import PanTompkinsStages


def derivative_filter(sig: np.ndarray, fs: float) -> np.ndarray:
    # 五点微分 [-1,-2,0,2,1]/8
    h = np.array([-1, -2, 0, 2, 1], dtype=float) / 8.0
    diff_sig = np.convolve(sig, h, mode="same")
    return diff_sig


def squaring(sig: np.ndarray) -> np.ndarray:
    return sig ** 2


def moving_window_integration(
    sig: np.ndarray,
    fs: float,
    window_ms: float = None,
) -> np.ndarray:
    window_ms_val = window_ms or config.INTEGRATION_WINDOW_MS
    window_samples = max(1, int(round(window_ms_val / 1000.0 * fs)))
    kernel = np.ones(window_samples) / window_samples
    integrated = np.convolve(sig, kernel, mode="same")
    return integrated


def _adaptive_threshold_detect(
    integrated: np.ndarray,
    fs: float,
    threshold_factor: float = None,
    refractory_ms: float = None,
) -> tuple[np.ndarray, np.ndarray]:
    # 简化版 SPKI/NPKI 自适应阈值
    thresh_factor = threshold_factor or config.THRESHOLD_FACTOR
    refractory_samples = int(
        round((refractory_ms or config.REFRACTORY_PERIOD_MS) / 1000.0 * fs)
    )

    n = len(integrated)
    threshold_line = np.zeros(n)
    peaks = []

    init_len = min(n, int(2 * fs))
    spki = 0.5 * np.max(integrated[:init_len]) if init_len > 0 else 1.0
    npki = 0.5 * np.mean(integrated[:init_len]) if init_len > 0 else 0.1
    weight = config.THRESHOLD_WEIGHT

    last_peak = -refractory_samples

    for i in range(n):
        thresh = npki + thresh_factor * (spki - npki)
        threshold_line[i] = thresh

        if integrated[i] > thresh and (i - last_peak) >= refractory_samples:
            search_start = max(0, i - int(0.05 * fs))
            search_end = min(n, i + int(0.05 * fs))
            local_peak = search_start + np.argmax(integrated[search_start:search_end])
            peaks.append(local_peak)
            last_peak = local_peak

            spki = weight * integrated[local_peak] + (1 - weight) * spki
        elif integrated[i] < 0.5 * thresh:
            npki = weight * integrated[i] + (1 - weight) * npki

    return np.array(peaks, dtype=int), threshold_line


def correct_r_peak_locations(
    ecg_filtered: np.ndarray,
    candidate_peaks: np.ndarray,
    fs: float,
    search_window_ms: float = None,
) -> np.ndarray:
    # 回到原始波形附近找真正的 R 峰
    search_ms = search_window_ms or config.PEAK_SEARCH_WINDOW_MS
    half_window = int(round(search_ms / 1000.0 * fs))
    n = len(ecg_filtered)
    corrected = []

    for pk in candidate_peaks:
        start = max(0, pk - half_window)
        end = min(n, pk + half_window + 1)
        segment = ecg_filtered[start:end]
        if np.max(segment) >= abs(np.min(segment)):
            local_idx = np.argmax(segment)
        else:
            local_idx = np.argmin(segment)
        corrected.append(start + local_idx)

    return np.array(corrected, dtype=int)


def detect_r_peaks(
    ecg_filtered: np.ndarray,
    fs: float,
    use_qrs_bandpass: bool = True,
    integration_window_ms: float = None,
    refractory_ms: float = None,
    threshold_factor: float = None,
) -> tuple[np.ndarray, PanTompkinsStages]:
    if use_qrs_bandpass:
        bandpassed = apply_qrs_bandpass(ecg_filtered, fs)
    else:
        bandpassed = ecg_filtered.copy()

    differentiated = derivative_filter(bandpassed, fs)
    squared = squaring(differentiated)
    integrated = moving_window_integration(squared, fs, window_ms=integration_window_ms)
    candidate_peaks, threshold_line = _adaptive_threshold_detect(
        integrated,
        fs,
        threshold_factor=threshold_factor,
        refractory_ms=refractory_ms,
    )

    r_peaks = correct_r_peak_locations(ecg_filtered, candidate_peaks, fs)
    r_peaks = _remove_duplicate_peaks(r_peaks, fs, refractory_ms)

    stages = PanTompkinsStages(
        bandpassed=bandpassed,
        differentiated=differentiated,
        squared=squared,
        integrated=integrated,
        threshold=threshold_line,
        detected_peaks=candidate_peaks,
    )

    return r_peaks, stages


def _remove_duplicate_peaks(
    peaks: np.ndarray,
    fs: float,
    refractory_ms: float = None,
) -> np.ndarray:
    if len(peaks) == 0:
        return peaks
    refractory = int(
        round((refractory_ms or config.REFRACTORY_PERIOD_MS) / 1000.0 * fs)
    )
    peaks = np.sort(peaks)
    kept = [peaks[0]]
    for p in peaks[1:]:
        if p - kept[-1] >= refractory:
            kept.append(p)
    return np.array(kept, dtype=int)


def detect_raw_threshold(
    raw_sig: np.ndarray,
    fs: float,
) -> np.ndarray:
    from .filters import remove_dc_component

    x = remove_dc_component(raw_sig)
    distance = int(round(config.REFRACTORY_PERIOD_MS / 1000.0 * fs))
    height = 0.5 * np.std(x)
    peaks, _ = signal.find_peaks(x, height=height, distance=distance)
    return peaks.astype(int)


def detect_bandpass_only(
    ecg_filtered: np.ndarray,
    fs: float,
) -> np.ndarray:
    bandpassed = apply_qrs_bandpass(ecg_filtered, fs)
    distance = int(round(config.REFRACTORY_PERIOD_MS / 1000.0 * fs))
    height = 0.4 * np.max(np.abs(bandpassed))
    peaks, _ = signal.find_peaks(
        np.abs(bandpassed), height=height, distance=distance
    )
    return correct_r_peak_locations(ecg_filtered, peaks.astype(int), fs)


def detect_bandpass_derivative_square(
    ecg_filtered: np.ndarray,
    fs: float,
) -> np.ndarray:
    bandpassed = apply_qrs_bandpass(ecg_filtered, fs)
    diff_sig = derivative_filter(bandpassed, fs)
    squared = squaring(diff_sig)
    distance = int(round(config.REFRACTORY_PERIOD_MS / 1000.0 * fs))
    height = 0.3 * np.max(squared)
    peaks, _ = signal.find_peaks(squared, height=height, distance=distance)
    return correct_r_peak_locations(ecg_filtered, peaks.astype(int), fs)


def detect_ablation(
    config_name: str,
    raw_sig: np.ndarray,
    fs: float,
    powerline_hz: float | None = None,
) -> np.ndarray:
    from .filters import preprocess_ecg

    if config_name == "raw_threshold":
        return detect_raw_threshold(raw_sig, fs)
    if config_name == "bandpass_only":
        filtered, _ = preprocess_ecg(raw_sig, fs, powerline_hz, "iir")
        return detect_bandpass_only(filtered, fs)
    if config_name == "bandpass_derivative_square":
        filtered, _ = preprocess_ecg(raw_sig, fs, powerline_hz, "iir")
        return detect_bandpass_derivative_square(filtered, fs)
    if config_name == "full_pan_tompkins_iir":
        filtered, _ = preprocess_ecg(raw_sig, fs, powerline_hz, "iir")
        peaks, _ = detect_r_peaks(filtered, fs)
        return peaks
    if config_name == "full_pan_tompkins_fir":
        filtered, _ = preprocess_ecg(raw_sig, fs, powerline_hz, "fir")
        peaks, _ = detect_r_peaks(filtered, fs)
        return peaks
    raise ValueError(f"unknown ablation config: {config_name}")
