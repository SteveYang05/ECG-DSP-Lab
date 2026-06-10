"""ECG 滤波：高通、陷波、带通，以及噪声注入辅助。"""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from scipy import signal

from . import config
from .utils import normalize_freq


FilterType = Literal["iir", "fir"]


def remove_dc_component(sig: np.ndarray) -> np.ndarray:
    return sig - np.mean(sig)


def design_highpass(fs: float, cutoff_hz: float = None, order: int = 2):
    cutoff = cutoff_hz or config.HIGHPASS_CUTOFF_HZ
    wn = normalize_freq(cutoff, fs)
    b, a = signal.butter(order, wn, btype="high", analog=False)
    return b, a


def apply_highpass(sig: np.ndarray, fs: float, cutoff_hz: float = None) -> np.ndarray:
    b, a = design_highpass(fs, cutoff_hz)
    return signal.filtfilt(b, a, sig)


def design_notch(fs: float, freq_hz: float, q: float = None):
    q_val = q or config.NOTCH_Q
    w0 = freq_hz / (fs / 2.0)
    b, a = signal.iirnotch(w0, q_val)
    return b, a


def apply_notch(sig: np.ndarray, fs: float, freq_hz: float) -> np.ndarray:
    b, a = design_notch(fs, freq_hz)
    return signal.filtfilt(b, a, sig)


def design_bandpass_iir(
    fs: float,
    low_hz: float = None,
    high_hz: float = None,
    order: int = None,
):
    low = low_hz or config.BANDPASS_LOW_HZ
    high = high_hz or config.BANDPASS_HIGH_HZ
    ord_val = order or config.IIR_BANDPASS_ORDER
    wn = [normalize_freq(low, fs), normalize_freq(high, fs)]
    b, a = signal.butter(ord_val, wn, btype="band", analog=False)
    return b, a


def apply_bandpass_iir(
    sig: np.ndarray,
    fs: float,
    low_hz: float = None,
    high_hz: float = None,
) -> tuple[np.ndarray, dict]:
    b, a = design_bandpass_iir(fs, low_hz, high_hz)
    t0 = time.perf_counter()
    filtered = signal.filtfilt(b, a, sig)
    elapsed = time.perf_counter() - t0
    info = {
        "type": "iir",
        "design": "Butterworth bandpass",
        "order": config.IIR_BANDPASS_ORDER,
        "numtaps": None,
        "window": None,
        "low_hz": low_hz or config.BANDPASS_LOW_HZ,
        "high_hz": high_hz or config.BANDPASS_HIGH_HZ,
        "b": b,
        "a": a,
        "elapsed_sec": elapsed,
    }
    return filtered, info


def design_bandpass_fir(
    fs: float,
    low_hz: float = None,
    high_hz: float = None,
    numtaps: int = None,
):
    low = low_hz or config.BANDPASS_LOW_HZ
    high = high_hz or config.BANDPASS_HIGH_HZ
    ntaps = numtaps or config.FIR_NUMTAPS
    taps = signal.firwin(
        ntaps,
        [low, high],
        pass_zero=False,
        fs=fs,
        window="hamming",
    )
    return taps


def apply_bandpass_fir(
    sig: np.ndarray,
    fs: float,
    low_hz: float = None,
    high_hz: float = None,
) -> tuple[np.ndarray, dict]:
    taps = design_bandpass_fir(fs, low_hz, high_hz)
    t0 = time.perf_counter()
    filtered = signal.filtfilt(taps, [1.0], sig)
    elapsed = time.perf_counter() - t0
    info = {
        "type": "fir",
        "design": "window method (firwin)",
        "order": None,
        "numtaps": len(taps),
        "window": config.FIR_WINDOW_TYPE,
        "low_hz": low_hz or config.BANDPASS_LOW_HZ,
        "high_hz": high_hz or config.BANDPASS_HIGH_HZ,
        "taps": taps,
        "b": taps,
        "a": np.array([1.0]),
        "elapsed_sec": elapsed,
    }
    return filtered, info


def design_qrs_bandpass(fs: float, low_hz: float = None, high_hz: float = None):
    low = low_hz or config.QRS_BANDPASS_LOW_HZ
    high = high_hz or config.QRS_BANDPASS_HIGH_HZ
    wn = [normalize_freq(low, fs), normalize_freq(high, fs)]
    b, a = signal.butter(2, wn, btype="band", analog=False)
    return b, a


def apply_qrs_bandpass(sig: np.ndarray, fs: float) -> np.ndarray:
    b, a = design_qrs_bandpass(fs)
    return signal.filtfilt(b, a, sig)


def compute_frequency_response(
    b: np.ndarray,
    a: np.ndarray,
    fs: float,
    n_points: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    w, h = signal.freqz(b, a, worN=n_points, fs=fs)
    magnitude_db = 20 * np.log10(np.abs(h) + 1e-12)
    return w, magnitude_db


def preprocess_ecg(
    sig: np.ndarray,
    fs: float,
    powerline_hz: float | None = None,
    filter_type: FilterType = "iir",
    low_hz: float = None,
    high_hz: float = None,
) -> tuple[np.ndarray, dict]:
    x = remove_dc_component(sig)
    x = apply_highpass(x, fs)
    if powerline_hz is not None:
        x = apply_notch(x, fs, powerline_hz)
    if filter_type == "fir":
        x, info = apply_bandpass_fir(x, fs, low_hz, high_hz)
    else:
        x, info = apply_bandpass_iir(x, fs, low_hz, high_hz)

    info["powerline_hz"] = powerline_hz
    info["highpass_cutoff"] = config.HIGHPASS_CUTOFF_HZ
    info["bandpass"] = (
        low_hz or config.BANDPASS_LOW_HZ,
        high_hz or config.BANDPASS_HIGH_HZ,
    )
    return x, info


def compute_fft_spectrum(
    sig: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(sig)
    window = np.hanning(n)
    x_win = sig * window
    fft_vals = np.fft.rfft(x_win)
    magnitude = np.abs(fft_vals) * 2 / n
    freqs_hz = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs_hz, magnitude


def inject_baseline_wander(
    sig: np.ndarray,
    fs: float,
    freq_hz: float = 0.2,
    amplitude: float = None,
) -> np.ndarray:
    t = np.arange(len(sig)) / fs
    amp = amplitude if amplitude is not None else 0.5 * np.std(sig)
    return amp * np.sin(2 * np.pi * freq_hz * t)


def inject_powerline_noise(
    sig: np.ndarray,
    fs: float,
    freq_hz: float = 60.0,
    amplitude: float = None,
) -> np.ndarray:
    t = np.arange(len(sig)) / fs
    amp = amplitude if amplitude is not None else 0.1 * np.std(sig)
    return amp * np.sin(2 * np.pi * freq_hz * t)


def inject_gaussian_noise(
    sig: np.ndarray,
    snr_db: float = 20.0,
) -> np.ndarray:
    p_sig = np.mean(sig ** 2)
    p_noise = p_sig / (10 ** (snr_db / 10))
    noise = np.random.randn(len(sig)) * np.sqrt(p_noise)
    return noise


def _snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    err = reference - test
    p_ref = np.mean(reference ** 2)
    p_err = np.mean(err ** 2)
    if p_err < 1e-12:
        return float("inf")
    return float(10.0 * np.log10(p_ref / p_err))


def _apply_iir_causal(b: np.ndarray, a: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return signal.lfilter(b, a, sig)


def apply_highpass_causal(sig: np.ndarray, fs: float, cutoff_hz: float = None) -> np.ndarray:
    b, a = design_highpass(fs, cutoff_hz)
    return _apply_iir_causal(b, a, sig)


def apply_notch_causal(sig: np.ndarray, fs: float, freq_hz: float) -> np.ndarray:
    b, a = design_notch(fs, freq_hz)
    return _apply_iir_causal(b, a, sig)


def offline_zero_phase_filter(
    sig: np.ndarray,
    fs: float,
    powerline_hz: float | None = None,
    filter_type: FilterType = "iir",
    low_hz: float = None,
    high_hz: float = None,
) -> tuple[np.ndarray, dict]:
    return preprocess_ecg(sig, fs, powerline_hz, filter_type, low_hz, high_hz)


def causal_filter(
    sig: np.ndarray,
    fs: float,
    powerline_hz: float | None = None,
    filter_type: FilterType = "iir",
    low_hz: float = None,
    high_hz: float = None,
) -> np.ndarray:
    x = remove_dc_component(sig)
    x = apply_highpass_causal(x, fs)
    if powerline_hz is not None:
        x = apply_notch_causal(x, fs, powerline_hz)
    low = low_hz or config.BANDPASS_LOW_HZ
    high = high_hz or config.BANDPASS_HIGH_HZ
    if filter_type == "fir":
        taps = design_bandpass_fir(fs, low, high)
        x = _apply_iir_causal(taps, np.array([1.0]), x)
    else:
        b, a = design_bandpass_iir(fs, low, high)
        x = _apply_iir_causal(b, a, x)
    return x


def compare_offline_vs_causal(
    sig: np.ndarray,
    fs: float,
    powerline_hz: float | None = None,
    filter_type: FilterType = "iir",
) -> dict:
    offline, _ = offline_zero_phase_filter(sig, fs, powerline_hz, filter_type)
    causal = causal_filter(sig, fs, powerline_hz, filter_type)
    n = min(len(offline), len(causal))
    skip = int(0.5 * fs)  # 跳过开头瞬态
    if n > 2 * skip:
        o_seg = offline[skip:n - skip]
        c_seg = causal[skip:n - skip]
        rmse = float(np.sqrt(np.mean((o_seg - c_seg) ** 2)))
    else:
        rmse = float(np.sqrt(np.mean((offline - causal) ** 2)))
    return {
        "offline": offline,
        "causal": causal,
        "rmse": rmse,
        "max_diff": float(np.max(np.abs(offline - causal))),
        "note": "filtfilt: zero-phase offline; lfilter: causal with group delay",
    }


def run_noise_injection_experiment(
    clean_sig: np.ndarray,
    fs: float,
    powerline_hz: float = 60.0,
    filter_type: FilterType = "iir",
    gaussian_snr_db: float = 15.0,
    reference_peaks: np.ndarray | None = None,
) -> dict:
    np.random.seed(42)
    baseline = inject_baseline_wander(clean_sig, fs)
    powerline = inject_powerline_noise(clean_sig, fs, powerline_hz)
    gaussian = inject_gaussian_noise(clean_sig, snr_db=gaussian_snr_db)
    total_noise = baseline + powerline + gaussian
    noisy_sig = clean_sig + total_noise

    filtered_clean, _ = preprocess_ecg(
        clean_sig, fs, powerline_hz=powerline_hz, filter_type=filter_type
    )
    filtered_noisy, _ = preprocess_ecg(
        noisy_sig, fs, powerline_hz=powerline_hz, filter_type=filter_type
    )

    snr_before = _snr_db(clean_sig, noisy_sig)
    snr_after = _snr_db(filtered_clean, filtered_noisy)

    f1_score = None
    if reference_peaks is not None and len(reference_peaks) > 0:
        from .pan_tompkins import detect_r_peaks
        from .metrics import compute_detection_metrics

        peaks, _ = detect_r_peaks(filtered_noisy, fs)
        m = compute_detection_metrics(peaks, reference_peaks, fs)
        f1_score = m.get("f1_score")

    return {
        "gaussian_snr_db": gaussian_snr_db,
        "snr_before_db": snr_before,
        "snr_after_db": snr_after,
        "snr_improvement_db": snr_after - snr_before,
        "f1_score": f1_score,
        "noisy_signal": noisy_sig,
        "filtered_clean": filtered_clean,
        "filtered_noisy": filtered_noisy,
    }
