"""一些小工具和数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import config


def ensure_output_dirs() -> None:
    for d in (config.FIGURES_DIR, config.REPORTS_DIR, config.RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def normalize_freq(freq_hz: float, fs: float) -> float:
    return freq_hz / (fs / 2.0)


def record_figure_filename(base: str, record: str, duration_sec: float) -> str:
    dur = int(round(duration_sec)) if abs(duration_sec - round(duration_sec)) < 1e-6 else duration_sec
    return f"{base}_record{record}_{dur}s.png"


def record_figure_path(base: str, record: str, duration_sec: float) -> Path:
    return config.FIGURES_DIR / record_figure_filename(base, record, duration_sec)


@dataclass
class PanTompkinsStages:
    bandpassed: np.ndarray
    differentiated: np.ndarray
    squared: np.ndarray
    integrated: np.ndarray
    threshold: np.ndarray
    detected_peaks: np.ndarray


@dataclass
class AnalysisResult:
    record_name: str
    fs: float
    channel_name: str
    start_sec: float
    duration_sec: float
    time_axis: np.ndarray
    raw_signal: np.ndarray
    filtered_signal: np.ndarray
    filter_type: str
    powerline_hz: float | None
    r_peaks: np.ndarray
    reference_peaks: np.ndarray | None
    rr_intervals_sec: np.ndarray
    heart_rates_bpm: np.ndarray
    hrv_metrics: dict[str, float]
    detection_metrics: dict[str, Any]
    pan_stages: PanTompkinsStages
    filter_info: dict[str, Any] = field(default_factory=dict)
