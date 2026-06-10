"""读 MIT-BIH 本地记录（wfdb）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

from . import config


class DataLoadError(Exception):
    pass


@dataclass
class ECGRecord:
    name: str
    fs: float
    signal: np.ndarray
    channel_index: int
    channel_name: str
    channel_names: list[str]
    reference_peaks: np.ndarray | None
    annotation_symbols: list[str] | None
    start_sample: int
    n_samples: int


def validate_data_dir(data_dir: Path | None = None) -> Path:
    d = data_dir or config.DATA_DIR
    if not d.exists():
        raise DataLoadError(
            f"data dir not found: {d}\n"
            "download MIT-BIH from https://physionet.org/content/mitdb/1.0.0/ "
            "or set ECG_DATA_DIR"
        )
    return d


def scan_available_records(data_dir: Path | None = None) -> list[str]:
    d = validate_data_dir(data_dir)
    out = []
    for hea in sorted(d.glob("*.hea")):
        if (d / f"{hea.stem}.dat").exists():
            out.append(hea.stem)
    return out


def _select_channel(sig_names, n_channels, channel):
    if sig_names is None:
        sig_names = [f"ch{i}" for i in range(n_channels)]

    if channel is not None:
        if isinstance(channel, int):
            if channel < 0 or channel >= n_channels:
                raise DataLoadError(f"bad channel index {channel}")
            return channel, sig_names[channel]
        cu = str(channel).upper()
        for i, name in enumerate(sig_names):
            if name.upper() == cu:
                return i, name
        raise DataLoadError(f"channel '{channel}' not in {sig_names}")

    for i, name in enumerate(sig_names):
        if name.upper() == config.PREFERRED_LEAD:
            return i, name
    return 0, sig_names[0]


def _filter_beat_annotations(sample, symbol):
    symbols = [str(s) for s in symbol]
    mask = [s in config.BEAT_ANNOTATION_SYMBOLS for s in symbols]
    peaks = sample[mask]
    syms = [s for s, m in zip(symbols, mask) if m]
    return peaks.astype(int), syms


def load_record(
    record_name: str,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    channel: str | int | None = None,
    data_dir: Path | None = None,
    load_annotation: bool = True,
) -> ECGRecord:
    d = validate_data_dir(data_dir)
    record_path = str(d / record_name)

    if not (d / f"{record_name}.hea").exists() or not (d / f"{record_name}.dat").exists():
        raise DataLoadError(f"missing files for record {record_name}")

    try:
        hdr = wfdb.rdrecord(record_path, physical=False, sampto=1)
        fs = float(hdr.fs)
        start_sample = int(round(start_sec * fs))

        if duration_sec is not None:
            n_samples = int(round(duration_sec * fs))
            sampto = start_sample + n_samples
        else:
            n_samples = None
            sampto = None

        record = wfdb.rdrecord(
            record_path, channels=None,
            sampfrom=start_sample, sampto=sampto, physical=True,
        )
    except Exception as e:
        raise DataLoadError(f"wfdb read failed for {record_name}: {e}") from e

    fs = float(record.fs)
    sig_names = list(record.sig_name) if record.sig_name else None
    ch_idx, ch_name = _select_channel(sig_names, record.n_sig, channel)
    signal = record.p_signal[:, ch_idx].astype(float)

    if n_samples is None:
        n_samples = len(signal)

    reference_peaks = None
    annotation_symbols = None
    if load_annotation and (d / f"{record_name}.atr").exists():
        try:
            ann = wfdb.rdann(record_path, "atr")
            ref_peaks, ann_symbols = _filter_beat_annotations(ann.sample, ann.symbol)
            end_sample = start_sample + (n_samples if duration_sec else len(signal))
            mask = (ref_peaks >= start_sample) & (ref_peaks < end_sample)
            reference_peaks = ref_peaks[mask] - start_sample
            annotation_symbols = [s for s, m in zip(ann_symbols, mask) if m]
        except Exception:
            pass

    return ECGRecord(
        name=record_name, fs=fs, signal=signal,
        channel_index=ch_idx, channel_name=ch_name,
        channel_names=sig_names or [f"ch{i}" for i in range(record.n_sig)],
        reference_peaks=reference_peaks,
        annotation_symbols=annotation_symbols,
        start_sample=start_sample, n_samples=n_samples,
    )


def get_record_info(record_name: str, data_dir: Path | None = None) -> dict:
    d = validate_data_dir(data_dir)
    rec = wfdb.rdrecord(str(d / record_name), physical=False)
    return {
        "record": record_name,
        "fs": float(rec.fs),
        "n_samples": rec.sig_len,
        "duration_sec": rec.sig_len / rec.fs,
        "channels": list(rec.sig_name) if rec.sig_name else [],
    }
