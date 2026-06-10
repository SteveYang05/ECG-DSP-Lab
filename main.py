#!/usr/bin/env python3
"""命令行入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.data_loader import scan_available_records, validate_data_dir
from src.experiments import (
    run_ablation_study,
    run_batch_evaluation,
    run_filter_comparison_experiment,
    run_noise_robustness_experiment,
    run_offline_causal_experiment,
)
from src.metrics import sensitivity_analysis
from src.pipeline import run_analysis
from src.utils import ensure_output_dirs


def print_metrics(result) -> None:
    m = result.detection_metrics
    hrv = result.hrv_metrics
    print("\n" + "=" * 50)
    print(f"Record: {result.record_name} | Channel: {result.channel_name}")
    print(f"fs={result.fs} Hz | Duration={result.duration_sec}s")
    print("=" * 50)
    print("\n--- Detection ---")
    if m.get("tp") is not None:
        print(f"  TP/FP/FN:   {m['tp']}/{m['fp']}/{m['fn']}")
        print(f"  Sens/Prec:  {m['sensitivity']:.4f} / {m['precision']:.4f}")
        print(f"  F1:         {m['f1_score']:.4f}")
        print(f"  Timing err: {m['mean_timing_error_ms']:.2f} ms")
    else:
        print(f"  {m.get('note', 'no annotation')}")
    print("\n--- HRV ---")
    print(f"  Mean HR: {hrv['mean_hr_bpm']:.1f} BPM | SDNN: {hrv['sdnn_sec']*1000:.1f} ms")
    print(f"  R peaks: {len(result.r_peaks)}")
    print("=" * 50)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ECG denoising & R-peak detection (DSP)")
    p.add_argument("--record", type=str, default=config.DEFAULT_RECORD)
    p.add_argument("--start", type=float, default=config.DEFAULT_START_SEC)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--channel", type=str, default=None)
    p.add_argument("--powerline", type=float, default=config.DEFAULT_POWERLINE_HZ)
    p.add_argument("--filter", type=str, choices=["iir", "fir"], default="iir")
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--list-records", action="store_true")
    p.add_argument("--batch", action="store_true")
    p.add_argument("--compare-fir-iir", action="store_true")
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--ablation-records", type=str, default=None)
    p.add_argument("--noise-experiment", action="store_true")
    p.add_argument("--offline-causal", action="store_true")
    p.add_argument("--sensitivity", action="store_true")
    p.add_argument("--data-dir", type=str, default=None)
    return p


def _duration(args) -> float:
    if args.duration is not None:
        return args.duration
    if args.batch or args.ablation:
        return config.DEFAULT_BATCH_DURATION_SEC
    return config.DEFAULT_DURATION_SEC


def main() -> int:
    args = build_parser().parse_args()
    data_dir = Path(args.data_dir) if args.data_dir else None

    try:
        validate_data_dir(data_dir)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.list_records:
        for r in scan_available_records(data_dir):
            print(r)
        return 0

    ensure_output_dirs()
    powerline = args.powerline if args.powerline > 0 else None
    channel = int(args.channel) if args.channel and args.channel.isdigit() else args.channel
    dur = _duration(args)

    if args.batch:
        df = run_batch_evaluation(
            start_sec=args.start, duration_sec=dur,
            powerline_hz=powerline or 60, filter_type=args.filter,
            data_dir=data_dir, save=args.save,
        )
        print(df.to_string(index=False))
        return 0

    if args.compare_fir_iir:
        df = run_filter_comparison_experiment(
            args.record, args.start, dur, powerline or 60, data_dir, save=args.save,
        )
        print(df.to_string(index=False))
        return 0

    if args.ablation:
        recs = (
            [r.strip() for r in args.ablation_records.split(",")]
            if args.ablation_records else config.ABLATION_RECORDS
        )
        df = run_ablation_study(
            records=recs, start_sec=args.start, duration_sec=dur,
            powerline_hz=powerline or 60, data_dir=data_dir, save=args.save,
        )
        print(df.to_string(index=False))
        return 0

    if args.noise_experiment:
        df = run_noise_robustness_experiment(
            args.record, args.start, dur, powerline or 60,
            args.filter, data_dir, save=args.save,
        )
        print(df.to_string(index=False))
        return 0

    if args.offline_causal:
        cmp = run_offline_causal_experiment(
            args.record, args.start, dur or 10, powerline or 60,
            args.filter, data_dir, save=args.save,
        )
        print(f"RMSE: {cmp['rmse']:.4f}")
        print(cmp["note"])
        return 0

    if args.sensitivity:
        df = sensitivity_analysis(args.record, args.start, dur, powerline or 60, data_dir)
        out = config.RESULTS_DIR / "sensitivity_analysis.csv"
        df.to_csv(out, index=False)
        print(df.head(10).to_string(index=False))
        return 0

    result = run_analysis(
        record_name=args.record, start_sec=args.start, duration_sec=dur,
        channel=channel, powerline_hz=powerline, filter_type=args.filter,
        data_dir=data_dir, save_outputs=args.save, show_plots=args.show,
    )
    print_metrics(result)

    if args.save:
        run_offline_causal_experiment(
            args.record, args.start, dur, powerline or 60,
            args.filter, data_dir, save=True,
        )
        print(f"\noutputs -> {config.OUTPUTS_DIR}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
