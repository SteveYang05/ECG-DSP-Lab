"""全局默认参数。"""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 默认放 ./data/ 下，也可用 ECG_DATA_DIR 覆盖
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "mit-bih-arrhythmia-database-1.0.0"
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", DEFAULT_DATA_DIR))

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
RESULTS_DIR = OUTPUTS_DIR / "results"

DEFAULT_RECORD = "100"
DEFAULT_START_SEC = 0.0
DEFAULT_DURATION_SEC = 10.0
DEFAULT_POWERLINE_HZ = 60
DEFAULT_FILTER_TYPE = "iir"

# 滤波器
HIGHPASS_CUTOFF_HZ = 0.5
BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 40.0
QRS_BANDPASS_LOW_HZ = 5.0
QRS_BANDPASS_HIGH_HZ = 15.0
NOTCH_Q = 30.0
IIR_BANDPASS_ORDER = 4
FIR_NUMTAPS = 201
FIR_WINDOW_TYPE = "hamming"

# Pan-Tompkins
INTEGRATION_WINDOW_MS = 150.0
REFRACTORY_PERIOD_MS = 200.0
PEAK_SEARCH_WINDOW_MS = 100.0
THRESHOLD_FACTOR = 0.35
THRESHOLD_WEIGHT = 0.125

MATCH_TOLERANCE_SEC = 0.15
PREFERRED_LEAD = "MLII"

# MIT-BIH 里算作有效心搏的符号（PhysioNet beat types）
BEAT_ANNOTATION_SYMBOLS = frozenset({
    "N", "L", "R", "B", "A", "a", "J", "S", "V", "r", "F", "e", "j", "E",
})

BATCH_RECORDS = [
    "100", "101", "103", "105", "106", "108", "109",
    "112", "115", "118", "119", "200", "203", "205", "207", "208",
]
DEFAULT_BATCH_DURATION_SEC = 60.0

ABLATION_RECORDS = ["100", "207"]
ABLATION_CONFIGS = [
    "raw_threshold",
    "bandpass_only",
    "bandpass_derivative_square",
    "full_pan_tompkins_iir",
    "full_pan_tompkins_fir",
]
