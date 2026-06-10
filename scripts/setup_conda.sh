#!/usr/bin/env bash
# 在 DSP Conda 环境中安装/更新本项目依赖
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_NAME="DSP"

cd "${PROJECT_DIR}"

if ! command -v conda &>/dev/null; then
  echo "错误: 未找到 conda，请先安装 Anaconda/Miniconda。"
  exit 1
fi

# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "==> 更新已有环境: ${ENV_NAME}"
  conda env update -f environment.yml --prune -y
else
  echo "==> 创建环境: ${ENV_NAME}"
  conda env create -f environment.yml -y
fi

conda activate "${ENV_NAME}"

echo "==> 验证依赖..."
python -c "import numpy, scipy, matplotlib, pandas, wfdb, streamlit; print('OK:', numpy.__version__, scipy.__version__)"

echo ""
echo "环境已就绪。使用方式:"
echo "  conda activate ${ENV_NAME}"
echo "  cd ${PROJECT_DIR}"
echo "  python main.py --record 100 --start 0 --duration 10 --powerline 60 --filter iir --save"
echo "  streamlit run app.py"
