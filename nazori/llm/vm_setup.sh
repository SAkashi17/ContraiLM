#!/bin/bash
# VM で最初に 1 回だけ実行する（何度実行しても壊れない）。
#   cd ~/nazori/llm && bash vm_setup.sh
# 専用の仮想環境 ~/venvs/nazori を作り、CUDA 12.6 版の PyTorch と、requirements-vm.txt のライブラリを入れる。
# ダウンロード：PyTorch と CUDA のライブラリで約 3GB、そのほかで約 100MB（どちらも PyPI／download.pytorch.org から）。
set -eo pipefail
VENV="$HOME/venvs/nazori"
PY="$VENV/bin/python"
cd "$(dirname "$0")"
[ -x "$PY" ] || python3 -m venv "$VENV"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install -r requirements-vm.txt
mkdir -p results
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
"$PY" - <<'PY'
import torch, transformers, peft
assert torch.cuda.is_available(), "CUDA が使えません"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
PY
"$PY" decode.py
echo "完了。次は:  tmux new -s nazori   →   bash run_vm.sh"
