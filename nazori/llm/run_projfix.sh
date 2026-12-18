#!/bin/bash
# medium のつなぎ部の直し（--proj ln、projnorm.py）を、Mac で段階②（つなぎ部だけ 1,500 回）だけ回して確かめる。2026-12-14
#
#   bash run_projfix.sh 2>&1 | tee -a results/projfix/run.out
#   STAGES="ml sl"   … 回す段（既定）。ml＝medium＋ln、sl＝small＋ln、mp＝medium＋plain（Mac での比べる相手。任意）
#   2026-12-15 追加：mc＝medium＋先頭に文脈の記号（--lead ctx）、sc＝small＋同じ、mb＝medium＋先頭に <s>（--lead bos）
#
# 比べる相手は、VM で同じ手順で回した plain の段階②（results/vm/llm_s2_{small,medium}_os1encrw_vm.log）。
#   VM の段階②の最後（1,500 回）の、学習中の文の読みの一致：small 63%、medium 26%（medium はつなぎ部の出力が言葉の埋め込みの約 118 倍に膨らんだ）。
# 手順は VM と同じ（--stage 2 --steps 1500、学習率は既定の 1e-3、1 回 12 文、開発用 300＋200 文、読み取り部 os1_enc_rw）。
# 違うのは、機械（Mac の MPS）と、データを作る子プロセスの数（データの流れが少し変わる）。
# 出力は results/projfix/ だけ（既存の結果は書き換えない）。最後に、つなぎ部の出力の大きさを測る（projnorm.py）。
set -euo pipefail
cd "$(dirname "$0")"
if [ -f "$HOME/venvs/nazori/bin/activate" ]; then source "$HOME/venvs/nazori/bin/activate"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
STAGES=${STAGES:-"ml sl"}
OUT=results/projfix
mkdir -p "$OUT"
E="$PWD/results/os1_enc_rw.pt"

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
run() { log "実行: $*"; "$@"; }
have() { if [ -e "$1" ]; then log "出力があるので飛ばす: $1"; return 0; fi; return 1; }

log "開始（STAGES=$STAGES）"
for st in $STAGES; do
  case $st in
    ml) size=medium; proj=ln; lead=none ;;
    sl) size=small; proj=ln; lead=none ;;
    mp) size=medium; proj=plain; lead=none ;;
    mc) size=medium; proj=plain; lead=ctx ;;
    sc) size=small; proj=plain; lead=ctx ;;
    mb) size=medium; proj=plain; lead=bos ;;
    *) log "知らない段: $st"; exit 2 ;;
  esac
  name="llm_s2_${size}_os1encrw_${proj}_mac"
  if [ "$lead" != none ]; then name="llm_s2_${size}_os1encrw_lead${lead}_mac"; fi
  log "==== [$st] 段階② ${size}、つなぎ部 ${proj}、先頭 ${lead}（1500 回） ===="
  have "$OUT/$name.pt" || run python train_llm.py --stage 2 --size "$size" --steps 1500 --encoder "$E" --proj "$proj" --lead "$lead" --name "$name" --out_dir "$OUT"
done

log "==== つなぎ部の出力の大きさ ===="
ck=()
for f in results/vm/llm_s2_small_os1encrw_vm.pt results/vm/llm_s2_medium_os1encrw_vm.pt "$OUT"/llm_s2_*_mac.pt; do [ -e "$f" ] && ck+=("$f"); done
run python projnorm.py "${ck[@]}" --json "$OUT/proj_scale.json" | tee "$OUT/proj_scale.md"
log "すべて終了"
