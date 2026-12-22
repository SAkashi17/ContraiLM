#!/bin/bash
# 最後の確かめ（新しい 100 文＋短い言葉 50）での、参考のアブレーション（2026-12-20 に決め方へ書き足し）。
# 決め方：results/final100/決め方.md の「書き足し：参考のアブレーション」。判定には使わない。
# 主な比較の判定（nazori-ios/compare/final_run.py judge）が済んでから、1 回だけ回す。設定はここで固定し、結果を見たあとで変えない。
#   bash run_final_ablation.sh > ../../nazori-ios/compare/results/final_ablation/run.out 2>&1
# 試し用（開発用の線で道筋だけ確かめる）：AB_SRC=<golden 形式の線> X_SRC=<X の答え> AB_DIR=<作業フォルダ> AB_RES=<結果のフォルダ>
set -euo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; PY=~/venvs/nazori/bin/python
C=$(cd ../../nazori-ios/compare && pwd); W=$(cd ../../nazori-ios/onphone && pwd)
D=${AB_DIR:-$W/work/final_ab}; R=${AB_RES:-$C/results/final_ablation}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p "$D" "$R"

# ---- 線（judge の後だけ書き出せる）と、X の答え（主な比較で読ませたものをそのまま使う）
if [ -n "${AB_SRC:-}" ]; then cp "$AB_SRC" "$D/strokes.json"; cp "$X_SRC" "$D/X_full.json"
else
  [ -e "$D/strokes.json" ] || $PY "$C/final_run.py" ablation_input "$D/strokes.json"
  cp "$C/results/final_X.json" "$D/X_full.json"
fi
export ABL_GOLD=$D/strokes.json ABL_GOLD_NOTIME=$D/strokes_notime.json ABL_SWIFT=$D ABL_OUT=$R
[ -e "$ABL_GOLD_NOTIME" ] || $PY eval_ablation.py notime_golden
log "線をそろえた"

# ---- iPhone 版の読み方（主な比較の final_run.py ours と同じ呼び方：GPU=16、幅は既定の 16）
sw() {   # 名前 モデルのフォルダ 線 [環境変数…]
  local name=$1 model=$2 src=$3; shift 3
  [ -e "$D/$name.json" ] && return 0
  (cd "$W" && env AB=1 "$@" GPU=16 OUT="$D/$name.json" ./work/check "$W/work/models/$model" model "$src" > /dev/null)
  [ -e "$D/$name.json" ] || { log "$name 失敗"; exit 1; }
  log "$name 済み"
}
sw X_noctc        Mall_EC1     "$D/strokes.json"        ALPHA=0     # ⑤ CTC の加点なし
sw X_time         AB_time      "$D/strokes.json"                    # ④ の相手：同じ学習で滞在時間あり（種 5）
sw X_notime       AB_notime    "$D/strokes_notime.json"             # ④ 滞在時間なし（種 5）
sw X_time_s6      AB_time_s6   "$D/strokes.json"                    # ④ 種 6
sw X_notime_s6    AB_notime_s6 "$D/strokes_notime.json"
sw X_nolex        Mall_EC1     "$D/strokes.json"        NOLEX=1     # 参考：辞書なし（短い言葉では辞書が働く）
sw X_input_notime Mall_EC1     "$D/strokes_notime.json"             # 参考：X の入力から時刻だけ消す

# ---- Python の読み方
[ -e "$R/hits_reader_only.json" ] || $PY eval_ablation.py reader                       # ① 軌跡認識のみ
[ -e "$R/hits_kkc.json" ]         || $PY eval_ablation.py kkc --lam 1.0 --big 0.9 | tail -2   # ② 重みは開発で合成 200 文から選んだもの
log "①② 済み"
[ -e "$R/hits_lm_text.json" ] || $PY eval_ablation.py lm lm_text results/ablation/ab_lm_text.pt | tail -1   # ③ 文字列だけ（幅 16、α 0.25、CPU）
[ -e "$R/hits_lm_emb.json" ]  || $PY eval_ablation.py lm lm_emb  results/ablation/ab_lm_emb.pt  | tail -1   # ③ の相手
log "③ 済み"
$PY eval_ablation.py table --write
log "すべて終了（$R/表.md）"
