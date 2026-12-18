#!/bin/bash
# VM（T4）で、言語モデルの大きさ（zenz-v2.5 の small と medium）を、同じ読み取り部・同じ手順で学習して比べる。2026-12-14
#
#   tmux new -s nazori
#   BENCH_ONLY=1 bash run_vm_size.sh 2>&1 | tee -a results/vm_size.out    # まず速さとメモリだけを測る（約 10 分）
#   bash run_vm_size.sh 2>&1 | tee -a results/vm_size.out                 # 本番（Ctrl-b d で離れる。戻るときは tmux attach -t nazori）
#   SIZES="small medium"  … 比べる大きさ（既定）
#   ENC=os1_enc_rw        … 読み取り部（既定は、実験 1 の新しい読み取り部。本物の一筆でいちばん読めた B0・ctlnew と同じ）
#   LEAD=ctx              … 文の先頭に zenz の文脈の記号を置く（2026-12-15。medium が学べなかった対策。Mac の段階② で効いた）
#   MINI=1                … 動作の確認（数ステップ・数文だけ、CPU）。vm_sync_os.sh の DEST で写したフォルダの中で回す
#   LR3=1e-4              … 段階③ の学習率（2026-12-15 追加。既定 3e-4＝これまで）。3e-4 以外なら、名前に lr1e4 のような印が付く
#   S2FROM=mac            … 段階② を回さず、Mac で学習した段階② の重み results/projfix/llm_s2_<大きさ>_os1encrw_lead<LEAD>_mac.pt
#                           （LEAD=none なら _plain_mac）から段階③ を始める（2026-12-15 追加。既定 vm＝これまで通り VM で段階② から）。名前に s2mac が付く
#   BENCH=0               … 速さとメモリの測定（約 10 分）を飛ばす（2026-12-15 追加。既定 1＝これまで通り測る）
#
# 2026-12-15 の medium の再挑戦（本人の「同時に VM で medium に再挑戦したい」）：
#   LEAD=ctx LR3=1e-4 S2FROM=mac BENCH=0 bash run_vm_size.sh 2>&1 | tee -a results/vm_size.out
#   Mac で lr 3e-4 で回した段階③（results/projfix/llm_s3_<大きさ>_os1encrw_leadctx_mac.pt）と、段階② が同じで、段階③ の学習率だけが違う
#   （機械の違いは残る）。選び方は、測る前に決めておく：大きさごとに、開発用の文の読みの一致（学習の記録の、いちばん良かった値）が高い方の
#   学習率を選び、その組み合わせで大きさを比べる。本物のなぞりの成績を見てから学習率を選び直さない。
#
# 問い：本物の一筆では、読み取り部が同じキーの連続（きって の tt）をほとんど読めない。言語モデルを大きくすると、文脈で直せるようになるか。
# 手順は、今のモデル（_fix）と同じ（run_retrain_fix.sh）：
#   段階②：つなぎ部だけ 1,500 回 → 段階③：つなぎ部＋LoRA、長い文も含めて 7,500 回（1 回 8 文、学習率 3e-4、warmup 100、上限 800 フレーム）
#   合成は今まで通り（文節ごと、common/synth2.py）。small と medium で、データの種・回数・学習率は同じ。混合精度は使わない（fp32。下の TRAIN_X）。
# 評価（どちらの大きさも同じ）：
#   ・合成の文：eval_onestroke.py run（実験 1 と同じ決めごと os1_plan.json。α はモデルごとに alpha の文で決める）
#   ・本物の文章モード 40 文：eval_decode.py（合成の 100 文で α を決める部分は今まで通り）
#   ・本物の一筆（P01 の 2 組 × 12 文）：eval_pilot.py
#   ・合成の文での対応のある比較：eval_onestroke.py compare（事後の比較）
# ダウンロード（初回だけ）：zenz-v2.5-medium の重み 約 0.8GB（Hugging Face）。small の重みは vm_sync_os.sh が Mac から写してある。
# 終わったら Mac で vm_fetch_os.sh を実行して結果を回収し、Azure Portal で VM を「停止済み（割り当て解除）」にする。
set -euo pipefail
cd "$(dirname "$0")"
if [ -f "$HOME/venvs/nazori/bin/activate" ]; then source "$HOME/venvs/nazori/bin/activate"; fi
export PYTHONDONTWRITEBYTECODE=1
# Hugging Face の外部のカーネル（hub kernels）を使わない：CUDA では transformers が既定で kernels-community のコードを取りに行き、
# 2026-12-14 に取りに行く回数の上限（429）で学習が止まった。Mac（MPS）では使われないので、そろえるためにも切る。
# モデルの重み（small・medium）は VM のキャッシュにあるので、Hugging Face にはつながない（2 回目以降。初回の medium のダウンロードは済み）
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
MINI=${MINI:-0}
SIZES=${SIZES:-"small medium"}
ENC=${ENC:-os1_enc_rw}
LEAD=${LEAD:-none}                                   # 文の先頭の記号（train_llm.py --lead）。2026-12-15 追加。none はこれまで、ctx は zenz の文脈の記号
LR3=${LR3:-3e-4}                                     # 段階③ の学習率（2026-12-15 追加）
S2FROM=${S2FROM:-vm}                                 # 段階② の重みをどこで作ったか：vm（これまで）／mac（2026-12-15 追加）
BENCH=${BENCH:-1}                                    # 1：速さとメモリを測る（これまで）／0：飛ばす（2026-12-15 追加）
case "$S2FROM" in vm|mac) ;; *) echo "S2FROM は vm か mac" >&2; exit 2 ;; esac
OUT=results/onestroke
PLAN=$OUT/os1_plan.json
SESS1=../webapp/data_pilot/nazori-pilot-957c3fe9b973a327.json
SESS2=../webapp/data_pilot/nazori-pilot-40a243a1a8a0f3ac.json
NCPU=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
W=$(( NCPU > 2 ? NCPU - 1 : 1 ))
ET=${ENC#enc_}; ET=${ET//_/}                        # 名前に入れる読み取り部の印（os1_enc_rw → os1encrw）
ENCT=$ET                                            # 読み取り部の印だけ（Mac の段階② の名前に使う）
if [ "$LEAD" != none ]; then ET="${ET}lead${LEAD}"; fi   # 先頭の記号を置いたら、名前に印を足す（os1encrwleadctx。これまでの結果と混ぜない）
if [ "$LR3" != 3e-4 ]; then LT=${LR3//-/}; LT=${LT//+/}; LT=${LT//./p}; ET="${ET}lr${LT}"; fi   # 学習率を変えたら印を足す（1e-4 → lr1e4）
if [ "$S2FROM" = mac ]; then ET="${ET}s2mac"; fi      # Mac の段階② から始めたら印を足す

STEPS2=1500; STEPS3=7500; BATCH3=8
# 混合精度（fp16）は使わない（--amp off）：2026-12-14 の測定で、medium は fp16 だと損失が nan になり、30 回すべてが飛ばされた。
# 比べ方をそろえるため、small も fp32 で学習する（fp32 の実測：small 1 回 約 0.28 秒・2.9GB、medium 約 0.6 秒・7.4GB。1 回 8 文、上限 800）
TRAIN_X=(--workers "$W" --amp off --lead "$LEAD"); EVAL_X=(); DEC_X=(--n_test 20); BENCH_X=(--sizes "${SIZES// /,}")
if [ "$MINI" = 1 ]; then
  case "$PWD" in "$HOME"/Downloads/人工知能演習/*) echo "MINI=1 は、vm_sync_os.sh の DEST で写したフォルダの中で回す（本物のフォルダの results/ に書かないため）" >&2; exit 2 ;; esac
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  STEPS2=3; STEPS3=3; BATCH3=2
  TRAIN_X=(--workers 0 --device cpu --dev_sent 4 --dev_word 2 --eval_every 3 --lead "$LEAD")
  EVAL_X=(--offplan --limit 3 --n_alpha 2 --alphas 0,0.5 --device cpu)
  BENCH_X=(--sizes small --steps 5 --device cpu)      # bench_vm.py は最初の 3 回を捨てるので、5 回以上にする
fi

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
run() { log "実行: $*"; "$@"; }
have() { if [ -e "$1" ]; then log "出力があるので飛ばす: $1"; return 0; fi; return 1; }

log "開始（SIZES=$SIZES、ENC=$ENC、LEAD=$LEAD、LR3=$LR3、S2FROM=$S2FROM、BENCH=$BENCH、名前の印 $ET、MINI=$MINI、CPU $NCPU 個、データを作る子プロセス $W 個）"
if [ ! -e "results/$ENC.pt" ]; then log "止まる: 読み取り部 results/$ENC.pt がない（vm_sync_os.sh で送る）"; exit 2; fi
if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv; fi

if [ "$BENCH" = 0 ]; then
  log "速さとメモリの測定は飛ばす（BENCH=0）"
else
log "==== 速さとメモリを測る ===="
run python bench_vm.py "${BENCH_X[@]}" --encoder "results/$ENC.pt"
fi
# bench_vm.py の「本番の見積もり」は、前の手順（段階③ 4,000 回＋長い文 2,500 回）の値。この手順（段階③を最初から長い文ありで 7,500 回）では、
# 「長い文あり」の 1 ステップの時間 × 7,500 ＋ 段階② 1,500 回（つなぎ部だけなので、それより短い）で見積もる
if [ -n "${BENCH_ONLY:-}" ]; then log "測るだけで終了。results/bench_*.json を見て、本番の時間を見積もる"; exit 0; fi

E="$PWD/results/$ENC.pt"
for size in $SIZES; do
  t=${size}_${ET}
  if [ "$S2FROM" = mac ]; then
    if [ "$LEAD" != none ]; then S2="results/projfix/llm_s2_${size}_${ENCT}_lead${LEAD}_mac.pt"; else S2="results/projfix/llm_s2_${size}_${ENCT}_plain_mac.pt"; fi
    log "==== [$t] 段階② は回さない：Mac で学習した $S2 から始める（S2FROM=mac） ===="
    if [ ! -e "$S2" ]; then log "止まる: $S2 がない（vm_sync_os.sh で送る）"; exit 2; fi
    sha256sum "$S2" 2>/dev/null || shasum -a 256 "$S2"
  else
    S2="results/llm_s2_${t}_vm.pt"
    log "==== [$t] 段階② つなぎ部だけ（$STEPS2 回） ===="
    have "$S2" || run python train_llm.py --stage 2 --size "$size" --steps "$STEPS2" --encoder "$E" --name "llm_s2_${t}_vm" "${TRAIN_X[@]}"
  fi
  log "==== [$t] 段階③ つなぎ部＋LoRA、長い文も含めて（$STEPS3 回、学習率 $LR3） ===="
  have "results/llm_s3_${t}_vmfix.pt" || run python train_llm.py --stage 3 --size "$size" --steps "$STEPS3" --batch "$BATCH3" --lr "$LR3" --warmup 100 \
    --max_sent_frames 800 --encoder "$E" --init "$S2" --name "llm_s3_${t}_vmfix" "${TRAIN_X[@]}"
  log "==== [$t] 合成の文で測る ===="
  have "$OUT/os1_eval_sz_${t}.json" || run python eval_onestroke.py run --ckpt "results/llm_s3_${t}_vmfix.pt" --tag "sz_${t}" --plan "$PLAN" \
    --also_alpha 0.5 --out_dir "$OUT" "${EVAL_X[@]}"
  if [ "$MINI" = 1 ]; then
    log "MINI=1：本物の文章モード 40 文（eval_decode.py）は回さない（文の数を減らせないため）"
  else
    log "==== [$t] 本物の文章モード 40 文 ===="
    have "results/llm_s3_${t}_vmfix_decode.json" || run python eval_decode.py --ckpt "results/llm_s3_${t}_vmfix.pt" "${DEC_X[@]}"
  fi
done

models=""
for size in $SIZES; do models="${models:+$models,}${size}=$OUT/os1_eval_sz_${size}_${ET}.json"; done
log "==== 本物の一筆（P01 の 2 組 × 12 文） ===="
have "$OUT/os1_pilot_P01ab_size_${ET}.json" || run python eval_pilot.py "$SESS1" "$SESS2" --tag "P01ab_size_${ET}" --models "$models" --synth_ref none --out_dir "$OUT"

if [ "$(echo $SIZES | wc -w)" -ge 2 ]; then
  log "==== 合成の文での比較（事後） ===="
  have "$OUT/os1_compare_size_${ET}.json" || run python eval_onestroke.py compare --runs "$models" --plan "$PLAN" --out "size_${ET}" || \
    log "注意: 比較の段が止まった（上の表示を見る）。学習と評価の結果は残っている"
fi
log "すべて終了。Mac で bash vm_fetch_os.sh を実行し、Azure Portal で VM を「停止済み（割り当て解除）」にしてください"
