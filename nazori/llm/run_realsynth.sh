#!/usr/bin/env bash
# 本物の線に近づけた合成（realsynth.py）で学習し直して、本物のなぞりで測る（一筆入力の実験 0 のあとの見直し。2026-12-14）。
#
#   bash run_realsynth.sh all          # 全部の段を順に（すでにある出力の段は飛ばす）
#   DRY=1 bash run_realsynth.sh all    # 実行せずに、コマンドだけを表示する
#   bash run_realsynth.sh enc rw B0r Breal pilot real40 compare   # 段を選ぶ
#
# 段（実験 1 と同じ手順・同じ設定で、合成器だけを real に替える。出力は新しい名前。これまでの結果には書かない）:
#   enc     読み取り部：train_encoder_os.py --synth real（初期値・更新数・学習率・混ぜ方は実験 1 の os1_enc と同じ）→ results/onestroke/os2_enc.pt
#   rw      P01 の単語モードで 50 回の追加学習（実験 1 の rw と同じ。復習の合成は今まで通り）→ results/os2_enc_rw.pt
#   B0r     今の一体型（_fix）の読み取り部だけを os2_enc_rw に替えて、合成の文で測る（eval_onestroke run。実験 1 の B0 と同じ測り方）
#   Breal   一体型：_fix から、os2_enc_rw の上で、形を混ぜて 2,500 回（実験 1 の Bboth と同じ設定）。合成は real。→ 測る
#   pilot   本物の一筆（P01 の 2 組 × 12 文）を読ませる（eval_pilot.py。A・B0・Bboth・ctlnew と並べる）
#   real40  本物の文節ごと（P01 の文章モードの 40 文）を読ませる（eval_decode.py。合成の 20 文で α を決める部分は今まで通り）
#           対象：B0（_fix＋os1_enc_rw）、Bboth、B0r、Breal（今のモデル A は、これまでの結果を使う）
#   compare 合成の文で、対応のある比べ方（Breal 対 Bboth、B0r 対 B0。事後の比較）
#
# 注意：
#   ・本物の一筆の 24 文は、合成の作り方を決めるのに使っていない（数は P01 の単語・文章モードで合わせた）。ただし、学習し直す判断はこの文を見て
#     決めたので、ここでの結果は「開発用の文での結果」。最後の評価は、取り置きの文と、ほかの人のなぞりで行う。
#   ・本物の文章モードの 40 文は、これまでの結果と同じ文。
set -euo pipefail
cd "$(dirname "$0")"
# 実験 1（run_onestroke.sh）と同じ環境の値（保存済みのモデルだけを使う、GPU のメモリの上限）
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 PYTHONDONTWRITEBYTECODE=1

DRY=${DRY:-0}
OUT=results/onestroke
PY=(python -B)
FIX=$PWD/results/llm_s3_small_en_mix_rw_fix.pt
ENC0=$PWD/results/enc_en_mix.pt
ENC_OLD_RW=$PWD/results/os1_enc_rw.pt                 # 実験 1 の新しい読み取り部（B0・Bboth・ctlnew）
ENC2=$PWD/$OUT/os2_enc.pt
ENC2_RW=$PWD/results/os2_enc_rw.pt                    # finetune_real.py は出力先を results/ から変えられない
PLAN=$OUT/os1_plan.json                               # 測る文・条件・α の決め方は、実験 1 と同じ
FORMS=one:0.5,lift1:0.15,lift2:0.1,chunk:0.25
JA_MIX=short:0.4,span:0.2,whole:0.3,piece:0.1
SESS1=../webapp/data_pilot/nazori-pilot-957c3fe9b973a327.json
SESS2=../webapp/data_pilot/nazori-pilot-40a243a1a8a0f3ac.json

log() { echo "[$(date +%H:%M:%S)] $*"; }
run() {
  log "実行: $*"
  if [ "$DRY" = 1 ]; then return 0; fi
  "$@"
}
skip_if() {                                            # skip_if <ファイル> <説明>：あれば飛ばす（0 を返す）
  if [ -e "$1" ]; then log "出力があるので飛ばす（$2）: $1"; return 0; fi
  return 1
}
need() {                                               # need <ファイル> <説明>：なければ止まる
  if [ "$DRY" != 1 ] && [ ! -e "$1" ]; then log "止まる: $2 がない（$1）"; exit 2; fi
}

stage_enc() {
  skip_if "$OUT/os2_enc_manifest.json" "読み取り部" && return 0
  run "${PY[@]}" train_encoder_os.py --init "$ENC0" --name os2_enc --steps 4000 --lr 2e-4 --warmup 200 --ja_mix "$JA_MIX" \
    --max_frames 1024 --seed 1 --synth real --out_dir "$OUT"
}

stage_rw() {
  skip_if results/os2_enc_rw_finetune.json "P01 の追加学習" && return 0
  need "$ENC2" "読み取り部（段 enc）"
  run "${PY[@]}" finetune_real.py --init "$ENC2" --train words --replay mix --steps 50 --name os2_enc_rw
}

stage_B0r() {
  skip_if "$OUT/os1_eval_B0r.json" "B0r の評価" && return 0
  need "$ENC2_RW" "P01 の追加学習の後の読み取り部（段 rw）"
  run "${PY[@]}" eval_onestroke.py run --ckpt "$FIX" --encoder "$ENC2_RW" --tag B0r --plan "$PLAN" --also_alpha 0.5 --out_dir "$OUT"
}

stage_Breal() {
  need "$ENC2_RW" "P01 の追加学習の後の読み取り部（段 rw）"
  if ! skip_if "$OUT/os2_llm_Breal_s1_manifest.json" "Breal の学習"; then
    run "${PY[@]}" train_llm.py --stage 3 --size small --init "$FIX" --encoder "$ENC2_RW" --forms "$FORMS" \
      --max_stroke_frames 1024 --max_sent_frames 1024 --steps 2500 --batch 8 --lr 2e-4 --warmup 50 --seed 1 \
      --save last --out_dir "$OUT" --name os2_llm_Breal_s1 --synth real
  fi
  skip_if "$OUT/os1_eval_Breal_s1.json" "Breal の評価" && return 0
  run "${PY[@]}" eval_onestroke.py run --ckpt "$OUT/os2_llm_Breal_s1.pt" --tag Breal_s1 --plan "$PLAN" --also_alpha 0.5 --out_dir "$OUT"
}

stage_pilot() {
  need "$OUT/os1_eval_B0r.json" "B0r の評価（段 B0r）"
  need "$OUT/os1_eval_Breal_s1.json" "Breal の評価（段 Breal）"
  skip_if "$OUT/os1_pilot_P01ab_real.json" "本物の一筆" && return 0
  run "${PY[@]}" eval_pilot.py "$SESS1" "$SESS2" --tag P01ab_real --models A,B0,Bboth,ctlnew,B0r,Breal --synth_ref none
}

stage_real40() {
  local spec ck enc name
  for spec in "B0|$FIX|$ENC_OLD_RW" "Bboth|$PWD/$OUT/os1_llm_Bboth_s1.pt|" "B0r|$FIX|$ENC2_RW" "Breal|$PWD/$OUT/os2_llm_Breal_s1.pt|"; do
    IFS='|' read -r name ck enc <<< "$spec"
    local stem; stem=$(basename "$ck" .pt)
    if [ -n "$enc" ]; then stem="${stem}__$(basename "$enc" .pt)"; fi
    skip_if "results/${stem}_decode.json" "実データ 40 文（$name）" && continue
    need "$ck" "重み（$name）"
    if [ -n "$enc" ]; then
      need "$enc" "読み取り部（$name）"
      run "${PY[@]}" eval_decode.py --ckpt "$ck" --encoder "$enc" --n_test 20
    else
      run "${PY[@]}" eval_decode.py --ckpt "$ck" --n_test 20
    fi
  done
}

stage_compare() {
  skip_if "$OUT/os1_compare_real1.json" "比較" && return 0
  run "${PY[@]}" eval_onestroke.py compare --runs "B0=$OUT/os1_eval_B0.json,Bboth=$OUT/os1_eval_Bboth_s1.json,B0r=$OUT/os1_eval_B0r.json,Breal=$OUT/os1_eval_Breal_s1.json" \
    --plan "$PLAN" --enc_choice "$OUT/os1_enc_choice.json" --out real1
}

ALL=(enc rw B0r Breal pilot real40 compare)
if [ $# -eq 0 ]; then echo "段を書く: all または ${ALL[*]}" >&2; exit 2; fi
STAGES=("$@"); if [ "$1" = all ]; then STAGES=("${ALL[@]}"); fi
for s in "${STAGES[@]}"; do
  case " ${ALL[*]} " in *" $s "*) ;; *) echo "知らない段: $s" >&2; exit 2 ;; esac
done
log "開始: ${STAGES[*]}（DRY=$DRY）"
for s in "${STAGES[@]}"; do
  log "==== 段 $s ===="
  "stage_$s"
done
log "終了: ${STAGES[*]}"
