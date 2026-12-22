#!/bin/bash
# アブレーションの残り（2026-12-20）。決め方は results/ablation/決め方.md。run_ablation_enc.sh が終わるのを待ってから動く。
#   nohup bash run_ablation_rest.sh > results/ablation/run_rest.out 2>&1 &
#   ④ 滞在時間なし：読み取り部 2 本（あり・なし）を X に差し込んで、iPhone 版の読み方で 180 文を読む
#   ③ 文字列だけ  ：R3_G（X の材料の 1 つ）から、同じ回数・同じ種・同じ合成で 2 本を学習（軌跡の特徴あり／文字列だけ）→ Python の読み方で 180 文
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; PY=~/venvs/nazori/bin/python
O=results/ablation; W=../../nazori-ios/onphone; LMSTEPS=${LMSTEPS:-4000}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
while pgrep -f run_ablation_enc.sh >/dev/null; do sleep 30; done
log "読み取り部の学習が終わった"

# ---- ④
for arm in time notime; do
  enc=results/ab_enc_${arm}_rw.pt; m=$W/work/models/AB_$arm
  [ -e $enc ] || { log "$enc がない"; continue; }
  [ -e $m/reader.bin ] || $PY eval_ablation.py reader_bin $enc $m || { log "reader.bin 失敗 $arm"; continue; }
  g=$W/work/golden_real.json; [ $arm = notime ] && g=$W/work/golden_real_notime.json
  out=$W/work/ablation/X_$arm.json
  [ -e $out ] || (cd $W && GPU=16 OUT=work/ablation/X_$arm.json ./work/check work/models/AB_$arm model ${g#$W/} 16 2>&1 | grep '正解と同じ')
done
[ -e $W/work/ablation/X_input_notime.json ] || (cd $W && GPU=16 OUT=work/ablation/X_input_notime.json ./work/check work/models/Mall_EC1 model work/golden_real_notime.json 16 2>&1 | grep '正解と同じ')
log "④ 終わり"

# ---- ③ 学習
for arm in text emb; do
  n=ab_lm_$arm; opt=(); [ $arm = text ] && opt=(--text_only)
  log "③ $n 学習 $LMSTEPS 回"
  [ -e $O/$n.pt ] || nice -n 10 $PY train_llm.py --stage 3 --size small --steps $LMSTEPS --batch 8 --lr 3e-4 --warmup 100 \
    --max_stroke_frames 1024 --max_sent_frames 1024 --encoder results/cv_enc_EC1_rw.pt --init results/distill3/R3_G.pt --lead ctx \
    --forms merge:0.6,chunk:0.2,one:0.2 --merge_p 0.1,0.9 --p_iphone 0.5 --corpus r2 --synth stitcho --dev_sent 100 --dev_word 100 \
    --save last --workers 3 --eval_every $LMSTEPS --seed 0 --name $n --out_dir $O ${opt[@]+"${opt[@]}"} > $O/$n.stdout 2>&1 || log "$n 失敗"
  grep -E "dev step|最後の重み" $O/$n.log | tail -3
done

# ---- ③ 評価（Python の読み方、幅 16、CTC の重み 0.25 と 0）
ev() { [ -e $O/hits_$1.json ] || $PY eval_ablation.py lm "$@" --device ${DEV:-cpu} 2>&1 | tail -1; }
[ -e $O/ab_lm_text.pt ] && ev lm_text $O/ab_lm_text.pt
[ -e $O/ab_lm_emb.pt ] && ev lm_emb $O/ab_lm_emb.pt
ev lm_R3G results/distill3/R3_G.pt
[ -e $O/ab_lm_text.pt ] && ev lm_text_a0 $O/ab_lm_text.pt --alpha 0
[ -e $O/ab_lm_emb.pt ] && ev lm_emb_a0 $O/ab_lm_emb.pt --alpha 0
log "③ 終わり"
$PY eval_ablation.py table --write
log "すべて終了"
