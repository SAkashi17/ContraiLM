#!/bin/bash
# 停留と数の列の効きを、種を増やして測り直す（2026-12-24 に書いた。まだ動かしていない）。決め方は results/ablation_seeds/決め方.md。
#   nohup bash run_ablation_seeds.sh > results/ablation_seeds/run.out 2>&1 &
# 順番：A（停留）の読み取り部 6 本 → iPhone 版の読み方で D1・D2・D3 を読む → B（数の列）の言語モデル 6 本 → Python の読み方で読む → 集計。
# どの段も、できている物があれば飛ばす（止まっても、もう一度動かせば続きから）。重い学習は 1 つずつ（MPS で 2 つ並べると約 10 倍遅い）。
# 作り方は前と同じで、種だけを替える：A は run_ablation_enc.sh／run_ablation_rest.sh の ④、B は run_ablation_rest.sh の ③、D2・D3 は run_final_ablation.sh と同じ呼び方。
set -uo pipefail; cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; PY=~/venvs/nazori/bin/python
O=results/ablation; R=results/ablation_seeds
W=$(cd ../../nazori-ios/onphone && pwd); C=$(cd ../../nazori-ios/compare && pwd)
D=$W/work/final_ab; FR=$C/results/final_ablation
A_SEEDS=${A_SEEDS:-"7 8 9"}; B_SEEDS=${B_SEEDS:-"1 2 3"}; LMSTEPS=4000     # 種の数は決め方で固定した。替えない
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p $R

# ---- 始める前に、使うファイルがそろっているかを確かめる
for f in results/enc_long/cv_enc_EC1.pt results/cv_enc_EC1_rw.pt results/distill3/R3_G.pt \
         $W/work/golden_real.json $W/work/golden_real_notime.json $D/strokes.json $D/strokes_notime.json \
         $W/work/models/Mall_EC1/reader.bin $W/work/check; do
  [ -e "$f" ] || { log "ない：$f"; exit 1; }
done
log "始める（A の種 $A_SEEDS、B の種 $B_SEEDS）"

# ---- A：停留あり・なしの読み取り部（4,800 回＋本人の単語で 50 回の仕上げ）
for s in $A_SEEDS; do
  SUF=_s$s SEED=$s bash run_ablation_enc.sh || log "A 種 $s の学習で失敗"
done

# ---- A：X に差し込んで、iPhone 版の読み方で読む
for s in $A_SEEDS; do
  for arm in time notime; do
    enc=results/ab_enc_${arm}_s${s}_rw.pt; m=AB_${arm}_s$s
    [ -e $enc ] || { log "$enc がない"; continue; }
    [ -e $W/work/models/$m/reader.bin ] || $PY eval_ablation.py reader_bin $enc $W/work/models/$m || { log "reader.bin 失敗 $m"; continue; }
    g=work/golden_real.json; f=$D/strokes.json
    [ $arm = notime ] && { g=work/golden_real_notime.json; f=$D/strokes_notime.json; }
    # D1 開発用 180 文（run_ablation_rest.sh の ④ と同じ呼び方）
    [ -e $W/work/ablation/X_${arm}_s$s.json ] || (cd $W && GPU=16 OUT=work/ablation/X_${arm}_s$s.json ./work/check work/models/$m model $g 16 2>&1 | grep '正解と同じ')
    # D2・D3 最後の確かめの 100 文＋短い言葉 50（run_final_ablation.sh と同じ呼び方）
    [ -e $D/X_${arm}_s$s.json ] || (cd $W && env AB=1 GPU=16 OUT=$D/X_${arm}_s$s.json ./work/check $W/work/models/$m model $f > /dev/null)
    [ -e $D/X_${arm}_s$s.json ] || log "D2・D3 の読み 失敗 $m"
    log "A $m 読んだ"
  done
done
log "A 終わり"

# ---- B：数の列・文字列だけの言語モデル（R3_G から 4,000 回）
for s in $B_SEEDS; do
  for arm in text emb; do
    n=ab_lm_${arm}_s$s; opt=(); [ $arm = text ] && opt=(--text_only)
    log "B $n 学習 $LMSTEPS 回"
    [ -e $O/$n.pt ] || nice -n 10 $PY train_llm.py --stage 3 --size small --steps $LMSTEPS --batch 8 --lr 3e-4 --warmup 100 \
      --max_stroke_frames 1024 --max_sent_frames 1024 --encoder results/cv_enc_EC1_rw.pt --init results/distill3/R3_G.pt --lead ctx \
      --forms merge:0.6,chunk:0.2,one:0.2 --merge_p 0.1,0.9 --p_iphone 0.5 --corpus r2 --synth stitcho --dev_sent 100 --dev_word 100 \
      --save last --workers 3 --eval_every $LMSTEPS --seed $s --name $n --out_dir $O ${opt[@]+"${opt[@]}"} > $O/$n.stdout 2>&1 || log "$n 失敗"
    grep -E "dev step|最後の重み" $O/$n.log 2>/dev/null | tail -2
  done
done

# ---- B：Python の読み方（幅 16、α 0.25、CPU）で D1 と D2・D3 を読む
for s in $B_SEEDS; do
  for arm in text emb; do
    n=ab_lm_${arm}_s$s; [ -e $O/$n.pt ] || { log "$n がない"; continue; }
    [ -e $O/hits_lm_${arm}_s$s.json ] || $PY eval_ablation.py lm lm_${arm}_s$s $O/$n.pt 2>&1 | tail -1
    [ -e $FR/hits_lm_${arm}_s$s.json ] || ABL_GOLD=$D/strokes.json ABL_GOLD_NOTIME=$D/strokes_notime.json ABL_SWIFT=$D ABL_OUT=$FR \
      $PY eval_ablation.py lm lm_${arm}_s$s $O/$n.pt 2>&1 | tail -1
  done
done
log "B 終わり"

# ---- 集計（決め方の「判定のしかた」）
$PY ablation_seeds.py --write
log "すべて終了（$R/結果.md）"
