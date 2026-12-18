#!/usr/bin/env bash
# 2 回目の直し（fix5）を、代役の写しで確かめる。学習は代役、plan・guard は本物。
set -u
W=/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/fix5
S=$W/shadow
PYX=~/venvs/nazori/bin/python
cd "$S"
unset K N OUT TAG SEED SEED2 CMP SETS MINI DRY CORE RETRY LR_ENC LR_LLM FORMS JA_MIX QUICK 2>/dev/null
export SCRATCH=$S/scratch
r() { echo "\$ $*"; "$@" 2>&1 | grep -v "^guard vars\|^+ python\|^STUB eval_onestroke\|^STUB train" | tail -${TAILN:-3}; echo "   → 終了コード ${PIPESTATUS[0]}"; }

echo "=== C1: ふつうの流れ plan enc rw（OUT=o1）→ 進むはず"
TAILN=4 r env OUT=o1 bash run_onestroke.sh plan enc rw
echo "=== C2: 回し直し → 飛ばすはず"
r env OUT=o1 bash run_onestroke.sh enc rw
echo "=== C3: 出力先を退避して、同じ OUT・同じ札で K を変えて回し直す → 段 plan で止まるはず（前は通っていた）"
mv o1 o1_old
r env K=6000 OUT=o1 bash run_onestroke.sh plan enc rw
echo "   o1 の中身: $(ls o1 2>/dev/null | tr '\n' ' ')（空のはず）"
rm -rf o1; mv o1_old o1
echo "=== C4: OUT だけ変えた all → 段 plan で止まるはず（A・enc を回す前）"
r env OUT=o9 bash run_onestroke.sh all
echo "   o9 の中身: $(ls o9 2>/dev/null | tr '\n' ' ')（空のはず）"
echo "=== C5: enc が途中で止まった残りから rw → 止まるはず（TAG=b1）"
r env OUT=o1 TAG=b1 bash run_onestroke.sh plan
r env OUT=o1 TAG=b1 STUB_CRASH=os1_enc_b1 bash run_onestroke.sh enc
r env OUT=o1 TAG=b1 bash run_onestroke.sh rw
echo "   results に os1_enc_rw_b1.pt があるか: $(ls results | grep -c os1_enc_rw_b1)（0 のはず）"
echo "--- RETRY=1 enc → rw は進むはず"
r env OUT=o1 TAG=b1 RETRY=1 bash run_onestroke.sh enc
r env OUT=o1 TAG=b1 bash run_onestroke.sh rw
echo "=== C6: rw のあとで、同じ場所の os1_enc が入れ替わった → 止まるはず（TAG=b2）"
r env OUT=o1 TAG=b2 bash run_onestroke.sh plan enc rw
sleep 1.2; printf 'replaced enc' > o1/os1_enc_b2.pt
r env OUT=o1 TAG=b2 bash run_onestroke.sh rw
echo "=== C7: finetune_real.py が .pt を書いたあと、記録の前に止まった（TAG=t3）→ 案内つきで止まるはず"
r env OUT=o1 TAG=t3 bash run_onestroke.sh plan enc
r env OUT=o1 TAG=t3 STUB_RW_CRASH=1 bash run_onestroke.sh rw
TAILN=1 r env OUT=o1 TAG=t3 bash run_onestroke.sh rw
TAILN=1 r env OUT=o1 TAG=t3 RETRY=1 bash run_onestroke.sh rw
echo "=== C8: 動いている学習に RETRY=1 → 止まるはず（何も移さない）"
r env OUT=o8 TAG=live bash run_onestroke.sh plan
( env OUT=o8 TAG=live STUB_SLEEP=6 bash run_onestroke.sh ctrl > $W/live_first.out 2>&1; echo "1 つ目の終了コード $?" >> $W/live_first.out ) &
sleep 2.5
TAILN=1 r env OUT=o8 TAG=live RETRY=1 bash run_onestroke.sh ctrl
wait
echo "   後ろの 1 つ目: $(tail -1 $W/live_first.out)（0 のはず）。broken の数: $(ls o8 | grep -c broken)（0 のはず）。manifest: $(ls o8 | grep -c 'ctrl_s1_live_manifest')（1 のはず）"
echo "=== C9: 途中で止まった ctrl に RETRY=1 → 3 個を移して回し直すはず（TAG=r1）"
r env OUT=o8 TAG=r1 bash run_onestroke.sh plan
r env OUT=o8 TAG=r1 STUB_CRASH=os1_llm_ctrl_s1_r1 bash run_onestroke.sh ctrl
TAILN=1 r env OUT=o8 TAG=r1 bash run_onestroke.sh ctrl
TAILN=4 r env OUT=o8 TAG=r1 RETRY=1 bash run_onestroke.sh ctrl
echo "   broken の中: $(ls o8/broken_*/ | tr '\n' ' ')"
echo "--- 同じ秒に 2 回移す（date を固定）→ 前に移したものを上書きしないはず"
rm o8/os1_llm_ctrl_s1_r1_manifest.json o8/os1_llm_ctrl_s1_r1_history.json; printf 'FIRST partial' > o8/os1_llm_ctrl_s1_r1.pt
TAILN=1 r env OUT=o8 TAG=r1 PATH="$S/fakebin:$PATH" RETRY=1 STUB_CRASH=os1_llm_ctrl_s1_r1 bash run_onestroke.sh ctrl
TAILN=1 r env OUT=o8 TAG=r1 PATH="$S/fakebin:$PATH" RETRY=1 bash run_onestroke.sh ctrl
echo "   1 回目に移した .pt: $(cat o8/broken_20990101_000000/os1_llm_ctrl_s1_r1.pt)（FIRST partial のはず）。broken の数: $(ls o8 | grep -c broken)（3 のはず）"
echo "=== C10: real40。別の出力先の重みで測った結果が残っている → 止まるはず。同じ場所なら飛ばす"
printf 'w-o1' > o1/os1_llm_ctrl_s1.pt; mkdir -p o2; printf 'w-o2' > o2/os1_llm_ctrl_s1.pt
sleep 1.2; printf '{"ckpt": "o2/os1_llm_ctrl_s1.pt"}' > results/os1_llm_ctrl_s1_decode.json
TAILN=2 r env OUT=o1 bash run_onestroke.sh real40
printf '{"ckpt": "o1/os1_llm_ctrl_s1.pt"}' > results/os1_llm_ctrl_s1_decode.json
TAILN=2 r env OUT=o1 bash run_onestroke.sh real40
echo "=== C11: MINI=1 で K=5 → 注意が出るはず"
env MINI=1 K=5 bash run_onestroke.sh plan 2>&1 | grep -c "注意: MINI=1 なのに" | sed 's/^/   注意の行の数: /'
echo "=== C12: all を最後まで（代役。TAG=full OUT=o5）→ 終了コード 0。回し直しと RETRY=1 の回し直しは、何も変えないはず"
export OUT=o5 TAG=full
TAILN=2 r bash run_onestroke.sh plan A enc rw
$PYX -B make_choice.py o5/os1_enc_choice_full.json o5/os1_plan_full.json o5/os1_enc_full.pt results/os1_enc_rw_full.pt
TAILN=2 r bash run_onestroke.sh all
$PYX -B $W/snap.py take $W/snap_1.json o5 results
TAILN=2 r env RETRY=1 bash run_onestroke.sh all
$PYX -B $W/snap.py take $W/snap_2.json o5 results; $PYX -B $W/snap.py diff $W/snap_1.json $W/snap_2.json
