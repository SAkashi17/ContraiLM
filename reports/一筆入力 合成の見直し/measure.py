"""本物の線と合成の線の違いを、読み取り部が見る形（featurize の格子）で測る。読むだけ。

  python measure.py [--variant NAME]   # NAME は realsynth.py の設定（なしなら実験 1 の合成）

出すもの（線の種類ごと）:
  速さ（キー幅／秒）、道のり÷理想、格子点の数、止まり（ratio = 次の点までの時間 ÷ 中央値）の分布、複製されるフレームの割合、
  綴りのキーを順に割り当てたときの、キーごとの距離と止まり（始点・終点・重なり・角・まっすぐ）。
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np

LLM = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm")
sys.path.insert(0, str(LLM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pilot as ep  # noqa: E402
import onestroke as osk  # noqa: E402
from synth2 import runs  # noqa: E402

POS = osk.POS
DATA = LLM.parent / "webapp" / "data_pilot"
SESS = [("nazori-pilot-957c3fe9b973a327.json", ep.PAGE_DEFAULT), ("nazori-pilot-40a243a1a8a0f3ac.json", LLM.parent / "webapp" / "pilot" / "onestroke_pilot_set2.html")]
BAD = {"M02", "M08"}            # 線で確かめられなかった 2 文


def grid_of(traj):
    """featurize と同じ格子（道のり 0.25 キーごと）の点と、次の点までの時間、中央値との比。"""
    g = osk._stay_grid(np.asarray(traj, float))
    gx = np.interp(g["grid"], g["cum"][g["keep"]], g["xy"][g["keep"], 0])
    gy = np.interp(g["grid"], g["cum"][g["keep"]], g["xy"][g["keep"], 1])
    return np.stack([gx, gy], 1), g["stay"], g["ratio"], g["total"], float(g["t"][-1])


def align(gxy, keys):
    """キー（縮めた綴り）を格子点に、順番を守って割り当てる（距離の合計が最小）。返り値：キーごとの格子点の番号。"""
    K = np.stack([np.asarray(POS[c], float) for c in keys])
    D = np.linalg.norm(gxy[:, None, :] - K[None], axis=2)          # (n, m)
    n, m = D.shape
    INF = 1e18
    cost = np.full((m, n), INF); arg = np.zeros((m, n), int)
    cost[0] = D[:, 0]
    for i in range(1, m):
        best, bj = INF, -1
        for j in range(n):
            if j - 1 >= 0 and cost[i - 1, j - 1] < best:          # 前のキーは、これより前の点（同じ点も許す）
                best, bj = cost[i - 1, j - 1], j - 1
            if cost[i - 1, j] < best:
                best, bj = cost[i - 1, j], j
            cost[i, j] = best + D[j, i]; arg[i, j] = bj
    j = int(np.argmin(cost[m - 1])); out = [j]
    for i in range(m - 1, 0, -1):
        j = int(arg[i, j]); out.append(j)
    return out[::-1], D


def key_types(keys_full):
    seq, dbl = runs(keys_full)
    P = np.stack([np.asarray(POS[c], float) for c in seq])
    types = []
    for k in range(len(seq)):
        if k == 0:
            t = "start"
        elif k == len(seq) - 1:
            t = "end"
        else:
            a, b = P[k] - P[k - 1], P[k + 1] - P[k]
            ang = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
            t = "corner" if ang > 45 else "straight"
        types.append(t + ("_dbl" if dbl[k] else ""))
    return seq, types


def line_stats(traj, reading):
    gxy, stay, ratio, total, dur = grid_of(traj)
    best = None
    for sp in ep.spellings(reading):
        seq, types = key_types(sp)
        idx, D = align(gxy, seq)
        c = float(sum(D[j, i] for i, j in enumerate(idx)))
        if best is None or c < best[0]:
            best = (c, seq, types, idx, D)
    _, seq, types, idx, D = best
    ideal = float(np.linalg.norm(np.diff(np.stack([POS[c] for c in seq]), axis=0), axis=1).sum())
    per_key = []
    for i, (t, j) in enumerate(zip(types, idx)):
        lo, hi = max(0, j - 1), min(len(ratio), j + 2)
        per_key.append((t, float(D[j, i]), float(ratio[lo:hi].max())))
    # 止まり（ratio ≥ 3）が、どのキーの近く（割り当てた点の ±1）にあるか
    near = {}
    for j in np.flatnonzero(ratio >= 3):
        ks = [types[i] for i, jj in enumerate(idx) if abs(jj - int(j)) <= 1]
        lab = ks[0] if ks else "between"
        near[lab] = near.get(lab, 0) + 1
    return {"speed": total / max(dur, 1e-6), "path_ratio": total / max(ideal, 1e-6), "n_grid": len(ratio), "ratio": ratio,
            "dup": float(np.clip(np.floor(ratio) - 2, 0, 4).sum() / len(ratio)), "per_key": per_key, "near": near, "dur": dur}


def summarize(label, stats):
    r = np.concatenate([s["ratio"] for s in stats])
    pk = [k for s in stats for k in s["per_key"]]
    def q(v, ps=(10, 50, 90)):
        return " / ".join(f"{np.percentile(v, p):.2f}" for p in ps)
    print(f"== {label}（{len(stats)} 本）")
    print(f"  速さ（キー幅/秒）10/50/90%: {q([s['speed'] for s in stats])}   道のり÷理想: {q([s['path_ratio'] for s in stats])}")
    print(f"  止まりの比 ratio 50/90/95/99%: {q(r, (50, 90, 95, 99))}   ratio≥3 の点 {np.mean(r >= 3):.1%}、≥6 {np.mean(r >= 6):.1%}、≥12 {np.mean(r >= 12):.2%}"
          f"   複製フレーム／格子点 {np.mean([s['dup'] for s in stats]):.3f}")
    print("  キーの種類ごと：本数、距離の中央値／90%、止まりの比の中央値／90%、止まりの比≥3 の割合")
    for t in ("start", "end", "end_dbl", "corner", "corner_dbl", "straight", "straight_dbl"):
        v = [(d, rr) for tt, d, rr in pk if tt == t]
        if not v:
            continue
        d, rr = np.array(v).T
        print(f"    {t:13s} {len(v):4d}  距離 {np.median(d):.2f}／{np.percentile(d, 90):.2f}   比 {np.median(rr):.2f}／{np.percentile(rr, 90):.2f}   ≥3 {np.mean(rr >= 3):.0%}")
    near = {}
    for s in stats:
        for k, v in s["near"].items():
            near[k] = near.get(k, 0) + v
    tot = sum(near.values())
    print("  止まり（ratio≥3 の点）の場所: " + "、".join(f"{k} {v}（{v / tot:.0%}）" for k, v in sorted(near.items(), key=lambda kv: -kv[1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--chunks", action="store_true", help="P01 の文章モード（文節ごと）の線も測る")
    args = ap.parse_args()
    real, synth = [], []
    for fname, page in SESS:
        d = json.loads((DATA / fname).read_text(encoding="utf-8"))
        for a in d["attempts"]:
            if a["phase"] == "trial" and a["status"] == "accepted" and a["sentence_id"] not in BAD:
                real.append(line_stats(np.asarray(a["points"], float), a["reading"]))
        stim = [s for s in ep.page_stimuli(page) if s[1] != "practice" and s[0] not in BAD]
        for k in range(args.seeds):
            if args.variant:
                import realsynth
                sess = realsynth.synth_session(ep.page_stimuli(page), k, args.variant)
            else:
                sess = ep.synth_session(ep.page_stimuli(page), k)
            for a in sess["attempts"]:
                if a["phase"] == "trial" and a["sentence_id"] not in BAD:
                    synth.append(line_stats(np.asarray(a["points"], float), a["reading"]))
    summarize("本物の一筆（P01、22 文）", real)
    summarize(f"合成の一筆（同じ 22 文 × {args.seeds} 回、{args.variant or '実験 1 の作り方'}）", synth)
    if args.chunks:
        recs = [json.loads(l) for l in (LLM.parent / "webapp/data/traces/P01.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ch = [line_stats(np.asarray(r["points"], float), r["reading"]) for r in recs
              if r.get("task") == "sentences" and r["phase"] == "trial" and r["status"] == "accepted" and len(r["reading"]) >= 3]
        summarize("本物の文節ごと（P01 の文章モード、3 かな以上）", ch)


if __name__ == "__main__":
    main()
