"""止まりを秒で測る（合成の時間の作り方を決める材料）。読むだけ。

キーごとの「余分な時間」＝割り当てた格子点 ±1 の、次の点までの時間のうち、その線の動いている時の時間（中央値）を超えた分の合計。
キーの間の「ためらい」＝どのキーにも割り当てられていない格子点（キーから 2 点以上離れた点）で、比が 3 以上の所の余分な時間。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure as M  # noqa: E402
import eval_pilot as ep  # noqa: E402


def timing(traj, reading):
    gxy, stay, ratio, total, dur = M.grid_of(traj)
    best = None
    for sp in ep.spellings(reading):
        seq, types = M.key_types(sp)
        idx, D = M.align(gxy, seq)
        c = float(sum(D[j, i] for i, j in enumerate(idx)))
        if best is None or c < best[0]:
            best = (c, seq, types, idx)
    _, seq, types, idx = best
    med = float(np.median(stay[stay > 0]))
    extra = np.maximum(stay - med, 0.0)
    used = np.zeros(len(stay), bool)
    keyx = []
    for t, j in zip(types, idx):
        lo, hi = max(0, j - 1), min(len(stay), j + 2)
        w = [k for k in range(lo, hi) if not used[k]]
        used[w] = True
        keyx.append((t, float(extra[w].sum()) if w else 0.0))
    hes = [float(extra[k]) for k in range(len(stay)) if not used[k] and ratio[k] >= 3]
    return {"med_step": med, "v_move": 0.25 / med, "keyx": keyx, "hes": hes, "n_keys": len(seq), "dur": dur, "total": total}


def report(label, rows):
    print(f"== {label}（{len(rows)} 本）")
    v = np.array([r["v_move"] for r in rows])
    print(f"  動いている時の速さ（キー幅/秒）10/50/90%: {np.percentile(v, 10):.1f} / {np.median(v):.1f} / {np.percentile(v, 90):.1f}")
    kx = [k for r in rows for k in r["keyx"]]
    for t in ("start", "end", "corner", "corner_dbl", "straight", "straight_dbl"):
        x = np.array([e for tt, e in kx if tt == t])
        if len(x) == 0:
            continue
        print(f"  キーでの余分な時間 {t:13s} {len(x):4d} 本  0 の割合 {np.mean(x < 0.01):.0%}  25/50/75/90%: "
              + " / ".join(f"{np.percentile(x, p) * 1000:.0f}" for p in (25, 50, 75, 90)) + " ms")
    h = np.array([e for r in rows for e in r["hes"]])
    nk = sum(r["n_keys"] for r in rows)
    print(f"  キーの間のためらい: {len(h)} か所（キー 100 個あたり {100 * len(h) / nk:.1f}）  長さ 25/50/75/90%: "
          + (" / ".join(f"{np.percentile(h, p) * 1000:.0f}" for p in (25, 50, 75, 90)) if len(h) else "—") + " ms"
          + f"   0.15 秒以上 {int(np.sum(h >= 0.15))} か所（キー 100 個あたり {100 * np.sum(h >= 0.15) / nk:.1f}）")
    share = np.array([sum(e for _, e in r["keyx"]) / max(r["dur"], 1e-6) for r in rows])
    print(f"  線の時間のうち、キーでの余分な時間の割合 中央値 {np.median(share):.0%}")


def main():
    real, synth = [], []
    for fname, page in M.SESS:
        d = json.loads((M.DATA / fname).read_text(encoding="utf-8"))
        for a in d["attempts"]:
            if a["phase"] == "trial" and a["status"] == "accepted" and a["sentence_id"] not in M.BAD:
                real.append(timing(np.asarray(a["points"], float), a["reading"]))
        for k in range(5):
            for a in ep.synth_session(ep.page_stimuli(page), k)["attempts"]:
                if a["phase"] == "trial" and a["sentence_id"] not in M.BAD:
                    synth.append(timing(np.asarray(a["points"], float), a["reading"]))
    report("本物の一筆（P01、22 文）", real)
    report("合成の一筆（実験 1 の作り方、22 文 × 5 回）", synth)
    recs = [json.loads(l) for l in (M.LLM.parent / "webapp/data/traces/P01.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ch = [timing(np.asarray(r["points"], float), r["reading"]) for r in recs
          if r.get("task") == "sentences" and r["phase"] == "trial" and r["status"] == "accepted" and len(r["reading"]) >= 3]
    report("本物の文節ごと（P01 の文章モード、3 かな以上）", ch)
    wd = [timing(np.asarray(r["points"], float), r["reading"]) for r in recs
          if r.get("task") != "sentences" and r["phase"] == "trial" and r["status"] == "accepted" and len(r["reading"]) >= 2]
    report("本物の単語（P01 の単語モード、2 かな以上）", wd)


if __name__ == "__main__":
    main()
