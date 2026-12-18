"""本物・実験 1 の合成（v1）・新しい合成（real）を、同じ読みで作って、同じ物差しで並べる。読むだけ。

  python calibrate.py [--seeds 3] [--which word,chunk,one]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure as M  # noqa: E402
import measure2 as M2  # noqa: E402
import eval_pilot as ep  # noqa: E402
import onestroke as osk  # noqa: E402
import realsynth as rs  # noqa: E402
from synth2 import random_style, synth_stroke  # noqa: E402
from kana_romaji import kana_to_romaji  # noqa: E402


def stats(lines):
    rows = []
    for traj, reading in lines:
        a = M.line_stats(traj, reading)
        b = M2.timing(traj, reading)
        rows.append((a, b))
    out = {}
    out["n"] = len(rows)
    out["v_move"] = float(np.median([b["v_move"] for _, b in rows]))
    kx = [k for _, b in rows for k in b["keyx"]]
    for t in ("start", "end", "corner", "corner_dbl", "straight", "straight_dbl"):
        x = np.array([e for tt, e in kx if tt == t])
        out[t] = (float(np.median(x)) * 1000, float(np.mean(x < 0.01)), len(x)) if len(x) else None
    nk = sum(b["n_keys"] for _, b in rows)
    h = np.array([e for _, b in rows for e in b["hes"]])
    out["hes"] = 100 * len(h) / nk
    out["long"] = 100 * float(np.sum(h >= 0.15)) / nk
    r = np.concatenate([a["ratio"] for a, _ in rows])
    out["r90"], out["r99"], out["ge3"] = float(np.percentile(r, 90)), float(np.percentile(r, 99)), float(np.mean(r >= 3))
    pk = [k for a, _ in rows for k in a["per_key"]]
    out["dist"] = float(np.median([d for _, d, _ in pk]))
    out["path"] = float(np.median([a["path_ratio"] for a, _ in rows]))
    return out


def show(title, cols):
    print(f"\n=== {title}")
    names = list(cols)
    print("項目".ljust(22) + "".join(n.rjust(16) for n in names))
    def row(label, f):
        print(label.ljust(22) + "".join(f(cols[n]).rjust(16) for n in names))
    row("本数", lambda c: str(c["n"]))
    row("動く速さ（キー幅/秒）", lambda c: f"{c['v_move']:.1f}")
    for t in ("start", "end", "corner", "corner_dbl", "straight", "straight_dbl"):
        row(f"止まり {t}（ms, 0の割合）", lambda c, t=t: "—" if not c[t] else f"{c[t][0]:.0f}, {c[t][1]:.0%}")
    row("ためらい／100キー", lambda c: f"{c['hes']:.1f}")
    row("うち0.15秒以上／100キー", lambda c: f"{c['long']:.1f}")
    row("比 90%・99%", lambda c: f"{c['r90']:.1f}・{c['r99']:.1f}")
    row("比≥3 の点", lambda c: f"{c['ge3']:.1%}")
    row("キーからの距離（中央値）", lambda c: f"{c['dist']:.2f}")
    row("道のり÷理想（中央値）", lambda c: f"{c['path']:.2f}")


def synth_lines(readings, seeds, which):
    out = []
    for k in range(seeds):
        rng = np.random.default_rng([20261214, k, 7])
        for reading in readings:
            sp = "hepburn" if rng.random() < 0.5 else "kunrei"
            keys = kana_to_romaji(reading, sp)
            if which == "v1":
                tr = synth_stroke(keys, osk.POS, rng, **random_style(rng))
            else:
                tr = rs.synth_stroke_real(keys, osk.POS, rng, **rs.random_style_real(rng))
            out.append((np.asarray(tr, float), reading))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--which", default="word,chunk,one")
    args = ap.parse_args()
    recs = [json.loads(l) for l in (M.LLM.parent / "webapp/data/traces/P01.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sets = {}
    if "word" in args.which:
        sets["単語（P01 の単語モード）"] = [(np.asarray(r["points"], float), r["reading"]) for r in recs
                                     if r.get("task") != "sentences" and r["phase"] == "trial" and r["status"] == "accepted" and len(r["reading"]) >= 2]
    if "chunk" in args.which:
        sets["文節（P01 の文章モード）"] = [(np.asarray(r["points"], float), r["reading"]) for r in recs
                                     if r.get("task") == "sentences" and r["phase"] == "trial" and r["status"] == "accepted" and len(r["reading"]) >= 3]
    if "one" in args.which:
        one = []
        for fname, _ in M.SESS:
            d = json.loads((M.DATA / fname).read_text(encoding="utf-8"))
            one += [(np.asarray(a["points"], float), a["reading"]) for a in d["attempts"]
                    if a["phase"] == "trial" and a["status"] == "accepted" and a["sentence_id"] not in M.BAD]
        sets["一筆（P01、確かめ用）"] = one
    for title, real in sets.items():
        readings = [r for _, r in real]
        cols = {"本物": stats(real), "合成 v1": stats(synth_lines(readings, args.seeds, "v1")), "合成 real": stats(synth_lines(readings, args.seeds, "real"))}
        show(title, cols)


if __name__ == "__main__":
    main()
