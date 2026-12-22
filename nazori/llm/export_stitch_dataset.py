"""英語の本物のなぞりを継ぎ合わせて作った、日本語ローマ字のなぞりのデータ datasets/japanese-swipe-stitched/ を作る。2026-12-22

線は stitch.py（FUTO Swipe、MIT）、文は学習の文（田中コーパス・Tatoeba、CC BY 2.0 FR）から。学習では毎回その場で作っているので、ここでは種を決めて 1 回分を固定する。
作り方は、学習の「merge・stitcho」と同じ：文節の切れ目ごとに、文ごとに決めた確率で指を離す。折り返しのキーには行き過ぎを足す。
部品がなくて今までの合成（synth2.py）に頼る線（長音「-」を含むものなど）が 1 本でもある文は使わず、全部の線を人の指の動きから作ったものにする。

  python export_stitch_dataset.py [--n 10000] [--seed 20261222]      # 約 2 分。data/stitch_units.npz が要る（python stitch.py build）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import onestroke as osk
import stitch

OUT = Path(__file__).resolve().parents[2] / "datasets/japanese-swipe-stitched"
SCALE = np.array([1000.0, 1000.0, 10000.0])       # x・y は 1/1000 キー幅、t は 0.1 ミリ秒の整数にする


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    parts = stitch._stitcher()
    missing = [0]
    make = parts.stroke

    def stroke(*a, **k):
        x = make(*a, **k)
        missing[0] += x is None
        return x

    parts.stroke = stroke
    sents = osk.load_corpus("train", "r2").sents
    rng = np.random.default_rng(args.seed)
    style = osk.synth_fns("stitcho")[1]
    points, offsets, rows, seen, skipped = [], [0], [], set(), 0
    for i in rng.permutation(len(sents)):
        s = sents[int(i)]
        if len(rows) == args.n:
            break
        if s["surface"] in seen:
            continue
        before = missing[0]
        strokes, meta = osk.synth_form(s, rng, "merge", style=style(rng), synth="stitcho")
        if missing[0] > before:
            skipped += 1
            continue
        seen.add(s["surface"])
        first = len(offsets) - 1
        for x in strokes:
            q = np.round(np.asarray(x, dtype=float) * SCALE).astype(np.int64)
            assert np.abs(q[:, :2]).max() < 2**15 and np.all(np.diff(q[:, 2]) >= 0)
            points.append(q)
            offsets.append(offsets[-1] + len(q))
        rows.append({"id": len(rows), "surface": s["surface"], "reading": "".join(c["reading"] for c in s["chunks"]), "romaji": meta["keys"],
                     "spelling": meta["sp"], "first_stroke": first, "n_strokes": len(strokes), "tanaka_line": s["line"]})
    P = np.concatenate(points)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "strokes.npz", x=P[:, 0].astype(np.int16), y=P[:, 1].astype(np.int16), t=P[:, 2].astype(np.int32), offsets=np.array(offsets, dtype=np.int64))
    with (OUT / "sentences.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"文 {len(rows)}、線 {len(offsets) - 1}、点 {len(P)}、部品がなくて外した文 {skipped}、{(OUT / 'strokes.npz').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
