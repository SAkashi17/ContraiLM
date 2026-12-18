"""「変換の損」を測る合成の線：同じ文・同じ乱数で、(a) iPhone の配置をねらった線、(b) v1 の配置をねらって、iPhone に変換した線。
文は学習用の文（比べる文とは重ならない）から、かな 14〜24 文字のものを選ぶ。一筆 30 文、文節ごと 30 文。"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import data
sys.path[:0] = [str(data.NAZORI / "llm"), str(data.NAZORI / "common")]
from keyboard import key_positions
from synth2 import random_style, synth_stroke

V1, IPHONE = key_positions(), key_positions(offsets=(0.0, 0.0, 1.5))


def items() -> list[dict]:
    used = {i["surface"] for i in data.load()}
    pool = [json.loads(l) for l in (data.NAZORI / "llm/data/sentences_train.jsonl").open(encoding="utf-8")]
    pool = [s for s in pool if 14 <= len("".join(c["reading"] for c in s["chunks"])) <= 24 and s["surface"] not in used]
    pick = np.random.default_rng(20261215).choice(len(pool), 60, replace=False)
    out = []
    for n, k in enumerate(pick):
        s, form = pool[k], "one" if n < 30 else "chunk"
        keys = [c["hepburn"] for c in s["chunks"]] if form == "chunk" else ["".join(c["hepburn"] for c in s["chunks"])]
        for arm, pos in (("a", IPHONE), ("b", V1)):
            rng = np.random.default_rng(1000 + n); style = random_style(rng)
            st = data._join([synth_stroke(w, pos, rng, **style) for w in keys], [None] * (len(keys) - 1))
            it = {"id": f"loss_{form}_{n:02d}_{arm}", "layout": "iphone-ja-v1" if arm == "a" else "qwerty-v1", "strokes": st}
            out.append({"id": it["id"], "reading": "".join(c["reading"] for c in s["chunks"]), "surface": s["surface"], "strokes": data.for_ios(it)})
    return out
