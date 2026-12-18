"""FUTO Swipe（英語の実データ, MIT）を、読み取り部の事前学習に使える小さな形式に変換する。

入力: data/futo_raw/{train,dev}.jsonl（huggingface.co/datasets/futo-org/swipe.futo.org の swipe-1）
  1件 = {"word": "The", "data": [{"t": ms, "x": 0〜1, "y": 0〜1}, ...], "canvas_width", "canvas_height", ...}
  座標はキーボード（文字3段）の幅と高さで 0〜1 にそろえてある。キー配置（swipe-5/layouts/qwerty.json）は
  横 10 キー・縦 3 段で、段のずれは 0・0.5・1.5 キー。こちらの webapp（nazori.js）と同じ。

変換: x = x*10 - 0.5, y = y*3 - 0.5（キー幅・段の高さを単位にする。webapp の実データと同じ単位）、t は秒。
  単語は小文字にし、前後の句読点を取ったうえで、a〜z だけでできた語を残す（ハイフンなどを含む語は捨てる）。

出力: data/futo_{split}_points.npy (float32, (N点, 3))、futo_{split}_offsets.npy (int64, 件数+1)、
      futo_{split}_words.txt（1行1語）、futo_{split}_meta.json（件数など）

  python -I prep_futo.py            # train と dev を変換する
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "futo_raw"
OUT = HERE / "data"
LETTERS = set("abcdefghijklmnopqrstuvwxyz")
STRIP = ".,:;!?\"'()[]"


def convert(split: str) -> dict:
    src = RAW / f"{split}.jsonl"
    pts_chunks, offsets, words = [], [0], []
    n_in = n_bad_word = n_short = n_bad_json = 0
    buf, buf_n = [], 0
    with open(src, encoding="utf-8") as f:
        for line in f:
            n_in += 1
            try:
                r = json.loads(line)
                w = str(r["word"]).lower().strip(STRIP)          # 文中の語に付いた句読点（lava. など）はなぞっていない
                d = r["data"]
            except (json.JSONDecodeError, KeyError, TypeError):
                n_bad_json += 1
                continue
            if not w or not set(w) <= LETTERS:
                n_bad_word += 1
                continue
            try:
                a = np.array([[p["x"], p["y"], p["t"]] for p in d], dtype=np.float64)
            except (KeyError, TypeError):
                n_bad_json += 1
                continue
            if a.ndim != 2 or len(a) < 2 or not np.all(np.isfinite(a)):
                n_short += 1
                continue
            a[:, 0] = a[:, 0] * 10.0 - 0.5
            a[:, 1] = a[:, 1] * 3.0 - 0.5
            a[:, 2] = (a[:, 2] - a[0, 2]) / 1000.0
            buf.append(a.astype(np.float32)); buf_n += len(a)
            offsets.append(offsets[-1] + len(a))
            words.append(w)
            if buf_n > 5_000_000:
                pts_chunks.append(np.concatenate(buf)); buf, buf_n = [], 0
            if n_in % 100000 == 0:
                print(f"{split}: {n_in} 行", flush=True)
    if buf:
        pts_chunks.append(np.concatenate(buf))
    pts = np.concatenate(pts_chunks) if pts_chunks else np.zeros((0, 3), np.float32)
    np.save(OUT / f"futo_{split}_points.npy", pts)
    np.save(OUT / f"futo_{split}_offsets.npy", np.asarray(offsets, dtype=np.int64))
    (OUT / f"futo_{split}_words.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    lens = np.diff(offsets)
    dur = np.array([pts[offsets[i + 1] - 1, 2] for i in range(len(words))]) if words else np.zeros(0)
    meta = {"split": split, "lines": n_in, "kept": len(words), "dropped_word": n_bad_word,
            "dropped_short": n_short, "dropped_json": n_bad_json, "points": int(len(pts)),
            "points_median": float(np.median(lens)) if len(lens) else 0.0,
            "duration_median_s": float(np.median(dur)) if len(dur) else 0.0,
            "unique_words": len(set(words)),
            "double_letter_share": float(np.mean([any(a == b for a, b in zip(w, w[1:])) for w in words])) if words else 0.0}
    (OUT / f"futo_{split}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(split, meta, flush=True)
    return meta


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["dev", "train"]):
        convert(s)
