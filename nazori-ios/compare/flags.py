"""線と文の印を、iOS の結果を見る前に固定する → flags.json（座標は書かない）。
bad：正解の綴りを通っていない線（eval_pilot.line_check。s40 は文節ごとに見て、1 つでもあれば）。near：学習の文の読みとの、いちばん近い編集距離÷長さ。
dup：同じキーが続く所があるか（ヘボン式）。out：iOS に入れるとき、画面の左の外に出る点があるか。"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import data
sys.path[:0] = [str(data.NAZORI / "llm"), str(data.NAZORI / "common")]
from eval_pilot import line_check
from kana_romaji import kana_to_romaji

def nearest(q: str, A: np.ndarray, L: np.ndarray) -> float:
    c = np.array([ord(x) for x in q]); prev = np.tile(np.arange(A.shape[1] + 1, dtype=np.int16), (len(A), 1))
    for i, x in enumerate(c, 1):
        cur = np.empty_like(prev); cur[:, 0] = i
        sub = prev[:, :-1] + (A != x); dele = prev[:, 1:] + 1; best = np.minimum(sub, dele)
        for j in range(1, A.shape[1] + 1): cur[:, j] = np.minimum(best[:, j - 1], cur[:, j - 1] + 1)
        prev = cur
    return float((prev[np.arange(len(A)), L] / len(q)).min())

rd = sorted({"".join(c["reading"] for c in json.loads(l)["chunks"]) for l in (data.NAZORI / "llm/data/sentences_train.jsonl").open(encoding="utf-8")})
rd = [r for r in rd if len(r) <= 40]; L = np.array([len(r) for r in rd]); A = np.zeros((len(rd), 40), np.int32)
for i, r in enumerate(rd): A[i, :len(r)] = [ord(c) for c in r]
chunks = {s["id"]: [c["reading"] for c in s["chunks"]] for s in json.loads((data.WEB / "sentences.json").read_text(encoding="utf-8"))["trials"]}
out = {}
for it in data.load():
    S = data.for_ours(it)
    if it["set"] == "s40": bad = any(line_check(s, r)["line_level"] == "bad" for s, r in zip(S, chunks[int(it["id"][4:])]))
    else: bad = line_check(np.concatenate(S), it["reading"])["line_level"] == "bad"
    k = kana_to_romaji(it["reading"], "hepburn")
    out[it["id"]] = {"bad": bool(bad), "near": round(nearest(it["reading"], A, L), 3), "dup": any(a == b for a, b in zip(k, k[1:])),
                     "out": bool(min(p[0] for s in data.for_ios(it) for p in s) < 0)}
Path("flags.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))
for n in data.SETS:
    g = [v for k, v in out.items() if k.startswith(n + ":")]
    print(n, len(g), "途中で切れている等", sum(v["bad"] for v in g), "学習によく似た文", sum(v["near"] <= .3 for v in g), "同じキーが続く", sum(v["dup"] for v in g), "左の外に出る", sum(v["out"] for v in g))
