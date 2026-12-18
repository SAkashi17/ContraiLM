"""本人の短い線（文章モードの文節 1 つずつ、単語モードの単語）を、確かめの道具に渡す形にする。線は Mac の外に出さない。"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common"), str(N / "webapp")]
from eval_encoder import load_sentence_chunks, load_trials
def item(i, r, p): return {"id": str(i), "reading": r, "strokes": [np.asarray(p, float).tolist()], "frames": [0], "feat_sum": [], "feat0": [], "lp0": [], "prefix_len": 0, "prefix": [], "cands": [["", "", 0, 0]]}
C = [item(k, r["reading"], r["points"]) for k, r in enumerate(load_sentence_chunks())]; T = load_trials(); print(type(T), str(T[0] if isinstance(T, list) else list(T)[0])[:300])
(H / "work/short_chunks.json").write_text(json.dumps(C, ensure_ascii=False)); print(len(C), [c["reading"] for c in C[:12]])
W = [item(k, r["reading"], r["points"]) for k, r in enumerate(T)]; (H / "work/short_words.json").write_text(json.dumps(W, ensure_ascii=False)); print("単語", len(W), "うち最小対", sum(r.get("set") == "pair" for r in T)); (H / "work/short_words_set.json").write_text(json.dumps([r.get("set") for r in T]))
