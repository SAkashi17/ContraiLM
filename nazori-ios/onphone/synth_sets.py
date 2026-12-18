"""モデルを選ぶための合成の線（全部、作りおき）を、tune が読む形にする。会話の物差し（conv/eval_items.pkl）と、今までの合成 400 文。 → work/sel_*.json"""
import itertools, json, pickle, sys
from pathlib import Path
H = Path(__file__).resolve().parent; L = H.parents[1] / "nazori/llm"; sys.path[:0] = [str(L), str(L.parent / "common")]
import distill as D
I = pickle.load(open(L / "results/conv/eval_items.pkl", "rb")); out = {}
for w, f, r, s in I: out.setdefault({"会話の文": "conv", "会話の文節": "chunk", "決まり文句": "phr", "単語": "word"}[w], []).append({"reading": r, "feats": [x.ravel().tolist() for x in f]})
out["syn400"] = [{"reading": r, "feats": [x.ravel().tolist() for x in f]} for f, r, s, _ in itertools.chain(D.test_items("m1", D.TEST_SEED), D.test_items("m2", D.TEST_SEED))]
for k, v in out.items(): (H / f"work/sel_{k}.json").write_text(json.dumps(v)); print(k, len(v))
