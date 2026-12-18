"""文の番号 → 評価用の文、6〜24 かな、near_train を、データから自分で出し直す（読むだけ）。"""
import os
import json, hashlib, collections
from pathlib import Path
LLM = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm")
SRC = LLM / "results/onestroke"
plan = json.loads((SRC / "os1_plan.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name in ("sentences_test.jsonl", "sentences_train.jsonl"):
    print(name, "sha256 が plan と同じ:", sha(LLM / "data" / name) == plan["inputs"][name]["sha256"])
test = [json.loads(l) for l in (LLM / "data/sentences_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
train = [json.loads(l) for l in (LLM / "data/sentences_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print("評価用", len(test), "学習用", len(train))
HIRA2KATA = {chr(c): chr(c + 0x60) for c in range(0x3041, 0x3097)}
kata = lambda s: "".join(HIRA2KATA.get(ch, ch) for ch in s)
reading = lambda s: "".join(c["reading"] for c in s["chunks"])
def masks(s):
    r = [c["reading"] for c in s["chunks"]]
    return [] if len(r) < 3 else [tuple(r[:i]) + ("\0",) + tuple(r[i + 1:]) for i in range(len(r))]
train_read = {reading(s) for s in train}
train_mask = {m for s in train for m in masks(s)}
A = json.loads((SRC / "os1_eval_A.json").read_text())
rows = {(r["set"], r["idx"]): r for r in A["rows"] if r["cond"] == "chunk" and r["alpha_kind"] == "main"}
bad = collections.Counter()
for (s, i), r in rows.items():
    t = test[i]
    if r["gold_s"] != t["surface"]: bad["gold_s"] += 1
    if r["gold_r"] != kata(reading(t)): bad["gold_r"] += 1
    n_kana = len(reading(t))
    if r["info"]["n_kana"] != n_kana: bad["n_kana"] += 1
    if r["info"]["kana6_24"] != (6 <= n_kana <= 24): bad["kana6_24"] += 1
    if r["info"]["n_chunks"] != len(t["chunks"]): bad["n_chunks"] += 1
    if r["n_strokes"] != len(t["chunks"]): bad["n_strokes(chunk)"] += 1
    if bool(r["info"]["read_in_train"]) != (reading(t) in train_read): bad["read_in_train"] += 1
    if bool(r["info"]["near_train"]) != any(m in train_mask for m in masks(t)): bad["near_train"] += 1
    if bool(r["info"]["pair"]) != bool(t.get("pair_words")): bad["pair(=pair_words あり)"] += 1
print("400 文の照合で合わない数:", dict(bad) or "なし")
# 表記（surface）が学習用の文と同じ文、alpha の文との重なり
train_surf = {s["surface"] for s in train}
for name, idxs in (("m1", range(0, 200)), ("m2", range(400, 600)), ("alpha", range(700, 800))):
    print(name, "表記が学習用の文と同じ:", sum(test[i]["surface"] in train_surf for i in idxs), " 読みが学習用の文と同じ:", sum(reading(test[i]) in train_read for i in idxs),
          " pair_words あり:", sum(bool(test[i].get("pair_words")) for i in idxs))
al = {(test[i]["surface"], reading(test[i])) for i in range(700, 800)}
print("alpha の 100 文と同じ（表記＋読み）文が m1 に:", sum((test[i]["surface"], reading(test[i])) in al for i in range(0, 200)), " m2 に:", sum((test[i]["surface"], reading(test[i])) in al for i in range(400, 600)))
