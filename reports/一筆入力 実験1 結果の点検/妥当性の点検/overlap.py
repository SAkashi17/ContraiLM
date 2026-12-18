from pathlib import Path
import json, collections
D = str(Path(__file__).resolve().parents[3] / "nazori/llm/data") + "/"
def load(p): return [json.loads(l) for l in open(D + p, encoding="utf-8") if l.strip()]
tr, te = load("sentences_train.jsonl"), load("sentences_test.jsonl")
print("train", len(tr), "test", len(te))
rd = lambda s: "".join(c["reading"] for c in s["chunks"])
tr_surf = {s["surface"] for s in tr}; tr_read = collections.Counter(rd(s) for s in tr); tr_line = {s["line"] for s in tr}
sets = {"m1": range(0, 200), "m2": range(400, 600), "alpha": range(700, 800), "mon": list(range(200, 300)) + list(range(600, 700)), "spare": range(300, 400)}
def masked(s):
    r = [c["reading"] for c in s["chunks"]]
    return [] if len(r) < 3 else [tuple(r[:i] + [None] + r[i + 1:]) for i in range(len(r))]
tr_mask = set(m for s in tr for m in masked(s))
# chunk-level coverage: share of test chunks (reading) present in train chunks
tr_chunks = set(c["reading"] for s in tr for c in s["chunks"])
for name, idx in sets.items():
    ss = [te[i] for i in idx]
    print(f"{name}: n={len(ss)} pair={sum(bool(s['pair_words']) for s in ss)} surf_in_train={sum(s['surface'] in tr_surf for s in ss)} line_in_train={sum(s['line'] in tr_line for s in ss)} "
          f"read_in_train={sum(rd(s) in tr_read for s in ss)} near_train={sum(any(m in tr_mask for m in masked(s)) for s in ss)} "
          f"chunks_all_seen={sum(all(c['reading'] in tr_chunks for c in s['chunks']) for s in ss)} "
          f"n_chunks_mean={sum(len(s['chunks']) for s in ss)/len(ss):.2f} kana_mean={sum(len(rd(s)) for s in ss)/len(ss):.1f}")
# duplicates of surfaces within test
print("dup surfaces in test:", len(te) - len({s["surface"] for s in te}), " dup readings in test:", len(te) - len({rd(s) for s in te}))
# test idx 0..399 pair, 400..799 general?
print("pair flags idx<400:", sum(bool(s["pair_words"]) for s in te[:400]), " idx>=400:", sum(bool(s["pair_words"]) for s in te[400:]))
# what are pair words in m1
c = collections.Counter(w for s in te[:200] for w in s["pair_words"])
print("m1 pair words (top 25):", c.most_common(25), "distinct:", len(c))
# near-train with stricter view: edit distance of readings? give examples
ex = [(te[i]["surface"]) for i in range(0, 200) if any(m in tr_mask for m in masked(te[i]))][:6]
print("near_train examples in m1:", ex)
# share of train sentences that contain pair words
print("train sentences with pair words:", sum(bool(s["pair_words"]) for s in tr), "/", len(tr))
