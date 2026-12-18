import collections
from fuse import k, load, order
P = {k(l.split("\t")[0]) for l in open("phrases.tsv") if l.strip()}; D = {n: load(n) for n in ("shortdev", "nn", "phr")}
def top(x, b, g=.2, w=3): return max(((s + (b if r in P else 0)), r, t) for s, r, t in order(x, g, w))
base = sum(k(x["cands"][0][0]) == k(x["reading"]) for x in D["phr"]); print("決まり文句 辞書なし", base, "/", len(D["phr"]))
for b in range(0, 7):
    c = {n: sum(top(x, b)[1] == k(x["reading"]) for x in v) for n, v in D.items()}; h = [top(x, b)[2] for x in D["nn"] if x["reading"] == "こんにちは"]; print("b", b, c, "こんにちは", sum(t == "こんにちは" for t in h), "/10")
print(collections.Counter((x["reading"], top(x, 3)[2]) for x in D["phr"] if top(x, 3)[1] != k(x["reading"])).most_common(14))
