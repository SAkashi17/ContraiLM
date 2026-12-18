import json, sys, itertools, collections
sys.path.insert(0, "../compare"); import score; k = score.kata
def load(n): return json.load(open(f"work/lex_{n}.json"))
def order(x, g, w, A=.25):
    lm = {}; 
    for r, s, rs, ts, fit in x["cands"]: lm[k(r)] = (ts - A * fit, fit, s, r)
    fr = {k(r): (f, s, fit, m) for r, s, fit, f, m in x["words"]}; out = []
    for r in set(lm) | set(fr):
        L, fit, s = (lm[r][0], lm[r][1], lm[r][2]) if r in lm else (fr[r][3], fr[r][2], fr[r][1])
        out.append((L + A * fit + (g * fr[r][0] if r in fr else -w), r, s))
    return sorted(out, reverse=True)
if __name__ == "__main__":
    D = {n: load(n) for n in ("shortdev", "nn")}; base = {n: sum(k(x["cands"][0][0]) == k(x["reading"]) for x in v) for n, v in D.items()}; print("辞書なし", base, "モデル＋辞書の候補に正解", {n: sum(k(x["reading"]) in {k(c[0]) for c in x["cands"]} | {k(c[0]) for c in x["words"]} for x in v) for n, v in D.items()})
    R = []
    for g, w in itertools.product((0, .1, .2, .3, .5, .8), (0, 1, 2, 3, 4, 6)):
        c = {n: [order(x, g, w)[0][1] == k(x["reading"]) for x in v] for n, v in D.items()}; R.append((sum(map(sum, c.values())), -g, -w, 0, sum(c["shortdev"][:250]), sum(c["shortdev"][250:]), sum(c["nn"])))
    R.sort(reverse=True)
    for r in R[:10]: print(f"合計 {r[0]} g {-r[1]} ω {-r[2]}｜語 {r[4]}/250 文節 {r[5]}/250 ん {r[6]}/200")
