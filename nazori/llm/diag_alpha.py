"""線を信じる強さ α の細かい調べ：2 つに分けた交差検証（results/diag/決め方.md の E）。学習はしない。

  python diag_alpha.py     → results/diag/alpha.json
"""
from __future__ import annotations
import hashlib, json
from math import comb
from diag_lm import kata, D, GOLD

ALPHAS = ["0.1", "0.15", "0.2", "0.25", "0.3", "0.35", "0.4", "0.5"]


def mcnemar(a, b):
    p = sum(x and not y for x, y in zip(a, b)); m = sum(y and not x for x, y in zip(a, b)); n = p + m
    return p, m, (min(1.0, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n) if n else 1.0)


def main():
    gold = {g["id"]: kata(g["reading"]) for g in json.load(open(GOLD, encoding="utf-8"))}
    half = {i: "A" if int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 == 0 else "B" for i in gold}
    ok = {}
    for a in ALPHAS:
        f = D / ("lm_std.json" if a == "0.25" else f"alpha_{a}.json")
        ok[a] = {r["id"]: bool(r["cands"]) and r["cands"][0][0] == gold[r["id"]] for r in json.load(open(f, encoding="utf-8"))}
    res = {"文の数": {h: sum(v == h for v in half.values()) for h in "AB"}, "α ごと": {}}
    for a in ALPHAS:
        res["α ごと"][a] = {h: sum(ok[a][i] for i in gold if half[i] == h) for h in "AB"} | {"全部": sum(ok[a].values())}
    pick = {}
    for h in "AB":
        best = max(ALPHAS, key=lambda a: (res["α ごと"][a][h], -abs(float(a) - 0.25)))
        pick[h] = best
    cv = {i: ok[pick["B" if half[i] == "A" else "A"]][i] for i in gold}          # 選ぶのに使っていない半分で数える
    base = {i: ok["0.25"][i] for i in gold}
    ids = sorted(gold); p, m, pv = mcnemar([cv[i] for i in ids], [base[i] for i in ids])
    res["A で選んだ α"] = pick["A"]; res["B で選んだ α"] = pick["B"]
    res["交差検証の数"] = sum(cv.values()); res["X（α 0.25）"] = sum(base.values())
    res["X との比べ"] = {"交差検証だけ合った": p, "X だけ合った": m, "p": round(pv, 4)}
    same_dir = (float(pick["A"]) - 0.25) * (float(pick["B"]) - 0.25) > 0
    res["判定"] = "α を変える価値がある向き" if res["交差検証の数"] - res["X（α 0.25）"] >= 3 and same_dir else "今の 0.25 のままでよい"
    (D / "alpha.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
