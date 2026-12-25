"""停留の比較で「なし」だけが外した文の、誤りの型を数える（決め方の「並べるもの」の最後の項目）。

答えと正解をローマ字にして比べる。分けられるのは「違いが同じキーの連続だけ」「違いがのばす音だけ」「それ以外」の 3 つ。
「それ以外」には、キーの取り違えや抜けのほか、助詞の入れ替わりや別の言葉への言い換えも入るので、違いの大きさも並べる。

  python ablation_seeds_errtypes.py
"""
import json
import re
from collections import Counter

import jaconv

import ablation_seeds as A

REP, LONG, REST = "同じキーの連続だけ（っ・重なる文字）", "のばす音だけ", "それ以外"


def roma(k: str) -> str:
    return jaconv.kana2alphabet(jaconv.kata2hira(k)).replace("ー", "-")


def collapse(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", s)


def longv(s: str) -> str:
    return re.sub(r"ou", "o", re.sub(r"uu", "u", re.sub(r"ei", "e", s))).replace("-", "")


def norm(s: str) -> str:
    return longv(collapse(s))


def kind(pred: str, gold: str) -> str:
    a, b = roma(pred), roma(gold)
    return REP if collapse(a) == collapse(b) else LONG if norm(a) == norm(b) else REST


def preds(arm: str, seed: int) -> dict:
    out = {}
    for part in ("D1", "D23"):
        for x in json.load(open(A.path_of("A", arm, seed, part), encoding="utf-8")):
            out[x["id"]] = jaconv.hira2kata(x["cands"][0][0] if x["cands"] else "")
    return out


def main():
    G, total, dist, partly, ids = A.gold_readings(), Counter(), Counter(), 0, set()
    for s in A.COMP["A"]["new"]:
        t, n, c = preds("time", s), preds("notime", s), Counter()
        for i, g in G.items():
            if i.startswith("w") or t[i] != g or n[i] == g:  # 短い言葉（w）は主な判定に入れていない
                continue
            k = kind(n[i], g); c[k] += 1; ids.add(i)
            if k == REST:
                a, b = roma(n[i]), roma(g); d = A.edit(a, b)
                dist["2 字以内" if d <= 2 else "3〜5 字" if d <= 5 else "6 字以上"] += 1
                partly += A.edit(norm(a), norm(b)) < d
        total += c
        print(f"種 {s}: {dict(c)}")
    print(f"計: 延べ {sum(total.values())} 文（違う文では {len(ids)}） {dict(total)}")
    print(f"「それ以外」のローマ字の違い: {dict(dist)}、一部に連続・のばす音の違いも含みうる文 {partly}")


if __name__ == "__main__":
    main()
