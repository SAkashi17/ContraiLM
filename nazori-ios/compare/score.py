"""iOS 標準と一体型の読みを、設計.md の決まりで採点する。線の座標は使わない。

  python score.py <ios.jsonl> <ours.jsonl> --out <結果.json>
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402

A, B = ("m2",), ("c1", "e0", "s40")
FLAGS = json.loads((HERE / "flags.json").read_text()); VAR = json.loads((HERE / "variants.json").read_text())


def clean(s: str) -> str:
    return re.sub(r"[\s​-‍⁠﻿￼]", "", unicodedata.normalize("NFKC", s))


def kata(s: str) -> str:
    s = re.sub("[-‐-―−ーｰ]", "ー", clean(s))
    s = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)
    return re.sub(r"[nN]$", "ン", s)


def _num(m) -> str:
    n, out = int(m[0]), ""
    if n == 0: return "〇"
    for v, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d, n = divmod(n, v)
        if d: out += ("" if d == 1 and u else "〇一二三四五六七八九"[d]) + u
    return out


def norm(s: str) -> str:
    s = re.sub(r"\d{1,4}", _num, clean(s))
    for a, b in VAR["rules"]: s = re.sub(a, b, s)
    return s


_tagger = None


def mixed_ok(text: str, gold: str) -> bool:
    """欄に漢字が混ざったとき：漢字の所を 1 字以上のかなの穴とみて正解に当てはめ、その読みが UniDic の読みと合えば一致とする。"""
    global _tagger
    if _tagger is None:
        import fugashi; _tagger = fugashi.GenericTagger(f"-d {__import__('unidic_lite').DICDIR} -r /dev/null")
    parts = re.split(r"([^ァ-ヺー]+)", kata(text))
    m = re.fullmatch("".join("(.+)" if i % 2 else re.escape(p) for i, p in enumerate(parts)), gold)
    if not m: return False
    for k, hole in zip(parts[1::2], m.groups()):
        reads = {"".join(kata(w.feature[17] if len(w.feature) > 17 and w.feature[17] != "*" else w.surface) for w in path) for path in _tagger.nbestToNodeList(k, 10)}
        if hole not in reads: return False
    return True


def edit(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def boot(d: np.ndarray, strata: np.ndarray, reps: int = 10000, seed: int = 20261215):
    rng = np.random.default_rng(seed)
    m = sum(d[idx][rng.integers(0, len(idx), (reps, len(idx)))].sum(1) for s in np.unique(strata) for idx in [np.where(strata == s)[0]]) / len(d)
    return [round(float(x), 4) for x in np.percentile(m, [2.5, 97.5])]


def load(p) -> dict:
    """id ごとに、最初の有効な 1 回（ours には有効・無効がない）。"""
    out: dict = {}
    for r in map(json.loads, open(p, encoding="utf-8")):
        if not r.get("problem"): out.setdefault(r["id"], r)
    return out


def rows(items, ios, ours) -> list[dict]:
    out = []
    for it in items:
        if it["id"] not in ios: continue
        g, gs = kata(it["reading"]), it["surface"]
        a, b = ios[it["id"]], ours[it["id"]]["cands"]
        ar, br = kata(a["text"]), kata(b[0][0]); mix = bool(re.search(r"[^ァ-ヺーA-Za-z]", ar))
        ac, bc = list(dict.fromkeys(a["more"] or a["cands"]))[:3], [x[1] for x in b[:3]]
        strict = ar == g; ok = strict or (mix and (mixed_ok(a["text"], g) or norm(a["text"]) == norm(gs)))
        r = {"id": it["id"], "set": it["set"], "n": len(g), "gold": g, "gold_s": gs, "ios_r": ar, "ours_r": br, "mixed": mix, "ios_strict": strict,
             "ios_read": ok, "ours_read": br == g, "ios_edit": 0 if ok else edit(ar, g), "ours_edit": edit(br, g), "ios_c": ac, "ours_c": bc, **FLAGS[it["id"]]}
        for who, c in (("ios", ac), ("ours", bc)):
            r[f"{who}_s1"], r[f"{who}_s3"] = [clean(x) for x in c[:1]] == [clean(gs)], clean(gs) in [clean(x) for x in c]
            r[f"{who}_v1"], r[f"{who}_v3"] = [norm(x) for x in c[:1]] == [norm(gs)], norm(gs) in [norm(x) for x in c]
        out.append(r)
    return out


def summ(rs, k="read"):
    if not rs: return None
    i, o = np.array([r[f"ios_{k}"] for r in rs], float), np.array([r[f"ours_{k}"] for r in rs], float)
    b, c = int(((i == 1) & (o == 0)).sum()), int(((i == 0) & (o == 1)).sum())
    return {"n": len(rs), "ios": int(i.sum()), "ours": int(o.sum()), "ios_only": b, "ours_only": c, "p": round(mcnemar(b, c), 5),
            "diff": round(float((i - o).mean()), 4), "ci": boot(i - o, np.array([r["set"] for r in rs]))}


def cer(rs):
    return {w: round(sum(r[f"{w}_edit"] for r in rs) / sum(r["n"] for r in rs), 4) for w in ("ios", "ours")}


def line(name, rs):
    s = summ(rs)
    if not s: return
    t, c = {k: summ(rs, k) for k in ("s1", "v1", "s3", "v3")}, cer(rs)
    print(f"{name}｜{s['n']} 文｜読み iOS {s['ios']}・一体型 {s['ours']}｜片方だけ {s['ios_only']}・{s['ours_only']}｜p={s['p']}｜差 {s['diff']:+.1%}［{s['ci'][0]:+.1%}, {s['ci'][1]:+.1%}］｜誤り率 {c['ios']:.1%}・{c['ours']:.1%}"
          f"｜文（そのまま）{t['s1']['ios']}・{t['s1']['ours']}（そろえて）{t['v1']['ios']}・{t['v1']['ours']}（3 位まで、そろえて）{t['v3']['ios']}・{t['v3']['ours']}")


def groups(rs) -> dict:
    P = [r for r in rs if r["set"] in A + B]; g = lambda f: [r for r in P if f(r)]  # noqa: E731
    return {"合わせて（A＋B）": P, "A：m2": g(lambda r: r["set"] in A), "B：c1＋e0＋s40": g(lambda r: r["set"] in B), "c1（一筆）": g(lambda r: r["set"] == "c1"),
            "e0（一筆、自作の文）": g(lambda r: r["set"] == "e0"), "s40（文節ごと）": g(lambda r: r["set"] == "s40"), "参考 m1（学習にある文）": [r for r in rs if r["set"] == "m1"],
            "切れた線を除く": g(lambda r: not r["bad"]), "同じコーパスの文": g(lambda r: r["set"] != "e0"), "学習によく似た文がある": g(lambda r: r["near"] <= .3), "よく似た文がない": g(lambda r: r["near"] > .3),
            "同じキーが続く所あり": g(lambda r: r["dup"]), "同じキーが続く所なし": g(lambda r: not r["dup"]), "左の外に出る線を除く": g(lambda r: not r["out"])}


def main():
    a = sys.argv; items = data.load(); rs = rows(items, load(a[1]), load(a[2]))
    G = groups(rs)
    for k, v in G.items(): line(k, v)
    print("欄に漢字が混ざった文", sum(r["mixed"] for r in rs), "うち辞書で一致にした文", sum(r["ios_read"] and not r["ios_strict"] for r in rs))
    if "--out" in a:
        Path(a[a.index("--out") + 1]).write_text(json.dumps({"groups": {k: {m: summ(v, m) for m in ("read", "s1", "v1", "s3", "v3")} | {"cer": cer(v)} for k, v in G.items() if v}, "rows": rs}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
