"""誤りの切り分けの診断（言語モデル側）。決め方は results/diag/決め方.md の B。学習はしない。

  python diag_lm.py      → results/diag/lm.json（数だけ）
X（work/check）で本物の開発用 180 文を読んだ候補（lm_std.json：今の候補、lm_r16.json：読みを 16 まで残したもの）を数える。
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "common")]
import kana_romaji as kr
D = HERE / "results/diag"
GOLD = HERE.parents[1] / "nazori-ios/onphone/work/golden_real.json"


def kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def no_q(s): return s.replace("ッ", "")
def no_n(s): return s.replace("ン", "")
def no_v(s):
    r = kr.kana_to_romaji(kr.to_hiragana(s.replace("ー", "")), "hepburn")
    return re.sub(r"([aiueo])\1+", r"\1", r)


def kind(top: str, gold: str) -> str:
    if top == gold: return "正解"
    if no_q(top) == no_q(gold): return "① ッ だけ"
    if no_n(top) == no_n(gold): return "② ン だけ"
    if no_v(top) == no_v(gold): return "③ 長音・母音の重なりだけ"
    if no_v(no_n(no_q(top))) == no_v(no_n(no_q(gold))): return "④ ①〜③の組み合わせ"
    return "⑤ そのほか"


def edit(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[-1]


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else None


def main():
    gold = {g["id"]: kata(g["reading"]) for g in json.load(open(GOLD, encoding="utf-8"))}
    res = {}
    for name in ("lm_std", "lm_r16"):
        R = json.load(open(D / f"{name}.json", encoding="utf-8")); out = {"文": len(R)}
        kinds, ranks, gaps, margin_ok, margin_ng, near = {}, [], [], [], [], {}
        for r in R:
            g = gold[r["id"]]; reads = []
            for (rd, _), p in zip(r["cands"], r["points"]):
                if rd not in [x for x, _ in reads]: reads.append((rd, p))
            top = reads[0][0] if reads else ""
            k = kind(top, g); kinds[k] = kinds.get(k, 0) + 1
            rk = next((i + 1 for i, (rd, _) in enumerate(reads) if rd == g), None); ranks.append(rk)
            m = reads[0][1] - reads[1][1] if len(reads) > 1 else 99.0
            (margin_ok if k == "正解" else margin_ng).append(m)
            if k != "正解":
                if rk: gaps.append(round(reads[0][1] - reads[rk - 1][1], 2))
                e = edit(top, g); b = "1 文字" if e == 1 else "2〜3 文字" if e <= 3 else "4 文字以上"
                near.setdefault(k, {}).setdefault(b, 0); near[k][b] += 1
        out["1 位が正解"] = sum(r == 1 for r in ranks)
        out["2 位"] = sum(r == 2 for r in ranks); out["3 位"] = sum(r == 3 for r in ranks)
        out["4 位以下（候補の中）"] = sum(r is not None and r >= 4 for r in ranks); out["候補の中にない"] = sum(r is None for r in ranks)
        out["外れの型"] = {k: v for k, v in sorted(kinds.items()) if k != "正解"}
        out["外れの型 × 正解の読みとの差"] = near
        out["候補の中にあるのに外れた文：1 位との点の差"] = sorted(gaps)
        out["1 位と 2 位の点の差で、外れを見分ける AUC（差が小さいほど外れ）"] = auc([-x for x in margin_ng], [-x for x in margin_ok])
        for q in (1, 2, 3, 5):
            sel = [x < q for x in margin_ok + margin_ng]; ng = [False] * len(margin_ok) + [True] * len(margin_ng)
            out[f"点の差 {q} 未満の文"] = {"数": int(sum(sel)), "その中の外れ": int(sum(s and n for s, n in zip(sel, ng))), "外れ全体": len(margin_ng)}
        res[name] = out
    (D / "lm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
