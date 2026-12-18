"""確かめの集計：2 回の揺れ、上下のずれ、回ごとに抜いた向き、変換の損。 python confirm.py"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import data, score
R = Path(__file__).resolve().parent / "results"; items = data.load(); ours = score.load(R / "ours.jsonl"); out = {}
def valid(p):
    L = [json.loads(l) for l in open(p, encoding="utf-8")]; return {"記録": len(L), "無効": dict(Counter(r["problem"] for r in L if r["problem"])), "遅れの最大": max(r["late_ms"] or 0 for r in L)}
r1, r2 = score.load(R / "ios_run1.jsonl"), score.load(R / "ios_run2.jsonl")
for n in ("run1", "run2", "shift"): print(n, valid(R / f"ios_{n}.jsonl"))
a, b = ({x["id"]: x for x in score.rows(items, r, ours)} for r in (r1, r2)); ids = [i for i in a if i in b]
same = sum(a[i]["ios_r"] == b[i]["ios_r"] for i in ids); c = Counter((a[i]["ios_read"], b[i]["ios_read"]) for i in ids)
print(f"2 回の揺れ：{len(ids)} 文のうち読みが同じ {same}、合った文 1 回目 {sum(a[i]['ios_read'] for i in ids)}・2 回目 {sum(b[i]['ios_read'] for i in ids)}、片方だけ {c[(True, False)]}・{c[(False, True)]}")
print("2 回目での比較"); [score.line("  " + k, v) for k, v in list(score.groups(list(b.values())).items())[:7]]
P = [x for x in a.values()]; best = sum(a[i]["ios_read"] or b[i]["ios_read"] for i in ids); print("2 回のどちらかで合えば正解とする甘い数え方：iOS", best, "/ 一体型", sum(a[i]["ours_read"] for i in ids))
sh = score.load(R / "ios_shift.jsonl")
for dy in (-5, 5):
    x = score.rows([i for i in items if i["set"] == "m2"], {k.split("@")[0]: v for k, v in sh.items() if k.endswith(f"@{dy:+d}")}, ours); print(f"m2 を縦に {dy:+d} pt：iOS {sum(r['ios_read'] for r in x)}/{len(x)}、誤り率 {score.cer(x)['ios']:.1%}")
ses = {}
for i in items:
    ses[i["id"]] = i["set"]
for f in data.PILOTS["e0"]:
    for r in json.loads((data.WEB / f).read_text())["attempts"]: ses[f"e0:{r['sentence_id']}"] = "e0-" + f[-9:-5]
for s in sorted(set(ses[i] for i in a)):
    g = [x for k, x in a.items() if ses[k] != s]; t = score.summ(g); print(f"{s} を抜く：{t['n']} 文 iOS {t['ios']}・一体型 {t['ours']} p={t['p']}")
if (R / "ios_loss.jsonl").exists():
    import loss_lines
    L = score.load(R / "ios_loss.jsonl"); print("loss", valid(R / "ios_loss.jsonl")); ok = {}
    for it in loss_lines.items():
        if it["id"] in L:
            g, t = score.kata(it["reading"]), L[it["id"]]["text"]; k = score.kata(t); ok[it["id"]] = (k == g or (bool(score.re.search(r"[^ァ-ヺーA-Za-z]", k)) and score.mixed_ok(t, g)), score.edit(k, g), len(g))
    for form in ("one", "chunk", ""):
        K = [k[:-2] for k in ok if k.endswith("_a") and k[:-2] + "_b" in ok and f"_{form}" in k]
        A, B = (np.array([ok[k + s][0] for k in K], float) for s in ("_a", "_b"))
        if len(K): print(f"変換の損 {form or '合わせて'}：{len(K)} 文、直接 {int(A.sum())}・変換 {int(B.sum())}、差 {(A-B).mean():+.1%} {score.boot(A-B, np.array([k[5:8] for k in K]))}、片方だけ {int(((A==1)&(B==0)).sum())}・{int(((A==0)&(B==1)).sum())}、誤り率 {sum(ok[k+'_a'][1] for k in K)/sum(ok[k+'_a'][2] for k in K):.1%}・{sum(ok[k+'_b'][1] for k in K)/sum(ok[k+'_b'][2] for k in K):.1%}")
