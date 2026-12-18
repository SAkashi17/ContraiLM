"""報告用の表と、追加の確かめ（読むだけ）。rows から直接計算する。eval_onestroke.py は import しない。"""
from __future__ import annotations

import os
import collections
import json
import math
import re
from fractions import Fraction
from pathlib import Path

from scipy import stats

SRC = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
LOG = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/os1_all.out")
OUT = Path(__file__).resolve().parent
ROLE_FILES = [("A", "os1_eval_A.json"), ("B0", "os1_eval_B0.json"), ("Bllm", "os1_eval_Bllm_s1.json"),
              ("ctrl", "os1_eval_ctrl_s1.json"), ("Bboth", "os1_eval_Bboth_s1.json"), ("ctlnew", "os1_eval_ctlnew_s1.json")]
ROLES = [r for r, _ in ROLE_FILES]
CONDS = ["chunk", "one", "lift1", "lift2", "lift1r", "cut1", "onep"]
Z = 1.959963984540054
runs = {r: json.loads((SRC / f).read_text(encoding="utf-8")) for r, f in ROLE_FILES}

T: dict = {}
for role in ROLES:
    for r in runs[role]["rows"]:
        T.setdefault((role, r["set"], r["cond"], r["alpha_kind"], float(r["alpha"])), {})[r["idx"]] = r


def rows_of(role, s, cond, alpha=None):
    mains = [k for k in T if k[:4] == (role, s, cond, "main")]
    if not mains:
        return None, None
    a0 = mains[0][4]
    if alpha is None or a0 == alpha:
        return T[mains[0]], a0
    for k in T:
        if k[:3] == (role, s, cond) and k[3] != "main" and k[4] == alpha:
            return T[k], alpha
    return None, None


def cell(rows):
    n = len(rows)
    k = sum(r["pred_r"] == r["gold_r"] for r in rows.values())
    sf = sum(r["pred_s"] == r["gold_s"] for r in rows.values())
    e = sum(r["edit"] for r in rows.values())
    g = sum(len(r["gold_r"]) for r in rows.values())
    return n, k, sf, e, g


def p2(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(min(Fraction(1), 2 * Fraction(sum(math.comb(n, i) for i in range(min(b, c) + 1)), 2 ** n)))


def bc(base, new, keep=None):
    ids = sorted(set(base) & set(new))
    if keep:
        ids = [i for i in ids if keep(base[i])]
    b = sum((new[i]["pred_r"] == new[i]["gold_r"]) and not (base[i]["pred_r"] == base[i]["gold_r"]) for i in ids)
    c = sum((base[i]["pred_r"] == base[i]["gold_r"]) and not (new[i]["pred_r"] == new[i]["gold_r"]) for i in ids)
    return len(ids), b, c


out_lines = []
P = out_lines.append

# ------------------------------------------------------------ 表 1：6 条件 × 入力の形 × 組
P("### 表 1　読みの一致・文の一致・文字誤り率（合計）。モデルごとに決めた α での値（rows から出し直し）")
P("")
P("| モデル | 組 | 入力の形 | α | 読みの一致（正解数／文の数） | 文の一致（正解数／文の数） | 文字誤り率（合計） | 共通の α=0.5 での読みの一致 | 同・文の一致 | 同・文字誤り率（合計） |")
P("|---|---|---|---|---|---|---|---|---|---|")
for role in ROLES:
    for s in ("m1", "m2"):
        for cond in CONDS:
            rows, a = rows_of(role, s, cond)
            if rows is None:
                P(f"| {role} | {s} | {cond} | — | 測っていない | — | — | — | — | — |")
                continue
            n, k, sf, e, g = cell(rows)
            r5, a5 = rows_of(role, s, cond, 0.5)
            if r5 is None:
                ca = ["測っていない", "—", "—"]
            else:
                n5, k5, s5, e5, g5 = cell(r5)
                tag = "（主の値と同じ）" if a == 0.5 else ""
                ca = [f"{k5}/{n5}（{100 * k5 / n5:.1f}%）{tag}", f"{s5}/{n5}（{100 * s5 / n5:.1f}%）", f"{e5 / g5:.3f}"]
            P(f"| {role} | {s} | {cond} | {a} | {k}/{n}（{100 * k / n:.1f}%） | {sf}/{n}（{100 * sf / n:.1f}%） | {e / g:.3f} | {ca[0]} | {ca[1]} | {ca[2]} |")
P("")

# ------------------------------------------------------------ 表 2：読みの一致だけを横に並べた形
P("### 表 2　読みの一致（正解数／200 文）を横に並べた形。かっこの中は共通の α=0.5 での正解数（主の α が 0.5 でない所だけ）")
P("")
P("| モデル（α chunk／one） | m1 chunk | m1 one | m1 lift1 | m1 lift2 | m1 lift1r | m1 cut1 | m1 onep | m2 chunk | m2 one |")
P("|---|---|---|---|---|---|---|---|---|---|")
for role in ROLES:
    cells = []
    for s, cond in [("m1", c) for c in CONDS] + [("m2", "chunk"), ("m2", "one")]:
        rows, a = rows_of(role, s, cond)
        n, k, sf, e, g = cell(rows)
        txt = f"{k}（{100 * k / n:.1f}%）"
        r5, a5 = rows_of(role, s, cond, 0.5)
        if r5 is not None and a != 0.5:
            txt += f"［α=0.5: {cell(r5)[1]}］"
        cells.append(txt)
    al = runs[role]["alpha"]
    P(f"| {role}（{al['chunk']['chosen']}／{al['one']['chosen']}） | " + " | ".join(cells) + " |")
P("")

# ------------------------------------------------------------ 表 3：主な比較（出し直し）
R = json.loads((OUT / "recomputed.json").read_text(encoding="utf-8"))
M = R["main"]
P("### 表 3　主な比較 8 つ（出し直した値。compare の JSON／MD とすべて一致）")
P("")
P("| 番号 | 新 対 基準 | 入力・文 | 正解数（基準 → 新） | +a／−b | McNemar の正確検定の p（両側） | 差（ポイント）と 95% 区間 | Holm（H1・H2・H3・H5 の 4 つ）の p | 6〜24 かなの文 | 共通の α=0.5（参考） |")
P("|---|---|---|---|---|---|---|---|---|---|")
plan = json.loads((SRC / "os1_plan.json").read_text(encoding="utf-8"))


def ptxt(p):
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}"


def dci(v):
    if v["diff_lo"] is None:
        return f"{100 * v['diff']:+.1f}（区間なし）"
    return f"{100 * v['diff']:+.1f}［{100 * v['diff_lo']:+.1f}, {100 * v['diff_hi']:+.1f}］"


for c in plan["comparisons"]:
    me = M[c["id"]]
    v, w = me["by_scope"]["all"], me["by_scope"]["kana6_24"]
    if c["id"] == "H3":
        P(f"| H3 | 新しい読み取り部 対 今の読み取り部 | one・m1（200 文） | 綴りの文字誤り率（合計）{v['cer_base']:.4f} → {v['cer_new']:.4f} | 下がった文 {v['cer_lower']}／上がった文 {v['cer_higher']}／同じ {v['same']} | 符号検定 {ptxt(v['p'])} | — | {ptxt(me['p_holm'])} | 下がった {w['cer_lower']}／上がった {w['cer_higher']}（{w['n']} 文、p={ptxt(w['p'])}） | — |")
        continue
    ca = me.get("common_alpha")
    P(f"| {c['id']} | {c['new']} 対 {c['base']} | {c['cond']}・{'+'.join(c['sets'])}（{v['n']} 文） | {v['k_base']} → {v['k_new']} | +{v['only_new']}／−{v['only_base']} | {ptxt(v['p'])} | {dci(v)} | "
      + (ptxt(me["p_holm"]) if "p_holm" in me else "（Holm に入れない）") + f" | +{w['only_new']}／−{w['only_base']}（{w['n']} 文、p={ptxt(w['p'])}、差 {dci(w)}） | "
      + (f"{ca['k_base']} → {ca['k_new']}、+{ca['only_new']}／−{ca['only_base']}（{'+'.join(ca['sets'])} {ca['n']} 文、p={ptxt(ca['p'])}、差 {dci(ca)}）" if ca else "—") + " |")
P("")
P("### 表 4　H4（文節ごとが落ちない）の判定。幅は 読みの一致 −5.0 ポイント、文字誤り率 +0.010")
P("")
P("| 番号 | 新 対 基準 | 文 | +a／−b | 差（ポイント）と 95% 区間 | 判定（読みの一致） | 文字誤り率（合計）の差と区間 | 判定（文字誤り率） |")
P("|---|---|---|---|---|---|---|---|")
for c in plan["comparisons"]:
    if c["test"] != "margin":
        continue
    me = M[c["id"]]
    v = me["by_scope"]["all"]
    P(f"| {c['id']} | {c['new']} 対 {c['base']} | m1+m2（{v['n']} 文） | +{v['only_new']}／−{v['only_base']} | {dci(v)} | {me['verdict']} | {v['cer_diff']:+.4f}［{v['cer_diff_lo']:+.4f}, {v['cer_diff_hi']:+.4f}］ | {me['verdict_cer']} |")
    for s in c["sets"]:
        x = me["by_set"][s]["all"]
        P(f"|  |  | {s}（{x['n']} 文） | +{x['only_new']}／−{x['only_base']} | {dci(x)} | {me['by_set'][s]['verdict']} | {x['cer_diff']:+.4f}［{x['cer_diff_lo']:+.4f}, {x['cer_diff_hi']:+.4f}］ | （判定しない） |")
    w = me["by_scope"]["kana6_24"]
    P(f"|  |  | 6〜24 かな（{w['n']} 文） | +{w['only_new']}／−{w['only_base']} | {dci(w)} | {me['verdict_kana6_24']} | {w['cer_diff']:+.4f}［{w['cer_diff_lo']:+.4f}, {w['cer_diff_hi']:+.4f}］ | （判定しない） |")
    ca = me["common_alpha"]
    P(f"|  |  | 共通の α=0.5（{'+'.join(ca['sets'])} {ca['n']} 文。参考） | +{ca['only_new']}／−{ca['only_base']} | {dci(ca)} | （判定しない） | {ca['cer_diff']:+.4f}［{ca['cer_diff_lo']:+.4f}, {ca['cer_diff_hi']:+.4f}］ | （判定しない） |")
P("")

# ------------------------------------------------------------ 表 5：指定のモデルどうし・条件どうし
P("### 表 5　モデルどうし（指定のもの。出し直した値。すべて「事後」の比較で、補正なしの p）")
P("")
P("| 新 対 基準 | 組 | 入力の形 | 正解数（基準 → 新） | +a／−b | p | 差（ポイント）と 95% 区間 | 共通の α=0.5 |")
P("|---|---|---|---|---|---|---|---|")
want = [("B0", "A", s, c) for s, cs in (("m1", ["chunk", "one", "lift1", "lift2"]), ("m2", ["chunk", "one"])) for c in cs]
want += [("Bboth", "B0", "m1", "one"), ("Bboth", "B0", "m2", "one"), ("Bboth", "Bllm", "m1", "one"), ("Bboth", "Bllm", "m2", "one"),
         ("ctlnew", "ctrl", "m1", "one"), ("ctlnew", "ctrl", "m2", "one"), ("Bboth", "A", "m2", "one"), ("Bllm", "ctrl", "m2", "one"), ("Bboth", "ctlnew", "m2", "one")]
for key in want:
    blk = R["models"][" | ".join(key)]
    v = blk["all"]
    ca = blk.get("common_alpha")
    P(f"| {key[0]} 対 {key[1]} | {key[2]} | {key[3]} | {v['k_base']} → {v['k_new']} | +{v['only_new']}／−{v['only_base']} | {ptxt(v['p'])} | {dci(v)} | "
      + (f"{ca['k_base']} → {ca['k_new']}、+{ca['only_new']}／−{ca['only_base']}（p={ptxt(ca['p'])}）" if ca else "値なし") + " |")
P("")
P("### 表 6　条件どうし：同じモデルの中の one 対 chunk（出し直した値）")
P("")
P("| モデル | 組 | 正解数（chunk → one） | +a／−b | p | 差（ポイント）と 95% 区間 |")
P("|---|---|---|---|---|---|")
for role in ROLES:
    for s in ("m1", "m2"):
        v = R["conds"][f"{role} | {s} | one | chunk"]["all"]
        P(f"| {role} | {s} | {v['k_base']} → {v['k_new']} | +{v['only_new']}／−{v['only_base']} | {ptxt(v['p'])} | {dci(v)} |")
P("")
P("### 表 7　α の決め方（alpha の 100 文での正解数。太字が選ばれた α）")
P("")
P("| モデル | モード | α=0.0 | 0.1 | 0.2 | 0.3 | 0.5 | 1.0 | 選ばれた α | 読みの一致が同点だった候補 |")
P("|---|---|---|---|---|---|---|---|---|---|")
for a in R["alpha"]:
    cells = [(f"**{a['read_k'][k]}**" if float(k) == a["chosen"] else str(a["read_k"][k])) for k in ("0.0", "0.1", "0.2", "0.3", "0.5", "1.0")]
    tied = "なし" if len(a["tied_on_read"]) == 1 else "、".join(str(x) for x in a["tied_on_read"]) + "（文字誤り率の平均が低い方）"
    P(f"| {a['role']} | {a['mode']} | " + " | ".join(cells) + f" | {a['chosen']} | {tied} |")
P("")
(OUT / "tables.md").write_text("\n".join(out_lines), encoding="utf-8")
print("\n".join(out_lines))

# ------------------------------------------------------------ 追加の確かめ
print("\n=== scipy の binomtest での p（3 つ目の実装）")
for cid, me in M.items():
    v = me["by_scope"]["all"]
    if cid == "H3":
        b, c = v["cer_lower"], v["cer_higher"]
    else:
        b, c = v["only_new"], v["only_base"]
    ps = stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue if b + c else 1.0
    print(f"  {cid}: b={b} c={c} 自分 {v['p']:.6g} scipy {ps:.6g} 差 {abs(ps - v['p']):.2e}")

print("\n=== α の感度：m1 の主の α と共通の α=0.5 の正解数（同じモデルの中）")
for role in ROLES:
    for cond in ("chunk", "one", "lift1", "lift2"):
        rm, am = rows_of(role, "m1", cond)
        r5, a5 = rows_of(role, "m1", cond, 0.5)
        if am == 0.5:
            continue
        n, b, c = bc(rm, r5)
        print(f"  {role} m1 {cond}: α={am} {cell(rm)[1]} → α=0.5 {cell(r5)[1]}  （α=0.5 だけ正解 +{b}／主の α だけ正解 −{c}、p={p2(b, c):.4g}）")

print("\n=== H5（Bboth 対 ctlnew、one、m1）を長さの帯で分ける")
base, _ = rows_of("ctlnew", "m1", "one")
new, _ = rows_of("Bboth", "m1", "one")


def band(r):
    i = r["info"]
    return i["band"] if i["band"] != "other" else ("<=5" if i["n_kana"] <= 5 else ">=25")


for bname in ("<=5", "6-10", "11-16", "17-24", ">=25"):
    n, b, c = bc(base, new, lambda r, bname=bname: band(r) == bname)
    print(f"  {bname}: {n} 文 +{b}／−{c}")
for nm, (bs, nw) in {"H1 Bboth 対 A": ("A", "Bboth"), "H2 Bllm 対 ctrl": ("ctrl", "Bllm")}.items():
    base2, _ = rows_of(bs, "m1", "one")
    new2, _ = rows_of(nw, "m1", "one")
    print("  " + nm + ": " + "、".join(f"{bname} {bc(base2, new2, lambda r, bname=bname: band(r) == bname)}" for bname in ("<=5", "6-10", "11-16", "17-24", ">=25")))

print("\n=== 復号しなかった文（ctx_over）・上限超え（over_cap）・暴走の数")
for role in ROLES:
    cnt = collections.Counter()
    for k, rows in T.items():
        if k[0] != role or k[3] != "main":
            continue
        for r in rows.values():
            cnt[(k[1], k[2], "ctx_over")] += bool(r["ctx_over"])
            cnt[(k[1], k[2], "not_decoded")] += (not r["decoded"])
            cnt[(k[1], k[2], "over_cap")] += bool(r["over_cap"])
            cnt[(k[1], k[2], "runaway")] += bool(r["runaway"])
    print("  ", role, {f"{a}/{b}/{c}": v for (a, b, c), v in cnt.items() if v})

print("\n=== H4 の区間の出し方を変えたときの下の端（読みの一致。幅 −5.0）")


def wald(b, c, n, cc=False):
    d = (b - c) / n
    se = math.sqrt(b + c - (b - c) ** 2 / n) / n
    h = Z * se + (1 / n if cc else 0)
    return d - h, d + h


def agresti_min(b, c, n):
    b2, c2, n2 = b + 0.5, c + 0.5, n + 2
    d = (b2 - c2) / n2
    se = math.sqrt(b2 + c2 - (b2 - c2) ** 2 / n2) / n2
    return d - Z * se, d + Z * se


for c in plan["comparisons"]:
    if c["test"] != "margin":
        continue
    me = M[c["id"]]
    for label, v in [("合計", me["by_scope"]["all"])] + [(s, me["by_set"][s]["all"]) for s in c["sets"]]:
        b, cc_, n = v["only_new"], v["only_base"], v["n"]
        w0, w1, w2 = wald(b, cc_, n), wald(b, cc_, n, True), agresti_min(b, cc_, n)
        print(f"  {c['id']} {label}: +{b}／−{cc_} n={n}  Wald {100 * w0[0]:+.2f}  連続補正つき {100 * w1[0]:+.2f}  Agresti–Min {100 * w2[0]:+.2f}  上の端 {100 * w0[1]:+.2f}")

print("\n=== ログ（os1_all.out）の値と、rows から出した値")
pat = re.compile(r"\] (m1|m2) (\w+)\s+α=([\d.]+): 読みの一致 ([\d.]+)%（(\d+)/(\d+)） 文の一致 ([\d.]+)% 文字誤り率（合計）([\d.]+)")
pat_also = re.compile(r"\] (m1|m2) (\w+)\s+共通の α=([\d.]+): 読みの一致 ([\d.]+)%")
log_main, log_also = [], []
for line in LOG.read_text(encoding="utf-8", errors="replace").split("\n"):
    m = pat.search(line)
    if m:
        log_main.append(m.groups())
    m = pat_also.search(line)
    if m:
        log_also.append(m.groups())
print("  ログの主の行:", len(log_main), " 共通の α の行:", len(log_also))
exp = []
for role in ROLES:
    for s in ("m1", "m2"):
        for cond in CONDS:
            rows, a = rows_of(role, s, cond)
            if rows is None:
                continue
            n, k, sf, e, g = cell(rows)
            exp.append((role, s, cond, a, k, n, sf, e / g))
bad = 0
if len(exp) != len(log_main):
    print("  !! 行の数が違う", len(exp), len(log_main))
for (role, s, cond, a, k, n, sf, cer), lg in zip(exp, log_main):
    ok = (lg[0] == s and lg[1] == cond and float(lg[2]) == a and int(lg[4]) == k and int(lg[5]) == n and lg[3] == f"{100 * k / n:.1f}" and lg[6] == f"{100 * sf / n:.1f}" and lg[7] == f"{cer:.3f}")
    if not ok:
        bad += 1
        print("  !! ログと違う:", role, s, cond, a, k, n, sf, cer, lg)
print("  ログと合わない行:", bad)

print("\n=== 各結果の .md の表の値と、rows から出した値")
bad_md = 0
n_md = 0
for role, fn in ROLE_FILES:
    text = (SRC / fn.replace(".json", ".md")).read_text(encoding="utf-8").split("\n")
    cur = None
    for line in text:
        m = re.match(r"## 組 (\w+)（", line)
        if m:
            cur = m.group(1)
            continue
        if line.startswith("## "):
            cur = None
        if cur and line.startswith("| ") and line.split("|")[1].strip() in CONDS:
            cells = [x.strip() for x in line.strip().strip("|").split("|")]
            cond = cells[0]
            if not re.match(r"^[\d.]+$", cells[1]):
                continue
            rows, a = rows_of(role, cur, cond)
            n, k, sf, e, g = cell(rows)
            n_md += 1
            want_read = f"{100 * k / n:.1f}%（{k}/{n}）"
            ok = float(cells[1]) == a and int(cells[2]) == n and cells[3].startswith(want_read) and cells[4] == f"{100 * sf / n:.1f}%" and cells[6] == f"{e / g:.3f}"
            if not ok:
                bad_md += 1
                print("  !! .md と違う:", role, cur, cond, cells[:7], (a, n, k, sf, e / g))
print("  比べた行:", n_md, " 合わない行:", bad_md)
