"""一筆入力の実験 1：最後の比較（os1_compare_exp1）を、別の実装で一から計算し直す（読むだけ）。

eval_onestroke.py の関数は import しない・呼ばない。6 つの os1_eval_*.json の rows と os1_enceval_m1.json から直接計算する。
出力は、このスクリプトのあるフォルダの下だけ。
"""
from __future__ import annotations

import os
import collections
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

SRC = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
OUT = Path(__file__).resolve().parent
ROLE_FILES = [("A", "os1_eval_A.json"), ("B0", "os1_eval_B0.json"), ("Bllm", "os1_eval_Bllm_s1.json"),
              ("ctrl", "os1_eval_ctrl_s1.json"), ("Bboth", "os1_eval_Bboth_s1.json"), ("ctlnew", "os1_eval_ctlnew_s1.json")]
ROLES = [r for r, _ in ROLE_FILES]
Z = 1.959963984540054
EXPECT_IDX = {"m1": list(range(0, 200)), "m2": list(range(400, 600))}
ALL_CONDS = ["chunk", "one", "lift1", "lift2", "lift1r", "cut1", "onep"]

problems: list = []      # 合わなかったもの
notes: list = []         # 確かめた事実
tally = collections.Counter()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def lev(a: str, b: str) -> int:
    """編集距離（自分の実装。行列をそのまま持つ形）。"""
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
    return d[la][lb]


def binom_two_sided(b: int, c: int) -> float:
    """McNemar の正確検定・符号検定（両側）。X ~ Bin(b+c, 1/2)。p = min(1, 2·P(X ≤ min(b,c)))。有理数で厳密に計算する。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2 ** n)
    return float(min(Fraction(1), 2 * tail))


def paired_ci(b: int, c: int, n: int):
    """対応のある割合の差（新 − 基準）と 95% 区間（Wald）。b+c < 10 なら区間なし。"""
    d = (b - c) / n
    if b + c < 10:
        return d, None, None
    se = math.sqrt(max((b + c) - (b - c) ** 2 / n, 0.0)) / n
    return d, d - Z * se, d + Z * se


def boot_same(eb, en, g, reps=10000, seed=20261213):
    """文を単位にしたブートストラップ（同じ種・同じ引き方）。値を再現するための写し。"""
    eb, en, g = np.asarray(eb, float), np.asarray(en, float), np.asarray(g, float)
    n = len(g)
    rng = np.random.default_rng(seed)
    vals = []
    step = max(1, 2_000_000 // max(n, 1))
    done = 0
    while done < reps:
        m = min(step, reps - done)
        ix = rng.integers(n, size=(m, n))
        vals.append((en[ix].sum(axis=1) - eb[ix].sum(axis=1)) / np.maximum(g[ix].sum(axis=1), 1.0))
        done += m
    v = np.concatenate(vals)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def boot_alt(eb, en, g, reps=20000, seed=777):
    """別の種・別の引き方のブートストラップ（区間が種に強くよらないことを見る）。"""
    eb, en, g = np.asarray(eb, float), np.asarray(en, float), np.asarray(g, float)
    n = len(g)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(float)   # 文ごとの重み（何回引かれたか）
    v = (w @ (en - eb)) / np.maximum(w @ g, 1.0)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def holm_adjust(pv: dict) -> dict:
    """Holm の補正（step-down）。"""
    names = sorted(pv, key=lambda k: pv[k])
    m = len(names)
    out, prev = {}, 0.0
    for rank, k in enumerate(names, start=1):
        val = min(1.0, (m - rank + 1) * pv[k])
        prev = max(prev, val)
        out[k] = prev
    return out


def h4_rule(lo, hi, margin):
    if lo is None or hi is None:
        return "区間なし"
    if lo > margin:
        return "落ちていない"
    if hi < 0:
        return "落ちた"
    return "どちらとも言えない"


def h4_cer_rule(lo, hi, margin):
    if lo is None:
        return "区間なし"
    if hi < margin:
        return "落ちていない"
    if lo > 0:
        return "落ちた"
    return "どちらとも言えない"


# ------------------------------------------------------------------ 読み込みと、文ごとの値の出し直し

runs = {role: jload(SRC / fn) for role, fn in ROLE_FILES}
plan = jload(SRC / "os1_plan.json")
cmpj = jload(SRC / "os1_compare_exp1.json")
encm1 = jload(SRC / "os1_enceval_m1.json")
choice = jload(SRC / "os1_enc_choice.json")
cmp_md = (SRC / "os1_compare_exp1.md").read_text(encoding="utf-8")

# 文ごとの記録を (役, 組, 条件, α の種類, α) → {idx: 自分で出し直した値} にする
table: dict = {}
row_flag_mismatch = collections.Counter()
n_rows_total = 0
for role in ROLES:
    for r in runs[role]["rows"]:
        n_rows_total += 1
        key = (role, r["set"], r["cond"], r["alpha_kind"], float(r["alpha"]))
        d = table.setdefault(key, {})
        if r["idx"] in d:
            problems.append(f"同じ文が 2 回ある: {key} idx={r['idx']}")
        my_edit = lev(r["pred_r"], r["gold_r"])
        mine = {"idx": r["idx"], "read": r["pred_r"] == r["gold_r"], "surf": r["pred_s"] == r["gold_s"], "edit": my_edit, "n_gold": len(r["gold_r"]),
                "fp": r["fp"], "gold_r": r["gold_r"], "gold_s": r["gold_s"], "info": r["info"], "max_frames": r["max_frames"], "frames": r["frames"],
                "ctx_over": r["ctx_over"], "over_cap": r["over_cap"], "decoded": r["decoded"], "n_lift": r["n_lift"], "enc": r.get("enc"),
                "read3": r["read3"], "surf3": r["surf3"], "runaway": r["runaway"]}
        for f, stored in (("read", r["read"]), ("surf", r["surf"]), ("edit", r["edit"]), ("n_gold", r["n_gold"])):
            if mine[f] != stored:
                row_flag_mismatch[f] += 1
        if abs(r["cer"] - my_edit / max(len(r["gold_r"]), 1)) > 1e-12:
            row_flag_mismatch["cer"] += 1
        d[r["idx"]] = mine
notes.append(f"文ごとの記録は 6 結果で合計 {n_rows_total} 行。pred_r／gold_r などの文字列から read・surf・edit・n_gold・cer を出し直して、記録の値と比べた。"
             f"食い違い: {dict(row_flag_mismatch) or 'なし'}")
if row_flag_mismatch:
    problems.append(f"文ごとの記録の read／surf／edit が、文字列から出し直した値と違う: {dict(row_flag_mismatch)}")


def main_alpha(role, set_, cond):
    ks = [k for k in table if k[:3] == (role, set_, cond) and k[3] == "main"]
    if len(ks) != 1:
        return None
    return ks[0][4]


def get_rows(role, set_, cond, alpha=None):
    """alpha=None なら主の値。alpha を指定したら、その α で測った値（主の α がそれなら主の値。なければ also の行）。"""
    a_main = main_alpha(role, set_, cond)
    if a_main is None:
        return None
    if alpha is None or a_main == float(alpha):
        return table[(role, set_, cond, "main", a_main)]
    for k in table:
        if k[:3] == (role, set_, cond) and k[3] != "main" and k[4] == float(alpha):
            return table[k]
    return None


# ------------------------------------------------------------------ 1. 対になっているか

pair_report = []
for set_, want in EXPECT_IDX.items():
    conds_here = sorted({k[2] for k in table if k[1] == set_ and k[3] == "main"}, key=ALL_CONDS.index)
    for cond in conds_here:
        ref = None
        ok_idx = ok_fp = ok_gold = ok_info = ok_frames = True
        for role in ROLES:
            rows = get_rows(role, set_, cond)
            if rows is None:
                problems.append(f"{role} に {set_}/{cond} の主の行がない（または α が 2 通りある）")
                ok_idx = False
                continue
            if sorted(rows) != want:
                ok_idx = False
                problems.append(f"{role} {set_}/{cond}: 文の番号が期待と違う（{len(rows)} 文）")
            if ref is None:
                ref = rows
                continue
            for i in want:
                if i not in rows or i not in ref:
                    continue
                if rows[i]["fp"] != ref[i]["fp"]:
                    ok_fp = False
                if rows[i]["gold_r"] != ref[i]["gold_r"] or rows[i]["gold_s"] != ref[i]["gold_s"]:
                    ok_gold = False
                if rows[i]["info"] != ref[i]["info"]:
                    ok_info = False
                if rows[i]["frames"] != ref[i]["frames"]:
                    ok_frames = False
        pair_report.append((set_, cond, len(want), ok_idx, ok_fp, ok_gold, ok_info, ok_frames))
        if not (ok_idx and ok_fp and ok_gold and ok_info and ok_frames):
            problems.append(f"対の検査で不一致: {set_}/{cond} idx={ok_idx} fp={ok_fp} gold={ok_gold} info={ok_info} frames={ok_frames}")
# also の行の指紋が、主の行と同じか
also_fp_bad = 0
also_groups = 0
for k, rows in table.items():
    if k[3] == "main":
        continue
    also_groups += 1
    mainrows = get_rows(k[0], k[1], k[2])
    if sorted(rows) != sorted(mainrows):
        problems.append(f"also の行の文の番号が主と違う: {k}")
    for i, r in rows.items():
        if r["fp"] != mainrows[i]["fp"] or r["gold_r"] != mainrows[i]["gold_r"]:
            also_fp_bad += 1
if also_fp_bad:
    problems.append(f"also の行で、指紋か正解が主の行と違う: {also_fp_bad} 行")
# 条件どうしで、同じ文の gold が同じか（chunk と one など）
gold_cross_bad = 0
for role in ROLES:
    for set_ in EXPECT_IDX:
        base = get_rows(role, set_, "chunk")
        for cond in ALL_CONDS[1:]:
            rows = get_rows(role, set_, cond)
            if rows is None:
                continue
            gold_cross_bad += sum(rows[i]["gold_r"] != base[i]["gold_r"] or rows[i]["gold_s"] != base[i]["gold_s"] for i in rows)
if gold_cross_bad:
    problems.append(f"条件の間で、同じ文の正解が違う: {gold_cross_bad}")
# 文の重なり（m1・m2・alpha）
m1s, m2s, alphas_idx = set(EXPECT_IDX["m1"]), set(EXPECT_IDX["m2"]), set(range(700, 800))
notes.append(f"m1∩m2={len(m1s & m2s)}、m1∩alpha(700〜799)={len(m1s & alphas_idx)}、m2∩alpha={len(m2s & alphas_idx)}（alpha の文の番号は結果の JSON に書かれていない。"
             f"コードの決まり＝SPLITS['alpha']='700:800' の後ろから n_alpha=100 文＝700〜799）")
# gold の重なり（別の番号で同じ文がないか）
gold_by_idx = {}
for set_ in EXPECT_IDX:
    for i, r in get_rows("A", set_, "chunk").items():
        gold_by_idx[i] = (r["gold_r"], r["gold_s"])
dups = collections.Counter(gold_by_idx.values())
n_dup_sent = sum(v for v in dups.values() if v > 1)
dup_m1m2 = sum(1 for g, v in dups.items() if v > 1 and {("m1" if i < 200 else "m2") for i, gg in gold_by_idx.items() if gg == g} == {"m1", "m2"})
notes.append(f"m1・m2 の 400 文のうち、正解（読み＋表記）が同じ文が別の番号にある文の数: {n_dup_sent}（m1 と m2 にまたがる組: {dup_m1m2}）")
# 読み取り部だけの評価（enceval m1）と、結果の行の指紋・enc の値
old_sha = plan["inputs"]["enc_rw"]["sha256"]
new_sha = choice["chosen_sha256"]
enc_by_sha = {e["sha256"]: e for e in encm1["encoders"]}
enc_tab = {}
for sha, e in enc_by_sha.items():
    for r in e["rows"]:
        enc_tab.setdefault((sha, r["set"], r["cond"]), {})[r["idx"]] = r
fp_enc_bad = 0
enc_val_diff = collections.Counter()
for role in ROLES:
    sha = runs[role]["encoder"]["sha256"]
    for cond in ("chunk", "one", "lift1", "lift2"):
        rows = get_rows(role, "m1", cond)
        erows = enc_tab.get((sha, "m1", cond))
        if erows is None:
            problems.append(f"enceval_m1 に {role} の読み取り部（{sha[:12]}）の m1/{cond} がない")
            continue
        for i, r in rows.items():
            if erows[i]["fp"] != r["fp"]:
                fp_enc_bad += 1
            if (erows[i]["enc"]["edit"], erows[i]["enc"]["n_keys"]) != (r["enc"]["edit"], r["enc"]["n_keys"]):
                enc_val_diff[(role, cond)] += 1
if fp_enc_bad:
    problems.append(f"enceval_m1 の指紋が、評価の結果の指紋と違う: {fp_enc_bad}")
notes.append(f"enceval_m1（読み取り部だけ）と 6 結果の m1 の chunk/one/lift1/lift2 の指紋の違い: {fp_enc_bad}。"
             f"同じ読み取り部の enc の値（edit, n_keys）が違う文の数: {dict(enc_val_diff) or 'なし'}")

# ------------------------------------------------------------------ 2. summary の出し直し

def cell_of(rows: dict) -> dict:
    n = len(rows)
    k = sum(r["read"] for r in rows.values())
    s = sum(r["surf"] for r in rows.values())
    e = sum(r["edit"] for r in rows.values())
    g = sum(r["n_gold"] for r in rows.values())
    return {"n": n, "read_k": k, "read": k / n, "surf_k": s, "surf": s / n, "cer_micro": e / max(g, 1), "edit": e, "gold": g,
            "cer_macro": sum(r["edit"] / max(r["n_gold"], 1) for r in rows.values()) / n}


def feq(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


summary_checked = 0
my_cells = {}
for role in ROLES:
    res = runs[role]
    for set_, conds in res["summary"].items():
        for cond, agg in conds.items():
            rows = get_rows(role, set_, cond)
            mine = cell_of(rows)
            my_cells[(role, set_, cond, "main")] = dict(mine, alpha=main_alpha(role, set_, cond))
            st = agg["all"]
            for f in ("n", "read_k", "surf_k"):
                summary_checked += 1
                if st[f] != mine[f]:
                    problems.append(f"summary の値が違う: {role} {set_}/{cond} {f}: 記録 {st[f]}、出し直し {mine[f]}")
            for f in ("read", "surf", "cer_micro", "cer_macro"):
                summary_checked += 1
                if not feq(st[f], mine[f]):
                    problems.append(f"summary の値が違う: {role} {set_}/{cond} {f}: 記録 {st[f]}、出し直し {mine[f]}")
            # 分けたます（6〜24 かな、near_train）も数だけ確かめる
            for split, fn in (("kana6_24", lambda r: "yes" if r["info"]["kana6_24"] else "no"), ("near_train", lambda r: "yes" if r["info"].get("near_train") else "no")):
                for label, c in agg["by"][split].items():
                    sub = {i: r for i, r in rows.items() if fn(r) == label}
                    m2_ = cell_of(sub)
                    summary_checked += 2
                    if c["n"] != m2_["n"] or c["read_k"] != m2_["read_k"]:
                        problems.append(f"summary の分けたますが違う: {role} {set_}/{cond} {split}={label}: 記録 {c['n']}/{c['read_k']}、出し直し {m2_['n']}/{m2_['read_k']}")
    aa = res.get("also_alpha")
    if aa:
        for cond, c in aa["conds"].items():
            rows = get_rows(role, aa["set"], cond, aa["alpha"])
            if rows is None:
                problems.append(f"also_alpha: {role} {cond} の α={aa['alpha']} の行がない")
                continue
            mine = cell_of(rows)
            my_cells[(role, aa["set"], cond, "also")] = dict(mine, alpha=aa["alpha"], same=(c == "same"))
            if c == "same":
                if main_alpha(role, aa["set"], cond) != aa["alpha"]:
                    problems.append(f"also_alpha: {role} {cond} が same なのに、主の α が {main_alpha(role, aa['set'], cond)}")
                continue
            for f in ("n", "read_k", "surf_k"):
                summary_checked += 1
                if c[f] != mine[f]:
                    problems.append(f"also_alpha の値が違う: {role} {cond} {f}: 記録 {c[f]}、出し直し {mine[f]}")
            for f in ("read", "surf", "cer_micro", "cer_macro"):
                summary_checked += 1
                if not feq(c[f], mine[f]):
                    problems.append(f"also_alpha の値が違う: {role} {cond} {f}: 記録 {c[f]}、出し直し {mine[f]}")
notes.append(f"summary・also_alpha の値を rows から出し直して比べた項目数: {summary_checked}")

# ------------------------------------------------------------------ 3. 対応のある比較（自分の実装）

KEEPS = {
    "all": None,
    "kana6_24": lambda b, n: bool(b["info"]["kana6_24"]),
    "no_near_train": lambda b, n: not b["info"].get("near_train"),
    "no_romaji_mismatch": lambda b, n: not b["info"]["romaji_mismatch"],
    "max_stroke<=256": lambda b, n: n["max_frames"] <= 256,
    "max_stroke>256": lambda b, n: n["max_frames"] > 256,
}
boot_alt_gap = []      # (何, 自分の別の種の区間, 記録の区間)


def paired_stats(base: dict, new: dict, keep=None, with_boot=True) -> dict:
    ids_b, ids_n = set(base), set(new)
    common = sorted(ids_b & ids_n)
    if keep is not None:
        common = [i for i in common if keep(base[i], new[i])]
    n = len(common)
    out = {"n": n, "n_only_base": len(ids_b - ids_n), "n_only_new": len(ids_n - ids_b), "diff_traj": sum(base[i]["fp"] != new[i]["fp"] for i in common)}
    if n == 0:
        return out
    b = sum(new[i]["read"] and not base[i]["read"] for i in common)      # 新だけ正解
    c = sum(base[i]["read"] and not new[i]["read"] for i in common)      # 基準だけ正解
    kb, kn = sum(base[i]["read"] for i in common), sum(new[i]["read"] for i in common)
    d, lo, hi = paired_ci(b, c, n)
    sb = sum(new[i]["surf"] and not base[i]["surf"] for i in common)
    sc = sum(base[i]["surf"] and not new[i]["surf"] for i in common)
    eb, en = [base[i]["edit"] for i in common], [new[i]["edit"] for i in common]
    g = [base[i]["n_gold"] for i in common]
    if any(base[i]["n_gold"] != new[i]["n_gold"] for i in common):
        problems.append("対の中で n_gold が違う文がある")
    lower = sum(Fraction(new[i]["edit"], max(new[i]["n_gold"], 1)) < Fraction(base[i]["edit"], max(base[i]["n_gold"], 1)) for i in common)
    higher = sum(Fraction(new[i]["edit"], max(new[i]["n_gold"], 1)) > Fraction(base[i]["edit"], max(base[i]["n_gold"], 1)) for i in common)
    G = max(sum(g), 1)
    out.update({"read_base": kb / n, "read_new": kn / n, "k_base": kb, "k_new": kn, "only_new": b, "only_base": c, "p": binom_two_sided(b, c),
                "diff": d, "diff_lo": lo, "diff_hi": hi, "surf_only_new": sb, "surf_only_base": sc, "surf_p": binom_two_sided(sb, sc),
                "cer_base": sum(eb) / G, "cer_new": sum(en) / G, "cer_diff": (sum(en) - sum(eb)) / G,
                "cer_lower": lower, "cer_higher": higher, "cer_sign_p": binom_two_sided(lower, higher)})
    if kn - kb != b - c:
        problems.append("内部の検算: 正解数の差と b−c が合わない")
    if with_boot:
        out["cer_diff_lo"], out["cer_diff_hi"] = boot_same(eb, en, g)
        out["_alt"] = boot_alt(eb, en, g)
    return out


def merged(role, sets, cond, alpha=None):
    out = {}
    for s in sets:
        part = get_rows(role, s, cond, alpha)
        if part is None:
            return None
        out.update(part)
    return out


CMP_FIELDS_INT = ("n", "n_only_base", "n_only_new", "diff_traj", "only_new", "only_base", "surf_only_new", "surf_only_base", "cer_lower", "cer_higher")
CMP_FIELDS_FLOAT = ("read_base", "read_new", "p", "diff", "diff_lo", "diff_hi", "surf_p", "cer_base", "cer_new", "cer_diff", "cer_sign_p")
CMP_FIELDS_BOOT = ("cer_diff_lo", "cer_diff_hi")
round_only: list = []


def check_block(where: str, theirs: dict, mine: dict):
    """compare の JSON の 1 ます（theirs）と、自分の値（mine）を 1 項目ずつ比べる。"""
    for f in CMP_FIELDS_INT:
        if f not in theirs and f not in mine:
            continue
        tally["項目"] += 1
        if theirs.get(f) != mine.get(f):
            problems.append(f"{where} {f}: 記録 {theirs.get(f)}、出し直し {mine.get(f)}")
        else:
            tally["一致"] += 1
    for f in CMP_FIELDS_FLOAT + CMP_FIELDS_BOOT:
        if f not in theirs and f not in mine:
            continue
        tally["項目"] += 1
        t, m = theirs.get(f), mine.get(f)
        if t is None or m is None:
            if t is None and m is None:
                tally["一致"] += 1
            else:
                problems.append(f"{where} {f}: 記録 {t}、出し直し {m}")
            continue
        if abs(t - m) <= 1e-12 * max(1.0, abs(t), abs(m)) or (abs(t) < 1e-3 and abs(t - m) <= 1e-9 * abs(t)):
            tally["一致"] += 1
        elif abs(t - m) <= 1e-9:
            tally["丸めの差"] += 1
            round_only.append(f"{where} {f}: 記録 {t!r}、出し直し {m!r}")
        else:
            problems.append(f"{where} {f}: 記録 {t!r}、出し直し {m!r}")
    if "_alt" in mine and theirs.get("cer_diff_lo") is not None:
        boot_alt_gap.append((where, mine["_alt"], (theirs["cer_diff_lo"], theirs["cer_diff_hi"])))


# ---- 主な比較
margin = plan["margin"]
scope = plan["scope"]
my_main = {}
theirs_main = {e["id"]: e for e in cmpj["main"]}
if [c["id"] for c in plan["comparisons"]] != [e["id"] for e in cmpj["main"]]:
    problems.append("主な比較の並びが plan と違う")
ALSO_A = 0.5
for c in plan["comparisons"]:
    cid = c["id"]
    th = theirs_main[cid]
    me = {"id": cid}
    if c.get("source") == "enc_runs":           # H3
        ro, rn = enc_tab[(old_sha, c["sets"][0], c["cond"])], enc_tab[(new_sha, c["sets"][0], c["cond"])]
        me["by_scope"] = {}
        for sc_name, keep in (("all", None), ("kana6_24", lambda r: bool(r["info"]["kana6_24"])), ("no_near_train", lambda r: not r["info"].get("near_train"))):
            common = sorted(set(ro) & set(rn))
            if keep:
                common = [i for i in common if keep(ro[i])]
            if any(ro[i]["fp"] != rn[i]["fp"] for i in common):
                problems.append("H3: 指紋が違う文がある")
            fo = [Fraction(ro[i]["enc"]["edit"], max(ro[i]["enc"]["n_keys"], 1)) for i in common]
            fn = [Fraction(rn[i]["enc"]["edit"], max(rn[i]["enc"]["n_keys"], 1)) for i in common]
            lower, higher = sum(x < y for x, y in zip(fn, fo)), sum(x > y for x, y in zip(fn, fo))
            same = sum(x == y for x, y in zip(fn, fo))
            blk = {"n": len(common), "cer_base": sum(ro[i]["enc"]["edit"] for i in common) / max(sum(ro[i]["enc"]["n_keys"] for i in common), 1),
                   "cer_new": sum(rn[i]["enc"]["edit"] for i in common) / max(sum(rn[i]["enc"]["n_keys"] for i in common), 1),
                   "cer_lower": lower, "cer_higher": higher, "same": same, "p": binom_two_sided(lower, higher)}
            me["by_scope"][sc_name] = blk
            t = th["by_scope"][sc_name]
            for f in ("n", "cer_lower", "cer_higher"):
                tally["項目"] += 1
                if t[f] != blk[f]:
                    problems.append(f"H3 {sc_name} {f}: 記録 {t[f]}、出し直し {blk[f]}")
                else:
                    tally["一致"] += 1
            for f in ("cer_base", "cer_new", "p"):
                tally["項目"] += 1
                if abs(t[f] - blk[f]) <= 1e-12 * max(1.0, abs(t[f])) or (abs(t[f]) < 1e-3 and abs(t[f] - blk[f]) <= 1e-9 * abs(t[f])):
                    tally["一致"] += 1
                else:
                    problems.append(f"H3 {sc_name} {f}: 記録 {t[f]!r}、出し直し {blk[f]!r}")
        me["p"] = me["by_scope"][scope]["p"]
        my_main[cid] = me
        continue
    base, new = merged(c["base"], c["sets"], c["cond"]), merged(c["new"], c["sets"], c["cond"])
    me["by_scope"] = {k: paired_stats(base, new, KEEPS[k]) for k in ("all", "kana6_24", "no_near_train")}
    for k in me["by_scope"]:
        check_block(f"主な比較 {cid} {k}", th["by_scope"][k], me["by_scope"][k])
    me["p"] = me["by_scope"][scope]["p"]
    # 共通の α
    used, cb, cn = [], {}, {}
    for s in c["sets"]:
        b2, n2 = get_rows(c["base"], s, c["cond"], ALSO_A), get_rows(c["new"], s, c["cond"], ALSO_A)
        if b2 and n2:
            cb.update(b2)
            cn.update(n2)
            used.append(s)
    if used:
        me["common_alpha"] = dict(paired_stats(cb, cn, None), sets=used, alpha=ALSO_A)
        if "common_alpha" not in th:
            problems.append(f"主な比較 {cid}: 共通の α の値が記録にない（自分は {used} で出せた）")
        else:
            check_block(f"主な比較 {cid} 共通の α", th["common_alpha"], me["common_alpha"])
            tally["項目"] += 2
            if th["common_alpha"]["sets"] != used:
                problems.append(f"主な比較 {cid} 共通の α の組: 記録 {th['common_alpha']['sets']}、出し直し {used}")
            else:
                tally["一致"] += 1
            if float(th["common_alpha"]["alpha"]) != ALSO_A:
                problems.append(f"主な比較 {cid} 共通の α の値が {th['common_alpha']['alpha']}")
            else:
                tally["一致"] += 1
    elif "common_alpha" in th:
        problems.append(f"主な比較 {cid}: 記録には共通の α の値があるが、自分は出せない")
    if c["test"] == "margin":
        v = me["by_scope"][scope]
        me["verdict"] = h4_rule(v["diff_lo"], v["diff_hi"], margin["read"])
        me["also_below_zero"] = bool(me["verdict"] == "落ちていない" and v["diff_hi"] is not None and v["diff_hi"] < 0)
        me["verdict_cer"] = h4_cer_rule(v.get("cer_diff_lo"), v.get("cer_diff_hi"), margin["cer"])
        me["verdict_kana6_24"] = h4_rule(me["by_scope"]["kana6_24"]["diff_lo"], me["by_scope"]["kana6_24"]["diff_hi"], margin["read"])
        me["by_set"] = {}
        for s in c["sets"]:
            bs, ns = get_rows(c["base"], s, c["cond"]), get_rows(c["new"], s, c["cond"])
            blk = {k: paired_stats(bs, ns, KEEPS[k]) for k in ("all", "kana6_24", "no_near_train")}
            blk["verdict"] = h4_rule(blk[scope]["diff_lo"], blk[scope]["diff_hi"], margin["read"])
            me["by_set"][s] = blk
            for k in ("all", "kana6_24", "no_near_train"):
                check_block(f"主な比較 {cid} {s} {k}", th["by_set"][s][k], blk[k])
            tally["項目"] += 1
            if th["by_set"][s]["verdict"] != blk["verdict"]:
                problems.append(f"主な比較 {cid} {s} の判定: 記録 {th['by_set'][s]['verdict']}、出し直し {blk['verdict']}")
            else:
                tally["一致"] += 1
        for f in ("verdict", "also_below_zero", "verdict_cer"):
            tally["項目"] += 1
            if th[f] != me[f]:
                problems.append(f"主な比較 {cid} {f}: 記録 {th[f]}、出し直し {me[f]}")
            else:
                tally["一致"] += 1
    my_main[cid] = me

# Holm：plan で holm が真のものだけ（H1・H2・H3・H5）
holm_ids = [c["id"] for c in plan["comparisons"] if c.get("holm")]
holm_in = {i: my_main[i]["p"] for i in holm_ids}
adj = holm_adjust(holm_in)
for i in holm_ids:
    my_main[i]["p_holm"] = adj[i]
    tally["項目"] += 2
    t = theirs_main[i]
    if abs(t["p"] - my_main[i]["p"]) <= 1e-9 * max(abs(t["p"]), 1e-300):
        tally["一致"] += 1
    else:
        problems.append(f"主な比較 {i} p: 記録 {t['p']!r}、出し直し {my_main[i]['p']!r}")
    if abs(t["p_holm"] - adj[i]) <= 1e-9 * max(abs(t["p_holm"]), 1e-300):
        tally["一致"] += 1
    else:
        problems.append(f"主な比較 {i} Holm の p: 記録 {t['p_holm']!r}、出し直し {adj[i]!r}")
for e in cmpj["main"]:
    if not e.get("holm") and "p_holm" in e:
        problems.append(f"{e['id']}: Holm に入らないはずの比較に p_holm がある")
# 参考：8 つ全部を Holm に入れた場合（H4 の p は chunk の McNemar の p）
holm8 = holm_adjust({i: my_main[i]["p"] for i in my_main})

# ---- モデルどうし
plan_rows = [c for c in plan["comparisons"] if c.get("source") != "enc_runs"]
plan_dir = {}
for c in plan_rows:
    plan_dir.setdefault(frozenset((c["new"], c["base"])), (c["new"], c["base"]))
my_models = {}
expected_keys = []
for i, first in enumerate(ROLES):
    for second in ROLES[i + 1:]:
        nname, bname = plan_dir.get(frozenset((first, second)), (second, first))
        for s in ("m1", "m2"):
            for cond in ALL_CONDS:
                base, new = get_rows(bname, s, cond), get_rows(nname, s, cond)
                if not base or not new:
                    continue
                key = (nname, bname, s, cond)
                expected_keys.append(key)
                blk = {k: paired_stats(base, new, KEEPS[k]) for k in ("all", "kana6_24", "no_near_train")}
                b2, n2 = get_rows(bname, s, cond, ALSO_A), get_rows(nname, s, cond, ALSO_A)
                if b2 and n2:
                    blk["common_alpha"] = paired_stats(b2, n2, None)
                blk["plan_ids"] = [c["id"] for c in plan_rows if (c["new"], c["base"], c["cond"]) == (nname, bname, cond) and s in c["sets"]]
                my_models[key] = blk
their_models = {(e["new"], e["base"], e["set"], e["cond"]): e for e in cmpj["models"]}
if len(their_models) != len(cmpj["models"]):
    problems.append("モデルどうしの表に、同じ組が 2 回ある")
if [tuple(k) for k in their_models] != expected_keys:
    problems.append(f"モデルどうしの表の行の並び・向きが、出し直しと違う（記録 {len(their_models)} 行、出し直し {len(expected_keys)} 行）")
for key, blk in my_models.items():
    th = their_models.get(key)
    if th is None:
        problems.append(f"モデルどうし {key}: 記録にない")
        continue
    for k in ("all", "kana6_24", "no_near_train"):
        check_block(f"モデルどうし {key[0]} 対 {key[1]} {key[2]} {key[3]} {k}", th["by_scope"][k], blk[k])
    if ("common_alpha" in blk) != ("common_alpha" in th):
        problems.append(f"モデルどうし {key}: 共通の α の有無が違う（記録 {'common_alpha' in th}、出し直し {'common_alpha' in blk}）")
    elif "common_alpha" in blk:
        check_block(f"モデルどうし {key[0]} 対 {key[1]} {key[2]} {key[3]} 共通の α", th["common_alpha"], blk["common_alpha"])
    tally["項目"] += 2
    if th["plan_ids"] != blk["plan_ids"]:
        problems.append(f"モデルどうし {key}: plan_ids 記録 {th['plan_ids']}、出し直し {blk['plan_ids']}")
    else:
        tally["一致"] += 1
    want_status = "主な比較" if blk["plan_ids"] else "事後"
    if th["status"] != want_status:
        problems.append(f"モデルどうし {key}: 扱い 記録 {th['status']}、出し直し {want_status}")
    else:
        tally["一致"] += 1

# ---- 条件どうし
my_conds = {}
cond_keys = []
for role in ROLES:
    for s in ("m1", "m2"):
        for new_c, base_c in [tuple(p) for p in plan["cond_pairs"]]:
            base, new = get_rows(role, s, base_c), get_rows(role, s, new_c)
            if not base or not new:
                continue
            scopes = ["all", "kana6_24", "no_near_train"]
            if (new_c, base_c) == ("one", "chunk"):
                scopes.append("no_romaji_mismatch")
            if new_c in ("lift1", "lift2", "lift1r", "cut1"):
                scopes += ["max_stroke<=256", "max_stroke>256"]
            key = (role, s, new_c, base_c)
            cond_keys.append(key)
            my_conds[key] = {k: paired_stats(base, new, KEEPS[k]) for k in scopes}
their_conds = {(e["run"], e["set"], e["new"], e["base"]): e for e in cmpj["conds"]}
if [tuple(k) for k in their_conds] != cond_keys:
    problems.append(f"条件どうしの表の行の並びが、出し直しと違う（記録 {len(their_conds)} 行、出し直し {len(cond_keys)} 行）")
for key, blk in my_conds.items():
    th = their_conds.get(key)
    if th is None:
        problems.append(f"条件どうし {key}: 記録にない")
        continue
    if set(th["by_scope"]) != set(blk):
        problems.append(f"条件どうし {key}: 分けた値の種類が違う（記録 {sorted(th['by_scope'])}、出し直し {sorted(blk)}）")
    for k in blk:
        if k in th["by_scope"]:
            check_block(f"条件どうし {key[0]} {key[1]} {key[2]} 対 {key[3]} {k}", th["by_scope"][k], blk[k])

# ------------------------------------------------------------------ 4. α の決まり

alpha_report = []
for role in ROLES:
    a = runs[role]["alpha"]
    for mode in ("chunk", "one"):
        t = a[mode]
        cands = [float(x) for x in plan["eval"]["alphas"]]
        tab = t["table"]
        best = None
        for x in cands:                                     # 読みの一致が最大 → 文字誤り率（文ごとの平均）が最小 → 並びで先
            v = (tab[str(x)]["read"], -tab[str(x)]["cer"])
            if best is None or v > best[0]:
                best = (v, x)
        mine = best[1]
        at_edge = mine == max(cands)
        top_read = max(tab[str(x)]["read"] for x in cands)
        tied = [x for x in cands if tab[str(x)]["read"] == top_read]
        ok = (mine == float(t["chosen"])) and (bool(t["extended"]) == at_edge) and (set(tab) == {str(x) for x in (cands + ([float(y) for y in plan["eval"]["alpha_extend"]] if at_edge else []))})
        k_all = [round(tab[str(x)]["read"] * tab[str(x)]["n"]) for x in cands]
        alpha_report.append({"role": role, "mode": mode, "chosen": t["chosen"], "mine": mine, "ok": ok, "tied_on_read": tied, "n": tab[str(cands[0])]["n"],
                             "read_k": dict(zip([str(x) for x in cands], k_all)), "cer": {str(x): tab[str(x)]["cer"] for x in cands}, "edge": t["edge"], "extended": t["extended"]})
        if not ok:
            problems.append(f"α の決まり: {role} {mode}: 記録 {t['chosen']}、規則どおりだと {mine}（extended={t['extended']}）")
        if any(tab[str(x)]["n"] != 100 for x in cands) or a.get("n") != 100:
            problems.append(f"α を決めた文の数が 100 でない: {role} {mode}")
    # 主の行の α が、決めた α と同じか（chunk は chunk の α、ほかは one の α）
    for k in table:
        if k[0] == role and k[3] == "main":
            want = a["chunk"]["chosen"] if k[2] == "chunk" else a["one"]["chosen"]
            if k[4] != float(want):
                problems.append(f"主の行の α が、決めた α と違う: {k}（決めた α {want}）")
# compare の JSON の runs の α
for role in ROLES:
    for mode in ("chunk", "one"):
        if cmpj["runs"][role]["alpha"][mode] != runs[role]["alpha"][mode]["chosen"]:
            problems.append(f"compare の runs の α が結果と違う: {role} {mode}")

# ------------------------------------------------------------------ 書き出し

def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not callable(v)}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


res_out = {"pair_report": pair_report, "notes": notes, "problems": problems, "tally": dict(tally), "round_only": round_only,
           "main": clean(my_main), "holm4": adj, "holm8_reference": holm8,
           "models": {" | ".join(k): clean(v) for k, v in my_models.items()}, "conds": {" | ".join(k): clean(v) for k, v in my_conds.items()},
           "alpha": alpha_report, "cells": {" | ".join(k): v for k, v in my_cells.items()},
           "boot_alt_max_gap": max((max(abs(a[0] - t[0]), abs(a[1] - t[1])) for _, a, t in boot_alt_gap), default=None), "n_boot_blocks": len(boot_alt_gap)}
(OUT / "recomputed.json").write_text(json.dumps(res_out, ensure_ascii=False, indent=1), encoding="utf-8")

print("=== 対の検査（組, 条件, 文の数, 番号, 指紋, 正解, info, フレーム）")
for r in pair_report:
    print("  ", r)
print("also の行の組の数:", also_groups, "指紋の違い:", also_fp_bad)
print("=== 確かめた事実")
for n in notes:
    print("  -", n)
print("=== 突き合わせ:", dict(tally))
print("=== 丸めの差:", len(round_only))
for r in round_only[:20]:
    print("  ", r)
print("=== 合わなかったもの:", len(problems))
for p in problems:
    print("  !!", p)
print("=== ブートストラップ：別の種（777、20000 回、多項分布）での区間と記録の区間の差の最大:", res_out["boot_alt_max_gap"], "（比べた区間の数", len(boot_alt_gap), "）")
worst = sorted(boot_alt_gap, key=lambda x: -max(abs(x[1][0] - x[2][0]), abs(x[1][1] - x[2][1])))[:3]
for w in worst:
    print("   ", w)
print("=== 主な比較（出し直し）")
for cid, me in my_main.items():
    v = me["by_scope"]["all"]
    if cid == "H3":
        print(f"  {cid}: n={v['n']} cer {v['cer_base']:.4f}→{v['cer_new']:.4f} 下がった {v['cer_lower']}／上がった {v['cer_higher']}／同じ {v['same']} p={v['p']:.3e} holm={me['p_holm']:.3e}"
              f" ｜6〜24: {me['by_scope']['kana6_24']['cer_lower']}／{me['by_scope']['kana6_24']['cer_higher']} n={me['by_scope']['kana6_24']['n']} p={me['by_scope']['kana6_24']['p']:.3e}")
        continue
    lo, hi = v["diff_lo"], v["diff_hi"]
    print(f"  {cid}: n={v['n']} {v['k_base']}→{v['k_new']} +{v['only_new']}／−{v['only_base']} p={v['p']:.6g} 差 {100 * v['diff']:+.2f}［{100 * lo:+.2f}, {100 * hi:+.2f}］"
          + (f" holm={me['p_holm']:.6g}" if "p_holm" in me else "") + (f" 判定 {me['verdict']}／cer {me['verdict_cer']}／6〜24 {me['verdict_kana6_24']}" if "verdict" in me else "")
          + f" ｜cer差 {v['cer_diff']:+.4f}［{v['cer_diff_lo']:+.4f}, {v['cer_diff_hi']:+.4f}］")
    w = me["by_scope"]["kana6_24"]
    print(f"        6〜24 かな: n={w['n']} +{w['only_new']}／−{w['only_base']} p={w['p']:.6g} 差 {100 * w['diff']:+.2f}" + (f"［{100 * w['diff_lo']:+.2f}, {100 * w['diff_hi']:+.2f}］" if w["diff_lo"] is not None else ""))
    if "by_set" in me:
        for s, blk in me["by_set"].items():
            x = blk["all"]
            print(f"        {s}: n={x['n']} +{x['only_new']}／−{x['only_base']} p={x['p']:.6g} 差 {100 * x['diff']:+.2f}" + (f"［{100 * x['diff_lo']:+.2f}, {100 * x['diff_hi']:+.2f}］" if x["diff_lo"] is not None else "（区間なし）") + f" 判定 {blk['verdict']}")
    if "common_alpha" in me:
        x = me["common_alpha"]
        print(f"        共通の α=0.5（{'+'.join(x['sets'])}）: n={x['n']} {x['k_base']}→{x['k_new']} +{x['only_new']}／−{x['only_base']} p={x['p']:.6g} 差 {100 * x['diff']:+.2f}" + (f"［{100 * x['diff_lo']:+.2f}, {100 * x['diff_hi']:+.2f}］" if x["diff_lo"] is not None else "（区間なし）"))
print("  Holm（4 つ）:", {k: f"{v:.6g}" for k, v in adj.items()})
print("  参考：8 つ全部を入れた Holm:", {k: f"{v:.6g}" for k, v in holm8.items()})
print("=== α の決まり")
for a in alpha_report:
    print("  ", a["role"], a["mode"], "記録", a["chosen"], "規則", a["mine"], "OK" if a["ok"] else "NG", "読みの一致が同点の候補", a["tied_on_read"], "正解数", a["read_k"])
