"""os1_compare_exp1.md の表の数字を、自分で出し直した値（recomputed.json）から作った文字列と 1 ますずつ比べる（読むだけ）。"""
from __future__ import annotations

import os
import collections
import json
from pathlib import Path

SRC = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
OUT = Path(__file__).resolve().parent
R = json.loads((OUT / "recomputed.json").read_text(encoding="utf-8"))
plan = json.loads((SRC / "os1_plan.json").read_text(encoding="utf-8"))
md = (SRC / "os1_compare_exp1.md").read_text(encoding="utf-8").split("\n")

# ---- 表を取り出す（見出しごと）
sections: dict = collections.OrderedDict()
cur = None
for line in md:
    if line.startswith("## "):
        cur = line[3:].strip()
        sections[cur] = []
    elif cur and line.startswith("|") and not set(line.replace("|", "").strip()) <= set("-"):
        sections[cur].append([c.strip() for c in line.strip().strip("|").split("|")])


def pct(v):
    return f"{100 * v:.1f}%"


def pm(v):
    if not v or not v.get("n"):
        return "—"
    return f"+{v['only_new']}／−{v['only_base']}（p={v['p']:.4f}）"


def dtext(v):
    if not v or not v.get("n"):
        return "—"
    if v.get("diff_lo") is None:
        return f"{100 * v['diff']:+.1f}（区間なし：入れ替わる文が 10 未満）"
    return f"{100 * v['diff']:+.1f}［{100 * v['diff_lo']:+.1f}, {100 * v['diff_hi']:+.1f}］"


def ctext(v):
    if not v or not v.get("n"):
        return "—"
    return f"{v['cer_diff']:+.3f}［{v['cer_diff_lo']:+.3f}, {v['cer_diff_hi']:+.3f}］、下がった {v['cer_lower']}／上がった {v['cer_higher']}（p={v['cer_sign_p']:.3f}）"


bad, n_cells = [], 0


def eq(where, got, want):
    global n_cells
    n_cells += 1
    if got != want:
        bad.append(f"{where}: MD「{got}」／出し直し「{want}」")


names = list(sections)
sec_list, sec_main, sec_h4, sec_models, sec_conds = names[0], names[1], names[2], names[3], names[4]

# ---- 結果の一覧（α）
runs = {r: json.loads((SRC / f).read_text(encoding="utf-8")) for r, f in
        [("A", "os1_eval_A.json"), ("B0", "os1_eval_B0.json"), ("Bllm", "os1_eval_Bllm_s1.json"), ("ctrl", "os1_eval_ctrl_s1.json"),
         ("Bboth", "os1_eval_Bboth_s1.json"), ("ctlnew", "os1_eval_ctlnew_s1.json")]}
for row in sections[sec_list][1:]:
    r = runs[row[0]]
    eq(f"一覧 {row[0]} 重み", row[2], r["ckpt"]["sha256"][:12])
    eq(f"一覧 {row[0]} 読み取り部", row[3].replace("（差し替え）", ""), r["encoder"]["sha256"][:12])
    eq(f"一覧 {row[0]} α", row[4], f"{r['alpha']['chunk']['chosen']}／{r['alpha']['one']['chosen']}")

# ---- 主な比較（H1・H2・H3・H5）
M = R["main"]
rows = sections[sec_main][1:]
ids = [c["id"] for c in plan["comparisons"] if c["test"] != "margin"]
eq("主な比較の行の数", len(rows), len(ids))
for row, cid in zip(rows, ids):
    me = M[cid]
    v, w = me["by_scope"]["all"], me["by_scope"]["kana6_24"]
    eq(f"{cid} 番号", row[0], cid)
    if cid == "H3":
        eq(f"{cid} 値", row[4], f"綴りの文字誤り率 {v['cer_base']:.4f} → {v['cer_new']:.4f}。下がった文 {v['cer_lower']}／上がった文 {v['cer_higher']}（p={v['p']:.4f}、{v['n']} 文）")
        eq(f"{cid} Holm", row[6], f"{me['p_holm']:.4f}")
        eq(f"{cid} 6〜24", row[7], f"下がった {w['cer_lower']}／上がった {w['cer_higher']}（p={w['p']:.4f}、{w['n']} 文）")
        continue
    eq(f"{cid} 値", row[4], f"{pct(v['read_base'])} → {pct(v['read_new'])}。{pm(v)}、{v['n']} 文")
    eq(f"{cid} 差", row[5], dtext(v))
    eq(f"{cid} Holm", row[6], f"{me['p_holm']:.4f}")
    eq(f"{cid} 6〜24", row[7], f"{pm(w)}、{w['n']} 文")
    ca = me.get("common_alpha")
    eq(f"{cid} 共通の α", row[8], f"{pm(ca)}、{ca['n']} 文（α={ca['alpha']}、{'+'.join(ca['sets'])}）" if ca else "—")
    eq(f"{cid} 扱い", row[9], "主な比較")

# ---- H4
rows = sections[sec_h4][1:]
want_rows = []
for c in plan["comparisons"]:
    if c["test"] != "margin":
        continue
    me = M[c["id"]]
    v = me["by_scope"]["all"]
    want_rows.append([c["id"], f"{c['new']} 対 {c['base']}", "+".join(c["sets"]) + "（合計）", f"{pm(v)}、{v['n']} 文", dtext(v),
                      "**" + me["verdict"] + "**" + ("（幅の中。ただし差の区間は 0 より下）" if me["also_below_zero"] else ""),
                      ctext(v) + f"　判定 {me['verdict_cer']}", "主な比較"])
    for s in c["sets"]:
        x = me["by_set"][s]["all"]
        want_rows.append(["", "", s, f"{pm(x)}、{x['n']} 文", dtext(x), me["by_set"][s]["verdict"], ctext(x), ""])
    w = me["by_scope"]["kana6_24"]
    want_rows.append(["", "", "6〜24 かなの文（合計）", f"{pm(w)}、{w['n']} 文", dtext(w), me["verdict_kana6_24"], ctext(w), ""])
    ca = me.get("common_alpha")
    if ca:
        want_rows.append(["", "", f"共通の α={ca['alpha']}（{'+'.join(ca['sets'])}。参考）", f"{pm(ca)}、{ca['n']} 文", dtext(ca), "—", ctext(ca), ""])
eq("H4 の行の数", len(rows), len(want_rows))
for i, (row, want) in enumerate(zip(rows, want_rows)):
    for j in range(8):
        eq(f"H4 の表 {i + 1} 行目 {j + 1} 列", row[j], want[j])

# ---- モデルどうし
rows = sections[sec_models][1:]
keys = list(R["models"])
eq("モデルどうしの行の数", len(rows), len(keys))
for row, key in zip(rows, keys):
    new, base, s, cond = key.split(" | ")
    blk = R["models"][key]
    v, w, x = blk["all"], blk["kana6_24"], blk["no_near_train"]
    ca = blk.get("common_alpha")
    want = [f"{new} 対 {base}", s, cond, str(v["n"]), f"{pct(v['read_base'])} → {pct(v['read_new'])}", pm(v), dtext(v), ctext(v),
            pm(w) + f"（{w['n']} 文）", pm(x) + f"（{x['n']} 文）", f"{pm(ca)}（α=0.5）" if ca else "—",
            ("主な比較" if blk["plan_ids"] else "事後") + (f"（{'・'.join(blk['plan_ids'])}）" if blk["plan_ids"] else "")]
    for j in range(12):
        eq(f"モデルどうし {key} {j + 1} 列", row[j], want[j])

# ---- 条件どうし
rows = sections[sec_conds][1:]
keys = list(R["conds"])
eq("条件どうしの行の数", len(rows), len(keys))
for row, key in zip(rows, keys):
    role, s, new_c, base_c = key.split(" | ")
    blk = R["conds"][key]
    v = blk["all"]
    ext = "、".join(f"{k}: {pm(x)}（{x['n']} 文）" for k, x in blk.items() if k not in ("all", "kana6_24", "no_near_train"))
    want = [role, s, f"{new_c} 対 {base_c}", str(v["n"]), f"{pct(v['read_base'])} → {pct(v['read_new'])}", pm(v), dtext(v), pm(blk["kana6_24"]), pm(blk["no_near_train"]),
            ext or "—", "—"]
    for j in range(11):
        eq(f"条件どうし {key} {j + 1} 列", row[j], want[j])

print("MD の表:", {k: len(v) - 1 for k, v in sections.items()})
print("比べたますの数:", n_cells, " 合わないます:", len(bad))
for b in bad[:60]:
    print("  !!", b)
(OUT / "check_md_result.json").write_text(json.dumps({"n_cells": n_cells, "bad": bad}, ensure_ascii=False, indent=1), encoding="utf-8")
