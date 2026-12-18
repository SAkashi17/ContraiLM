"""細かい確かめ（読むだけ）。"""
import os
import json, hashlib, collections
from pathlib import Path
SRC = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
OUT = Path(__file__).resolve().parent
ROLE_FILES = [("A", "os1_eval_A.json"), ("B0", "os1_eval_B0.json"), ("Bllm", "os1_eval_Bllm_s1.json"), ("ctrl", "os1_eval_ctrl_s1.json"), ("Bboth", "os1_eval_Bboth_s1.json"), ("ctlnew", "os1_eval_ctlnew_s1.json")]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan = json.loads((SRC / "os1_plan.json").read_text())
cmpj = json.loads((SRC / "os1_compare_exp1.json").read_text())
choice = json.loads((SRC / "os1_enc_choice.json").read_text())
runs = {r: json.loads((SRC / f).read_text()) for r, f in ROLE_FILES}
print("plan sha256 今:", sha(SRC / "os1_plan.json")[:16], " compare の記録:", cmpj["plan"]["sha256"][:16], " 各結果:", {r: v["plan"]["sha256"][:16] for r, v in runs.items()})
print("enc_runs sha256 今:", sha(SRC / "os1_enceval_m1.json")[:16], " 記録:", cmpj["enc_runs"]["sha256"][:16])
print("enc_choice sha256 今:", sha(SRC / "os1_enc_choice.json")[:16], " 記録:", cmpj["enc_choice"]["sha256"][:16])
old, new, fix = plan["inputs"]["enc_rw"]["sha256"], choice["chosen_sha256"], plan["inputs"]["fix"]["sha256"]
for r, v in runs.items():
    want = old if plan["roles"][r]["encoder"] == "old" else new
    print(f"  {r}: 読み取り部 {'OK' if v['encoder']['sha256'] == want else 'NG'}（{plan['roles'][r]['encoder']}） 重み {'fix' if v['ckpt']['sha256'] == fix else v['ckpt']['sha256'][:12]} step={v['ckpt_step']} created={v['created']}"
          f" compare の runs と同じ sha: {cmpj['runs'][r]['ckpt']['sha256'] == v['ckpt']['sha256'] and cmpj['runs'][r]['encoder']['sha256'] == v['encoder']['sha256']}")
print("compare created:", cmpj["created"])
# 文の性質
A = runs["A"]["rows"]
for s in ("m1", "m2"):
    rows = [r for r in A if r["set"] == s and r["cond"] == "chunk"]
    c = collections.Counter()
    for r in rows:
        i = r["info"]
        c["pair"] += bool(i["pair"]); c["kana6_24"] += bool(i["kana6_24"]); c["near_train"] += bool(i.get("near_train")); c["read_in_train"] += bool(i.get("read_in_train"))
        c["romaji_mismatch"] += bool(i["romaji_mismatch"]); c["boundary_overlap"] += bool(i["boundary_overlap"])
        c["band:" + (i["band"] if i["band"] != "other" else ("<=5" if i["n_kana"] <= 5 else ">=25"))] += 1
    print(s, len(rows), dict(sorted(c.items())))
# 条件ごとのなぞりの数、指紋の重なり
for s in ("m1", "m2"):
    for cond in ["chunk", "one", "lift1", "lift2", "lift1r", "cut1", "onep"]:
        rows = [r for r in A if r["set"] == s and r["cond"] == cond and r["alpha_kind"] == "main"]
        if not rows:
            continue
        ns = collections.Counter(r["n_strokes"] for r in rows)
        nl = collections.Counter(r["n_lift"] for r in rows)
        print(f"  {s} {cond}: なぞりの数 {dict(sorted(ns.items()))} n_lift {dict(sorted(nl.items()))} 指紋の種類 {len({r['fp'] for r in rows})} 最長の 1 本>256: {sum(r['max_frames'] > 256 for r in rows)}")
fp_by = collections.defaultdict(set)
for r in A:
    if r["alpha_kind"] == "main":
        fp_by[r["fp"]].add((r["set"], r["cond"], r["idx"]))
shared = {k: v for k, v in fp_by.items() if len(v) > 1}
cc = collections.Counter(tuple(sorted(c for _, c, _ in v)) for v in shared.values())
print("同じ指紋が複数の（組, 条件, 文）にある数:", len(shared), dict(cc))
# 別の種のブートストラップ（H4 の合計）
R = json.loads((OUT / "recomputed.json").read_text())
for cid in ("H4a_Bboth", "H4a_Bllm", "H4b_Bllm", "H4b_Bboth"):
    v = R["main"][cid]["by_scope"]["all"]
    print(f"  {cid}: 文字誤り率の差 {v['cer_diff']:+.5f} 区間（同じ種）[{v['cer_diff_lo']:+.5f}, {v['cer_diff_hi']:+.5f}] 別の種 [{v['_alt'][0]:+.5f}, {v['_alt'][1]:+.5f}] 判定の幅 +0.010")
for cid in ("H1", "H2", "H5"):
    v = R["main"][cid]["by_scope"]["all"]
    print(f"  {cid}: 文の一致 +{v['surf_only_new']}／−{v['surf_only_base']} p={v['surf_p']:.3g}  文字誤り率 {v['cer_base']:.4f}→{v['cer_new']:.4f} 差 {v['cer_diff']:+.4f} [{v['cer_diff_lo']:+.4f}, {v['cer_diff_hi']:+.4f}] 下がった {v['cer_lower']}／上がった {v['cer_higher']} 学習用と近い文を除く: +{R['main'][cid]['by_scope']['no_near_train']['only_new']}／−{R['main'][cid]['by_scope']['no_near_train']['only_base']} n={R['main'][cid]['by_scope']['no_near_train']['n']} p={R['main'][cid]['by_scope']['no_near_train']['p']:.3g}")
# 事後の比較の数と、補正なしで p<0.05 の数
n_all = len(cmpj["models"]); n_post = sum(e["status"] == "事後" for e in cmpj["models"]); n_sig = sum(e["by_scope"]["all"]["p"] < 0.05 for e in cmpj["models"] if e["status"] == "事後")
print(f"モデルどうし {n_all} 行のうち「事後」{n_post} 行、うち補正なしで p<0.05 が {n_sig} 行。「主な比較」の印の行: {[(e['new'], e['base'], e['set'], e['cond'], e['plan_ids']) for e in cmpj['models'] if e['status'] != '事後']}")
print("条件どうし", len(cmpj["conds"]), "行")
# MD で p=0.0000 と出る所の数
md = (SRC / "os1_compare_exp1.md").read_text()
print("MD の中の「p=0.0000」の数:", md.count("p=0.0000"), "「p=0.000）」の数:", md.count("p=0.000）"), " 主な比較の Holm の欄の 0.0000:", md.count("| 0.0000 |"))
