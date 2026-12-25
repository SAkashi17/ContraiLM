"""停留（A）と数の列（B）の効きを、種を増やして測り直した結果の集計（2026-12-24）。決め方は results/ablation_seeds/決め方.md。

  ~/venvs/nazori/bin/python ablation_seeds.py            # 表を出すだけ
  ~/venvs/nazori/bin/python ablation_seeds.py --write    # results/ablation_seeds/結果.md と 数.json に書く
  ~/venvs/nazori/bin/python ablation_seeds.py --check    # 道具の確かめ：前に見た種（A 5・6、B 0）を「新しい種」の代わりに使う。書き出しはしない

読むもの（種ごと・腕ごと）
  A 停留：iPhone 版の読み方の答え。D1 は nazori-ios/onphone/work/ablation/X_{time,notime}[_s種].json、
          D2・D3 は nazori-ios/onphone/work/final_ab/X_{time,notime}[_s種].json（種 5 だけ名前に種が付かない）
  B 数の列：Python の読み方の正誤。D1 は results/ablation/hits_lm_{emb,text}[_s種].json、
          D2・D3 は nazori-ios/compare/results/final_ablation/hits_lm_{emb,text}[_s種].json（種 0 だけ名前に種が付かない）
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import jaconv
import numpy as np

HERE = Path(__file__).resolve().parent
ONP = HERE.parents[1] / "nazori-ios/onphone/work"
CMP = HERE.parents[1] / "nazori-ios/compare/results/final_ablation"
OUT = HERE / "results/ablation_seeds"
GOLD = {"D1": ONP / "golden_real.json", "D23": ONP / "final_ab/strokes.json"}

# 比較ごとの作り。with が「あり」（A は停留あり、B は数の列）、without が「なし」
COMP = {
    "A": {"title": "A 停留あり 対 なし", "with": "time", "without": "notime", "new": [7, 8, 9], "old": [5, 6], "base": 5, "kind": "swift"},
    "B": {"title": "B 数の列 対 文字列だけ", "with": "emb", "without": "text", "new": [1, 2, 3], "old": [0], "base": 0, "kind": "hits"},
}
PERM_SEED, N_PERM, N_BOOT = 20261224, 100_000, 10_000


def edit(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def gold_readings() -> dict:
    out = {}
    for key, p in GOLD.items():
        for g in json.load(open(p, encoding="utf-8")):
            out[g["id"]] = jaconv.hira2kata(g["reading"])
    return out


def path_of(comp: str, arm: str, seed: int, part: str) -> Path:
    c = COMP[comp]; suf = "" if seed == c["base"] else f"_s{seed}"
    if c["kind"] == "swift":
        return (ONP / "ablation" if part == "D1" else ONP / "final_ab") / f"X_{arm}{suf}.json"
    return (HERE / "results/ablation" if part == "D1" else CMP) / f"hits_lm_{arm}{suf}.json"


def load(comp: str, arm: str, seed: int, G: dict) -> dict | None:
    """{文の id: (合ったか, 編集距離, 正解の長さ)}。D1 と D2・D3 をまとめて返す。どちらかがなければ None。"""
    rows = {}
    for part in ("D1", "D23"):
        p = path_of(comp, arm, seed, part)
        if not p.exists():
            return None
        if COMP[comp]["kind"] == "swift":
            for x in json.load(open(p, encoding="utf-8")):
                gk = G[x["id"]]; pk = jaconv.hira2kata(x["cands"][0][0] if x["cands"] else "")
                rows[x["id"]] = (pk == gk, edit(pk, gk), len(gk))
        else:
            for i, r in json.load(open(p, encoding="utf-8"))["rows"].items():
                rows[i] = (bool(r["ok"]), int(r["edit"]), int(r["len"]))
    return rows


def part_ids(ids: list, part: str) -> list:
    if part == "D1+D2":
        return [i for i in ids if not i.startswith("w")]
    if part == "D1":
        return [i for i in ids if not (i.startswith("f") or i.startswith("w"))]
    return [i for i in ids if i.startswith({"D2": "f", "D3": "w"}[part])]


def mcnemar(a: list, b: list) -> tuple[int, int, float]:
    p = sum(x and not y for x, y in zip(a, b)); m = sum(y and not x for x, y in zip(a, b)); n = p + m
    return p, m, (min(1.0, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n) if n else 1.0)


def signflip(d: np.ndarray) -> float:
    """文を単位にした符号の並べ替え検定（両側）。d は文ごとの差（種を足したもの）。"""
    d = d[d != 0].astype(np.int64)
    if len(d) == 0:
        return 1.0
    rng = np.random.default_rng(PERM_SEED); obs = abs(int(d.sum())); hit = 0
    for _ in range(N_PERM // 10_000):
        s = rng.integers(0, 2, size=(10_000, len(d)), dtype=np.int8) * 2 - 1
        hit += int((np.abs(s @ d) >= obs).sum())
    return (hit + 1) / (N_PERM + 1)


def boot_ci(d: np.ndarray, k: int) -> tuple[float, float]:
    rng = np.random.default_rng(PERM_SEED + 1); n = len(d)
    sums = np.array([d[rng.integers(0, n, n)].sum() for _ in range(N_BOOT)]) / k
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))


def analyse(comp: str, seeds: list, ids: list, data: dict) -> dict:
    c = COMP[comp]
    W = np.array([[data[(c["with"], s)][i][0] for i in ids] for s in seeds], int)
    O = np.array([[data[(c["without"], s)][i][0] for i in ids] for s in seeds], int)
    EW = np.array([[data[(c["with"], s)][i][1] for i in ids] for s in seeds], int)
    EO = np.array([[data[(c["without"], s)][i][1] for i in ids] for s in seeds], int)
    L = sum(data[(c["with"], seeds[0])][i][2] for i in ids)
    d = (W - O).sum(0); de = (EO - EW).sum(0); k = len(seeds)
    per = []
    for j, s in enumerate(seeds):
        p, m, pv = mcnemar(W[j].tolist(), O[j].tolist())
        per.append({"seed": s, "with": int(W[j].sum()), "without": int(O[j].sum()), "only_with": p, "only_without": m, "p": pv,
                    "cer_with": float(EW[j].sum() / L), "cer_without": float(EO[j].sum() / L)})
    lo, hi = boot_ci(d, k)
    return {"n": len(ids), "seeds": seeds, "per_seed": per, "sum_d": int(d.sum()), "mean_diff": float(d.sum() / k), "ci95": [lo, hi],
            "p_signflip": signflip(d), "sentences_with_more": int((d > 0).sum()), "sentences_without_more": int((d < 0).sum()),
            "edit_sum": int(de.sum()), "p_edit": signflip(de)}


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get); out, run = {}, 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[k])); out[k] = run
    return out


def fmt_block(name: str, r: dict) -> list[str]:
    c = COMP[name]; lines = [f"| 種 | {c['with']}（あり） | {c['without']}（なし） | 片方だけ合った文 | p（McNemar） | 文字の誤り（あり／なし） |", "|---|---|---|---|---|---|"]
    for x in r["per_seed"]:
        lines.append(f"| {x['seed']} | {x['with']} | {x['without']} | +{x['only_with']}／−{x['only_without']} | {x['p']:.3g} | {x['cer_with']:.1%}／{x['cer_without']:.1%} |")
    lines.append(f"\n種 1 つあたりの差 **{r['mean_diff']:+.1f} 文**（95% 区間 {r['ci95'][0]:+.1f}〜{r['ci95'][1]:+.1f}、{r['n']} 文中）、"
                 f"符号の並べ替え検定 p={r['p_signflip']:.3g}。「あり」の方が多く合った文 {r['sentences_with_more']}、"
                 f"「なし」の方が多く合った文 {r['sentences_without_more']}。文字の誤りの差（なし − あり、種の合計）{r['edit_sum']:+d}、p={r['p_edit']:.3g}。")
    return lines


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    G = gold_readings(); res: dict = {"主な判定": {}, "参考": {}}
    text = ["# 停留と数の列の効き：種を増やした結果", "", "決め方は `決め方.md`。数は `数.json`。著者 1 人分の線。", ""]
    if a.check:
        text.insert(1, "\n**（道具の確かめ：前に見た種を「新しい種」の代わりに使っている。判定ではない）**")
    ok_all = True
    for comp, c in COMP.items():
        new = c["old"] if a.check else c["new"]; every = sorted(set(c["old"] + c["new"])) if not a.check else c["old"]
        data = {}
        for arm in (c["with"], c["without"]):
            for s in every:
                r = load(comp, arm, s, G)
                if r is not None:
                    data[(arm, s)] = r
        missing = [(arm, s) for arm in (c["with"], c["without"]) for s in new if (arm, s) not in data]
        if missing:
            text += [f"## {c['title']}", "", f"（まだそろっていない：{missing}）", ""]; ok_all = False; continue
        ids = sorted(data[(c["with"], new[0])])
        res["主な判定"][comp] = analyse(comp, new, part_ids(ids, "D1+D2"), data)
        ref = {}
        for part in ("D1", "D2", "D3"):
            ref[f"新しい種・{part}"] = analyse(comp, new, part_ids(ids, part), data)
        have_all = [s for s in every if (c["with"], s) in data and (c["without"], s) in data]
        if not a.check and len(have_all) > len(new):
            ref["前の種も合わせて・D1+D2"] = analyse(comp, have_all, part_ids(ids, "D1+D2"), data)
        res["参考"][comp] = ref
    if res["主な判定"]:
        adj = holm({k: v["p_signflip"] for k, v in res["主な判定"].items()})
        text += ["## 主な判定（新しい種だけ、D1 開発用 180 文＋D2 最後の確かめの 100 文）", ""]
        for comp, r in res["主な判定"].items():
            r["p_holm"] = adj[comp]
            verdict = "効く" if (adj[comp] < 0.05 and r["sum_d"] > 0) else "この文の数では分からない"
            if a.check:
                verdict = "（道具の確かめなので判定しない）"
            r["verdict"] = verdict
            text += [f"### {COMP[comp]['title']}：**{verdict}**（Holm の補正後 p={adj[comp]:.3g}）", ""] + fmt_block(comp, r) + [""]
        text += ["## 参考（判定には使わない）", ""]
        for comp, ref in res["参考"].items():
            for label, r in ref.items():
                text += [f"### {COMP[comp]['title']}：{label}", ""] + fmt_block(comp, r) + [""]
    print("\n".join(text))
    if a.write and not a.check:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "結果.md").write_text("\n".join(text) + "\n", encoding="utf-8")
        (OUT / "数.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("書いた", OUT / "結果.md", "" if ok_all else "（そろっていない比較がある）")


if __name__ == "__main__":
    main()
