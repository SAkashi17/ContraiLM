"""新しい 100 文で外れた文の、最初の原因を分ける（S の読みと、読み取り部 C だけの答えを、正解の綴りと並べる）。2026-12-16

  python why_wrong.py [S]        → results/new100/原因_<名前>.{json,md}
分け方（外れた文ごとに、出力の綴りが正解と最初に食い違った所を見る）：
  その所（前後 1 字を含む）で、読み取り部だけの答えも正解と違う → 「読み取り部の読み違い」。違い方で、重なる文字・隣のキー・抜け・余分・ほか に分ける
  読み取り部だけの答えは合っている                              → 「言語モデルの書き換え」
機械的な分け方なので、割合は目安。線の座標は書かない。
"""
from __future__ import annotations
import collections, json, os, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent; CMP = HERE.parents[1] / "nazori-ios" / "compare"; OUT = HERE / "results" / "new100"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp"), str(CMP)]


def walk(p: str, g: str) -> tuple[list[tuple[str, int, int]], int]:
    """p を g に直す手順。[(種類, p の番号, g の番号)]。種類は 同じ・替え・抜け（g にあって p にない）・余分。"""
    D = np.zeros((len(p) + 1, len(g) + 1), int); D[:, 0] = range(len(p) + 1); D[0] = range(len(g) + 1)
    for i in range(1, len(p) + 1):
        for j in range(1, len(g) + 1): D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (p[i - 1] != g[j - 1]))
    i, j, out = len(p), len(g), []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (p[i - 1] != g[j - 1]): i -= 1; j -= 1; out.append(("同じ" if p[i] == g[j] else "替え", i, j))
        elif j and D[i, j] == D[i, j - 1] + 1: j -= 1; out.append(("抜け", i, j))
        else: i -= 1; out.append(("余分", i, j))
    return out[::-1], int(D[-1, -1])


def main(name: str = "S") -> int:
    import torch
    import data, new_run
    from encoder import greedy, load_encoder
    from eval_pilot import spellings
    from feats import featurize
    from score import edit, kata, norm
    from stitch import KID, XY
    from swipe_llm import pad_feats
    torch.set_num_threads(4); enc = load_encoder(HERE / "results/st_enc_stitcho_rw.pt").eval()
    pred = {r["id"]: r["cands"] for r in map(json.loads, (OUT / f"{name}.jsonl").open(encoding="utf-8"))}; rows = []; cnt: collections.Counter = collections.Counter(); ce = [0, 0]
    for it in new_run.load():
        with torch.no_grad(): lp, ol = enc(*pad_feats([featurize(s) for s in data.for_ours(it)]))[:2]
        h = "".join("".join(greedy(lp[j], int(ol[j]))) for j in range(len(lp))); G = spellings(it["reading"]); g = min(G, key=lambda x: walk(h, x)[1]); he, ne = walk(h, g); ce[0] += ne; ce[1] += len(g)
        c = pred[it["id"]]; gold = kata(it["reading"]); r = kata(c[0][0]); row = {"id": it["id"], "set": it["set"], "gold": gold, "gold_s": it["surface"], "pred": r, "pred_s": c[0][1], "enc": h, "spell": g, "enc_err": ne, "edit": edit(r, gold), "in3": gold in [kata(x[0]) for x in c[:3]], "strokes": len(lp)}
        if r == gold: row["why"] = "合った" if norm(c[0][1]) == norm(it["surface"]) else "読みは合ったが、漢字かなが違う"
        else:
            try: P = spellings(c[0][0])
            except (ValueError, KeyError): P = [h]
            p = min(P, key=lambda x: walk(x, g)[1]); pe, _ = walk(p, g); k0 = next((j for t, _, j in pe if t != "同じ"), 0); near = [(t, i, j) for t, i, j in he if t != "同じ" and abs(j - k0) <= 1]
            if not near: row["why"] = "言語モデルの書き換え"
            else:
                t, i, j = near[0]; j = min(j, len(g) - 1); dbl = (j > 0 and g[j] == g[j - 1]) or (j + 1 < len(g) and g[j] == g[j + 1])
                if t == "抜け" and dbl: s = "重なる文字"
                elif t == "替え" and h[i] in KID and g[j] in KID and np.linalg.norm(XY[KID[h[i]]] - XY[KID[g[j]]]) < 1.3: s = "隣のキー"
                else: s = {"替え": "ほかのキー", "抜け": "抜け", "余分": "余分"}[t]
                row["why"] = "読み取り部の読み違い：" + s
        cnt[row["why"]] += 1; rows.append(row)
    bad = [r for r in rows if r["pred"] != r["gold"]]; out = [f"# 外れた文の最初の原因（{name}、新しい 100 文）", "", f"- 読み取り部だけの文字の誤り：{ce[0] / ce[1]:.1%}", f"- 読みが外れた文 {len(bad)}。そのうち、かなの違いが 1 文字だけ {sum(r['edit'] == 1 for r in bad)}、2 文字 {sum(r['edit'] == 2 for r in bad)}。3 番目までの候補に正解がある文 {sum(r['in3'] for r in bad)}", ""]
    out += ["| 原因 | 全部 | cor | day |", "|---|---|---|---|"] + [f"| {k} | {v} | {sum(r['why'] == k and r['set'] == 'cor' for r in rows)} | {sum(r['why'] == k and r['set'] == 'day' for r in rows)} |" for k, v in cnt.most_common()]
    out += ["", "## 外れた文", "", "| 組 | 正解 | 出力 | 読み取り部だけ | 原因 |", "|---|---|---|---|---|"] + [f"| {r['set']} | {r['gold_s']}（{r['spell']}） | {r['pred_s']}（{r['pred']}） | {r['enc']} | {r['why']} |" for r in bad]
    (OUT / f"原因_{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"); (OUT / f"原因_{name}.md").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out[:16])); return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
