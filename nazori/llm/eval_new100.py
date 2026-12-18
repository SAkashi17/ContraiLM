"""新しい 100 文（nazori-ios/compare/new_data）で、一体型のモデルを比べる。決め方は results/new100/決め方.md。2026-12-16

  ~/venvs/nazori/bin/python eval_new100.py check            前の「続けて」20 文を S で読み、前の結果と同じかを確かめる
  ~/venvs/nazori/bin/python eval_new100.py run              100 文を S・Sp・K・Kp で読む（中身は表示しない。出力があるモデルは飛ばす）
  ~/venvs/nazori/bin/python eval_new100.py judge            M0・iOS の読みと合わせて採点する
線の座標は、この Mac の外に出さず、結果にも書かない。nazori-ios/ のファイルは読むだけ。
"""
from __future__ import annotations
import gc, json, os, sys, time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent; CMP = HERE.parents[1] / "nazori-ios" / "compare"; OUT = HERE / "results" / "new100"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(CMP)]
ENC = HERE / "results/st_enc_stitcho_rw.pt"
MODELS = {"S": "results/stitch_lm/llm_s3_small_merge_encC_stitcho.pt", "Sp": "results/merge/llm_s3_small_r2merge_leadctx.pt",
          "K": "results/stitch_lm/llm_s3_small_chunk_encC_stitcho.pt", "Kp": "results/merge/llm_s3_small_r2chunk_leadctx.pt"}


def read(name: str, items: list[dict], path: Path) -> None:
    import torch
    import data, decode, eval_llm
    from feats import featurize
    torch.set_num_threads(4); model, tok = eval_llm.load(HERE / MODELS[name], "cpu", encoder=ENC); tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for it in items:
            t = time.perf_counter(); c = decode.beam_decode(model, tok, [featurize(s) for s in data.for_ours(it)], "cpu", beams=8, alpha=0.5, nbest=3)
            f.write(json.dumps({"id": it["id"], "set": it["set"], "alpha": 0.5, "cands": [[x["reading"], x["surface"]] for x in c], "sec": round(time.perf_counter() - t, 2)}, ensure_ascii=False) + "\n"); f.flush()
    tmp.rename(path); print(name, "読んだ", len(items), flush=True); del model, tok; gc.collect()


def check() -> int:
    import data
    items = data.load(("m2",)); p = OUT / "check_m2_S.jsonl"
    if not p.exists(): read("S", items, p)
    new = {r["id"].split(":", 1)[1]: r["cands"][0] for r in map(json.loads, p.open(encoding="utf-8"))}
    old = {k.split("|", 1)[1]: v for k, v in json.loads((HERE / "results/stitch_lm/本物_4つ.json").read_text(encoding="utf-8"))["models"]["S"]["rows"].items() if k.startswith("続けて|")}
    same = [k for k in old if k in new and new[k][0] == old[k]["pred_r"] and new[k][1] == old[k]["pred_s"]]
    print("前の結果", len(old), "今回", len(new), "読みも文も同じ", len(same), "違う", [(k, old[k]["pred_r"], new.get(k)) for k in old if k not in same]); return 0 if len(same) == len(old) == len(new) else 1


def run() -> int:
    import new_run
    items = new_run.load(); assert len(items) == 100 and all(i["set"] in ("cor", "day") for i in items), len(items)
    for n in MODELS:
        p = OUT / f"{n}.jsonl"
        if p.exists(): print("出力があるので飛ばす", p.name); continue
        read(n, items, p)
    return 0


def judge() -> int:
    import new_run, score
    from kana_romaji import kana_to_romaji
    items = new_run.load(); ios = score.load(CMP / "results/new_ios.jsonl"); preds = {"M0": score.load(CMP / "results/new_ours.jsonl"), **{n: score.load(OUT / f"{n}.jsonl") for n in MODELS}}; R: dict = {}
    for it in items:
        k = kana_to_romaji(it["reading"], "hepburn"); score.FLAGS[it["id"]] = {"dup": any(x == y for x, y in zip(k, k[1:]))}
    for n, p in preds.items():
        for r in score.rows(items, ios, p):
            e = R.setdefault(r["id"], {"set": r["set"], "n": r["n"], "dup": r["dup"], "gold": r["gold"], "gold_s": r["gold_s"], "m": {"iOS": {k: r[f"ios_{k}"] for k in ("read", "edit", "v1", "v3", "r")}}})
            e["m"][n] = {k: r[f"ours_{k}"] for k in ("read", "edit", "v1", "v3", "r")}
    names = ["S", "M0", "Sp", "K", "Kp", "iOS"]; ids = list(R); out = []; say = lambda t: (print(t), out.append(t))  # noqa: E731
    G = {"全部": ids, "cor": [i for i in ids if R[i]["set"] == "cor"], "day": [i for i in ids if R[i]["set"] == "day"], "同じキーが続く所あり": [i for i in ids if R[i]["dup"]], "なし": [i for i in ids if not R[i]["dup"]]}
    cnt = lambda n, k, I: sum(bool(R[i]["m"][n][k]) for i in I); N = lambda I: sum(R[i]["n"] for i in I)  # noqa: E731
    for g, I in G.items():
        for n in names: say(f"{g} {n}: 読み {cnt(n, 'read', I)}/{len(I)}、文字の誤り {sum(R[i]['m'][n]['edit'] for i in I) / N(I):.1%}、文（表記をそろえて）1 番目 {cnt(n, 'v1', I)}・3 番目まで {cnt(n, 'v3', I)}")
    def pair(a, b, I):
        x = [(bool(R[i]["m"][a]["read"]), bool(R[i]["m"][b]["read"])) for i in I]; plus, minus = sum(p and not q for p, q in x), sum(q and not p for p, q in x)
        d = np.array([R[i]["m"][a]["edit"] - R[i]["m"][b]["edit"] for i in I], float); n = np.array([R[i]["n"] for i in I], float); st = np.array([R[i]["set"] for i in I]); rng = np.random.default_rng(20261216)
        w = np.concatenate([np.where(st == s)[0][rng.integers(0, (st == s).sum(), (10000, (st == s).sum()))] for s in np.unique(st)], 1); q = np.percentile(d[w].sum(1) / n[w].sum(1), [2.5, 97.5])
        return {"plus": plus, "minus": minus, "p": score.mcnemar(plus, minus), "cer": d.sum() / n.sum(), "ci": [float(q[0]), float(q[1])]}
    P = {}
    for a, b in (("S", "M0"), ("S", "iOS"), ("S", "Sp"), ("S", "Kp"), ("S", "K"), ("K", "Kp")):
        for g in ("全部", "cor", "day"):
            r = P[f"{a}−{b}|{g}"] = pair(a, b, G[g]); say(f"{a} − {b}（{g}）：+{r['plus']}／−{r['minus']}、p={r['p']:.4f}、文字の誤り {r['cer']:+.1%}（95% {r['ci'][0]:+.1%}〜{r['ci'][1]:+.1%}）")
    two = sorted((P[f"S−{b}|全部"]["p"], b) for b in ("iOS", "Sp")); h1 = min(1.0, 2 * two[0][0]); say(f"Holm の補正：S 対 {two[0][1]} p={h1:.4f}、S 対 {two[1][1]} p={max(h1, two[1][0]):.4f}")
    m = P["S−M0|全部"]; up = all(cnt("S", "read", G[g]) > cnt("M0", "read", G[g]) for g in ("cor", "day"))
    v = "S に替える（読みの数で上）" if m["p"] < .05 and up else "S に替える（文字の誤りが減ったとだけ言う）" if m["p"] >= .05 and m["ci"][1] < 0 and cnt("S", "read", ids) >= cnt("M0", "read", ids) else "替えない（この文の数では分からない）"
    say("判定（S 対 M0）：" + v); say(f"有効な文 {len(ids)}/100")
    (OUT / "比較.json").write_text(json.dumps({"verdict": v, "pairs": P, "rows": R, "summary": out}, ensure_ascii=False, indent=1), encoding="utf-8"); return 0


if __name__ == "__main__":
    sys.exit({"check": check, "run": run, "judge": judge}[sys.argv[1]]())
