"""本人の線で追加学習した読み取り部を、学習に使っていない文だけで測る（決め方は results/person/決め方.md）。Mac だけ。 python person_eval.py X|Y
X は新しい 100 文、Y は前の 80 文。言語モデルは T と R2_G、読み方は α 0.25・幅 32。出力 results/person/<X|Y>_<LM>.json。2026-12-17"""
import json, sys
import torch
sys.dont_write_bytecode = True
import distill as D
from decode import beam_decode
from feats import featurize
sys.path[:0] = [str(D.HERE.parent / "webapp"), str(D.HERE.parents[1] / "nazori-ios/compare")]
import data, new_run, score
torch.set_num_threads(4); O = D.HERE / "results/person"
for w in sys.argv[1:]:
    items = new_run.load() if w == "X" else data.load(("m2", "c1", "s40")); assert len(items) == {"X": 100, "Y": 80}[w]
    I = [([featurize(x) for x in data.for_ours(i)], i) for i in items]; D.ENC = D.HERE / f"results/ps_enc_{w}.pt"
    for n, c in (("T", "results/distill/S_T.pt"), ("R2_G", "results/distill2/R2_G.pt")):
        p = O / f"{w}_{n}.json"
        if p.exists(): print("ある", p.name); continue
        B = json.loads((D.HERE / f"results/tune/{n}_LL1_wide.json").read_text()); B = B[80:] if w == "X" else B[:80]; assert [b["id"] for b in B] == [i["id"] for i in items]
        m, tok, _ = D.load_model(D.HERE / c, "cpu"); R = []
        for F, i in I:
            x = beam_decode(m, tok, F, "cpu", beams=32, alpha=.25, nbest=3); k, g = score.kata(x[0]["reading"]), score.kata(i["reading"]); R.append({"id": i["id"], "set": i["set"], "ok": k == g, "ed": score.edit(k, g), "n": len(g), "cands": [[y["reading"], y["surface"]] for y in x]})
        p.write_text(json.dumps(R, ensure_ascii=False)); a = sum(r["ok"] and not b["ok"] for r, b in zip(R, B)); b_ = sum(b["ok"] and not r["ok"] for r, b in zip(R, B))
        print(f"{w}・{n}：{sum(r['ok'] for r in R)}/{len(R)}（LL1 のまま {sum(b['ok'] for b in B)}、+{a}／−{b_}、p={score.mcnemar(a, b_):.4f}）、文字の誤り {sum(r['ed'] for r in R) / sum(r['n'] for r in R):.1%}（{sum(b['ed'] for b in B) / sum(b['n'] for b in B):.1%}）", flush=True)
