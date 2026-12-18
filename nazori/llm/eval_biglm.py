"""大きい日本語 LLM に、カスケード型の候補の「文としての自然さ」を採点させる（学習なし）。

LLM を大きくすると良くなるかを、VM を使わずに確かめるための実験。大きい LLM は学習し直さず、候補を選ぶ役だけに使う。

  候補  : eval_cascade.py・eval_combine.py と同じ（文の読みの候補 20 件。zenz で漢字かな交じり文に変換済み）
  点数  : カスケード型の点数（CTC ＋ λ·文節の言語モデル）
          ＋ w × zenz の変換の対数尤度
          ＋ g × 一体型の対数尤度 log P(読み | なぞり)
          ＋ u × 大きい LLM の対数尤度 log P(変換した文 ＋「。」)     ← 今回足すもの。u = 0 なら今までと同じ
  重みは合成の文（評価用の後ろ 100 文）で決める。実データは見ない。
  4 つの組を比べる：zenz だけ／＋大きい LLM／＋一体型／＋一体型＋大きい LLM

  python eval_biglm.py --ckpt results/llm_s3_small_en_mix_rw_long.pt
  → results/<モデル名>_biglm.json, _biglm.md。候補と点数は results/<モデル名>_cands.pkl に保存して使い回す。
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import jaconv
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "decoder"))
from compare_encoders import mcnemar  # noqa: E402
from eval_llm import cer  # noqa: E402

R = HERE / "results"
MODELS = ["llm-jp/llm-jp-3-150m", "llm-jp/llm-jp-3-440m", "llm-jp/llm-jp-3-980m"]
SETTINGS = [(1.0, 0.7), (1.5, 0.0), (2.0, 0.0), (2.0, 0.7)]      # 候補を作るときの（λ, b）。eval_combine.py と同じ
WS = [0.0, 1.0, 4.0]
GS = [0.0, 0.25, 0.5, 1.0]
US = [0.0, 0.25, 0.5, 1.0, 2.0]


def build_candidates(ckpt: Path, device: str, n_dev: int, n_test: int):
    """文ごとの候補 {(λ, b): [(カスケード型の点数, 読み, 変換した文, 変換の尤度, 一体型の尤度)]} を作る（eval_combine.py と同じ）。"""
    from encoder import Corpus, load_encoder
    from eval_combine import Converter, build_lexicon, prepare
    from eval_ctc import CTCLexiconDecoder
    from eval_llm import load, load_sentence_trials
    from swipe_llm import resolve_encoder, synth_sentence
    from synth2 import DwellConfig
    model, tok = load(ckpt, device)
    enc = load_encoder(resolve_encoder(torch.load(ckpt, map_location="cpu")["encoder"]))
    entries, index, lm = build_lexicon()
    dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
    conv = Converter()
    sents = Corpus("test").sents
    rng = np.random.default_rng(99)
    synth = [(synth_sentence(s, rng, dwell=DwellConfig()), jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for s in sents]
    data = load_sentence_trials()
    sets = {"dev": synth[len(synth) - n_dev:], "test": synth[:n_test],
            "real": [(trajs, jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for _, s, trajs in data]}
    out = {}
    for name, items in sets.items():
        prep = prepare(model, tok, device, enc, dec, index, lm, conv, items)
        out[name] = {"prep": prep, "gold": [(r, s) for _, r, s in items]}
        print(f"  候補を作った: {name} {len(items)} 文", flush=True)
    del model
    return out


class BigLM:
    def __init__(self, name: str, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(device).eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = device
        self.params = sum(p.numel() for p in self.lm.parameters())

    @torch.no_grad()
    def score(self, texts: list[str], batch: int = 48) -> list[float]:
        """文ごとの log P(文 ＋「。」)。文頭の記号（BOS）の次から、全部のトークンの対数確率を足す。"""
        out = []
        bos = self.tok.bos_token_id
        for k in range(0, len(texts), batch):
            ids = [self.tok(t + "。", add_special_tokens=False).input_ids for t in texts[k:k + batch]]
            ids = [([bos] if bos is not None else []) + x for x in ids]
            L = max(len(x) for x in ids)
            inp = torch.full((len(ids), L), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(ids), L), dtype=torch.long)
            for i, x in enumerate(ids):
                inp[i, : len(x)] = torch.tensor(x); att[i, : len(x)] = 1
            inp, att = inp.to(self.device), att.to(self.device)
            logp = self.lm(input_ids=inp, attention_mask=att).logits[:, :-1].float().log_softmax(-1)
            lp = logp.gather(-1, inp[:, 1:, None])[..., 0] * att[:, 1:]
            out += lp.sum(-1).cpu().tolist()
        return out


def run(prep, gold, big, st, w, g, u):
    rows = []
    for p, (gold_r, gold_s) in zip(prep, gold):
        c = p[st]
        sc = [x[0] + w * x[3] + g * x[4] + (u * big[x[2]] if u else 0.0) for x in c]
        order = sorted(range(len(c)), key=lambda i: -sc[i])[:3]
        top = [(jaconv.hira2kata(c[i][1]), c[i][2]) for i in order]
        rows.append({"read": top[0][0] == gold_r, "surf": top[0][1] == gold_s, "cer": float(cer(top[0][0], gold_r)),
                     "read3": any(r == gold_r for r, _ in top), "surf3": any(s == gold_s for _, s in top), "pred": top[0][1]})
    return rows


def summ(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("read", "surf", "cer", "read3", "surf3")} | {"n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="一体型のモデル（候補の採点にも使う）")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--n_dev", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731
    cache = R / f"{ckpt.stem}_cands.pkl"
    if cache.exists():
        sets = pickle.loads(cache.read_bytes())
        log("候補を読み込んだ:", cache.name)
    else:
        sets = build_candidates(ckpt, device, args.n_dev, args.n_test)
        cache.write_bytes(pickle.dumps(sets))
        log("候補を保存した:", cache.name)
    surfaces = sorted({x[2] for d in sets.values() for p in d["prep"] for c in p.values() for x in c})

    fams = {"zenz だけ": (False, False), "＋大きい LLM": (False, True), "＋一体型": (True, False), "＋一体型＋大きい LLM": (True, True)}
    grid = [(st, w, g, u) for st in SETTINGS for w in WS for g in GS for u in US]
    res = {"ckpt": str(ckpt), "models": {}}
    head = ["| 採点に使うもの | 重み（λ, b, w, g, u） | 合成の文：読みの一致 | 実際の文：読みの一致 | 文の一致 | 読みの文字誤り率 | 上位3件に正解の読み |", "|---|---|---|---|---|---|---|"]
    md = [f"# 大きい日本語 LLM に候補を採点させる（候補と一体型の点数は {ckpt.stem}）", "",
          f"重みは合成の {len(sets['dev']['gold'])} 文で決めた。合成の文は {len(sets['test']['gold'])} 文、実際の文は {len(sets['real']['gold'])} 文。u は大きい LLM の重み、g は一体型の重み。"]
    for name in args.models.split(","):
        lm = BigLM(name, device)
        big = dict(zip(surfaces, lm.score(surfaces)))
        log(f"{name}（{lm.params / 1e6:.0f}M）: {len(surfaces)} 文を採点した")
        dev = {x: summ(run(sets["dev"]["prep"], sets["dev"]["gold"], big, *x)) for x in grid}
        key = lambda x: (dev[x]["read"], -dev[x]["cer"])   # noqa: E731
        out = {"params": lm.params, "families": {}}
        md += ["", f"## {name}（{lm.params / 1e6:.0f}M）", ""] + head
        rows_real = {}
        for fam, (use_g, use_u) in fams.items():
            best = max((x for x in grid if (x[2] > 0) == use_g and (x[3] > 0) == use_u), key=key)
            t = summ(run(sets["test"]["prep"], sets["test"]["gold"], big, *best))
            rows_real[fam] = run(sets["real"]["prep"], sets["real"]["gold"], big, *best)
            r = summ(rows_real[fam])
            out["families"][fam] = {"params": best, "dev": dev[best], "test": t, "real": r}
            md.append(f"| {fam} | {best[0][0]}, {best[0][1]}, {best[1]}, {best[2]}, {best[3]} | {t['read']:.1%} | {r['read']:.1%} | {r['surf']:.1%} | {r['cer']:.3f} | {r['read3']:.1%} |")
            log(md[-1])
        md.append("")
        for base, plus in (("zenz だけ", "＋大きい LLM"), ("＋一体型", "＋一体型＋大きい LLM")):
            # 重みをまとめて決め直した場合の比較
            v = mcnemar([r["read"] for r in rows_real[base]], [r["read"] for r in rows_real[plus]])
            # 設定をそろえた比較：base の（λ, b, w, g）のまま、u だけを合成の文で決める
            st, w, g, _ = out["families"][base]["params"]
            ub = max((u for u in US if u > 0), key=lambda u: key((st, w, g, u)))
            a = rows_real[base]; b = run(sets["real"]["prep"], sets["real"]["gold"], big, st, w, g, ub)
            m = mcnemar([r["read"] for r in a], [r["read"] for r in b])
            tb = summ(run(sets["test"]["prep"], sets["test"]["gold"], big, st, w, g, ub))
            ta = out["families"][base]["test"]
            mt = mcnemar([r["read"] for r in run(sets["test"]["prep"], sets["test"]["gold"], big, st, w, g, 0.0)],
                         [r["read"] for r in run(sets["test"]["prep"], sets["test"]["gold"], big, st, w, g, ub)])
            out[f"{plus} vs {base}"] = {"retuned": v, "matched_u": ub, "matched_real": m, "matched_real_read": [float(np.mean([r['read'] for r in a])), float(np.mean([r['read'] for r in b]))],
                                        "matched_test": mt, "matched_test_read": [ta["read"], tb["read"]],
                                        "real_by_u": {str(u): summ(run(sets["real"]["prep"], sets["real"]["gold"], big, st, w, g, u))["read"] for u in US}}
            md.append(f"- 「{base}」に大きい LLM を足す。設定をそろえて u だけ変えた場合（u={ub}）：実際の文 {np.mean([r['read'] for r in a]):.1%} → {np.mean([r['read'] for r in b]):.1%}"
                      f"（+{m['only_new']}／−{m['only_base']}、p={m['p']:.3f}）、合成の文 {ta['read']:.1%} → {tb['read']:.1%}（+{mt['only_new']}／−{mt['only_base']}、p={mt['p']:.3f}）。"
                      f"重みを全部決め直した場合：実際の文 +{v['only_new']}／−{v['only_base']}（p={v['p']:.3f}）。"
                      f"（参考）実際の文での u ごとの値: " + "、".join(f"u={u} {out[f'{plus} vs {base}']['real_by_u'][str(u)]:.0%}" for u in US))
        res["models"][name] = out
        del lm
        if device == "mps":
            torch.mps.empty_cache()
    res["seconds"] = time.time() - t0
    (R / f"{ckpt.stem}_biglm.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (R / f"{ckpt.stem}_biglm.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("書き出し:", R / f"{ckpt.stem}_biglm.md")


if __name__ == "__main__":
    main()
