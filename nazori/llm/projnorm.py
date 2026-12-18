"""つなぎ部の出口で、なぞりの埋め込みの大きさを LLM の言葉の埋め込みにそろえる（2026-12-14）。

  python train_llm.py --stage 2 --size medium --proj ln ...     （既定の --proj plain は、これまでと同じ）

なぜ：VM で medium を small と同じ手順で学習したら、読みを学べなかった（学習中の文の読みの一致 61%、small 95%）。
回収した重みで測ると、つなぎ部の出力の 1 個あたりの長さが、言葉の埋め込みの約 118 倍（段階② の後。small は約 7.6 倍）
に膨らみ、ほとんどが全部の点に共通の向きだった。つなぎ部（Linear→GELU→Linear）には、出力の大きさを抑える仕組みがない。
GPT-2 は層の入口で正規化するので、入力が大きすぎると、層が足す分が相対的に小さくなり、なぞりの位置の表現が層を通っても
ほとんど変わらなくなる（見立て）。

直し方（ln）：つなぎ部の最後に LayerNorm（γ・β は学習する）を置き、言葉の埋め込みの要素の標準偏差（固定の値）を掛ける。
学習の初めは、なぞりの埋め込みの 1 個あたりの長さが、言葉の埋め込みとほぼ同じになる。
  - 前の 2 層の初期値は plain と同じ（LayerNorm の初期値は乱数を使わないので、乱数の流れも変わらない）。
  - 掛ける値は LLM の言葉の埋め込みから毎回計算する（LLM は固定なので、学習と評価で同じ値になる）。重みのファイルには入れない。
  - 学習した重みのファイルには、train_llm.py の引数として proj が残る（ck["args"]["proj"]）。eval_llm.load がそれを見て、
    同じ形に組み立ててから重みを読む。
"""

from __future__ import annotations

import torch
from torch import nn

PROJ_KINDS = ("plain", "ln")


class ScaledLayerNorm(nn.Module):
    def __init__(self, n: int, scale: float):
        super().__init__()
        self.ln = nn.LayerNorm(n)
        self.register_buffer("scale", torch.tensor(float(scale)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x) * self.scale


def proj_kind_of(ck: dict) -> str:
    """学習した重みのファイルから、つなぎ部の形を読む（これまでのファイルには記録がないので plain）。"""
    return (ck.get("args") or {}).get("proj", "plain")


def apply_proj(model, kind: str) -> None:
    """build_model で作ったモデルのつなぎ部を、kind の形にする。重みを読む前に呼ぶ。"""
    if kind not in PROJ_KINDS:
        raise ValueError(f"つなぎ部の形 {kind!r} は知らない（{PROJ_KINDS} のどれか）")
    if kind == "plain":
        return
    if any(isinstance(m, ScaledLayerNorm) for m in model.proj):
        raise RuntimeError("つなぎ部は、すでに直してある")
    n = model.proj[-1].out_features
    w = model.lm.get_input_embeddings().weight
    scale = float(w.detach().float().std())
    model.proj.append(ScaledLayerNorm(n, scale).to(w.device))


# ---------------------------------------------------------------- 文の先頭に決まった記号を置く（--lead、2026-12-15）
# --proj ln では medium は学べなかった（段階② の開発用の読みの一致 33.6% → 29.9%）。次の見立て：今は、なぞりのベクトルが
# 文の先頭（位置 0）に来る。GPT-2 系のモデルは先頭の位置に特別な役目（注意の溜まり場）を持たせることが知られていて、
# medium はそこに本物の言葉が来ないと困るのかもしれない。
#   ctx：先頭に zenz の文脈の記号（U+EE02）を置く。並びは [U+EE02][なぞり…][U+EE00] 読み U+EE01 文 </s> となり、
#        zenz の「文脈つき」の入力の形（文脈の記号 → 文脈 → 入力の記号）で、文脈の場所になぞりが入る形にそろう。
#   bos：先頭に <s> を置く。
# どちらも、先頭の記号は LLM の固定の言葉の埋め込みを使う（学習する重みは増えない）。

LEAD_KINDS = ("none", "ctx", "bos")


def lead_kind_of(ck: dict) -> str:
    return (ck.get("args") or {}).get("lead", "none")


def lead_ids(model, kind: str) -> list[int]:
    from swipe_llm import CTX
    if kind == "ctx":
        return model.tok(CTX, add_special_tokens=False).input_ids
    if kind == "bos":
        return [model.tok.bos_token_id]
    raise ValueError(kind)


def apply_lead(model, kind: str) -> None:
    """model.prefix（学習・貪欲法・採点・ビーム探索のすべてが通る）の先頭に、決まった記号を足す。重みを読む前でも後でもよい。"""
    if kind not in LEAD_KINDS:
        raise ValueError(f"先頭の形 {kind!r} は知らない（{LEAD_KINDS} のどれか）")
    if kind == "none":
        return
    if getattr(model, "lead_ids", None) is not None:
        raise RuntimeError("先頭の記号は、すでに足してある")
    ids = lead_ids(model, kind)
    orig = model.prefix

    def prefix(strokes, text_ids=None):
        p = orig(strokes, text_ids)
        lead = model.wte(torch.tensor(ids, device=p.device)).to(p.dtype)
        return torch.cat([lead, p], 0)

    model.prefix = prefix
    model.lead_ids = ids


def measure(paths: list[str], n_sent: int = 40, seed: int = 3) -> list[dict]:
    """学習した重みごとに、つなぎ部が出すベクトルの大きさを、言葉の埋め込みと比べる（学習なし、CPU）。
    同じ合成の文（評価用の文から n_sent 文）を、重みに記録された読み取り部に通す。"""
    import math
    import sys
    from pathlib import Path

    import numpy as np
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "common")); sys.path.insert(0, str(here))
    from transformers import GPT2LMHeadModel
    from encoder import Corpus, load_encoder
    from feats import featurize
    from swipe_llm import STACK, ZENZ, pad_feats, resolve_encoder, synth_sentence

    rng = np.random.default_rng(seed)
    test = Corpus("test")
    feats = []
    for i in rng.choice(len(test.sents), n_sent, replace=False):
        feats += [featurize(t) for t in synth_sentence(test.sents[i], rng)]
    x, lens = pad_feats(feats)
    wte_cache, out = {}, []
    for p in paths:
        ck = torch.load(p, map_location="cpu")
        size, kind = ck["size"], proj_kind_of(ck)
        if size not in wte_cache:
            w = GPT2LMHeadModel.from_pretrained(ZENZ[size]).get_input_embeddings().weight.detach()
            wte_cache[size] = (float(w.norm(dim=1).mean()), float(w.std()))
        wn, ws = wte_cache[size]
        enc = load_encoder(resolve_encoder(ck["encoder"])).eval()
        with torch.no_grad():
            h, ol = enc.hidden(x, lens)
        s, t, d = h.shape
        t2 = math.ceil(t / STACK) * STACK
        h = torch.nn.functional.pad(h, (0, 0, 0, t2 - t)).reshape(s, t2 // STACK, d * STACK)
        mask = torch.arange(h.shape[1])[None] < torch.div(ol + STACK - 1, STACK, rounding_mode="floor")[:, None]
        n = ck["trainable"]["sep"].shape[0]
        proj = nn.Sequential(nn.Linear(d * STACK, n), nn.GELU(), nn.Linear(n, n))
        if kind == "ln":
            proj.append(ScaledLayerNorm(n, ws))
        proj.load_state_dict({k[5:]: v for k, v in ck["trainable"].items() if k.startswith("proj.")})
        with torch.no_grad():
            e = proj(h)[mask]
        nrm = float(e.norm(dim=-1).mean())
        common = float(e.mean(0).norm())
        out.append({"ckpt": str(p), "size": size, "proj": kind, "step": int(ck["step"]), "norm": nrm, "ratio": nrm / wn,
                    "common_norm": common, "rest_norm": math.sqrt(max(nrm ** 2 - common ** 2, 0.0)), "wte_norm": wn,
                    "sep_norm": float(ck["trainable"]["sep"].norm()), "n_vectors": int(mask.sum())})
    return out


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="つなぎ部が出すベクトルの大きさを測る")
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--json", default="", help="結果を書き出す場所（空なら書かない）")
    a = ap.parse_args()
    rows = measure(a.ckpts)
    print("| 重み | 大きさ | 形 | 保存した回 | 1 個の長さの平均 | 言葉の埋め込みの何倍 | 共通の向きの長さ | 残り（点ごとに違う分） |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['ckpt'].split('/')[-1]} | {r['size']} | {r['proj']} | {r['step']} | {r['norm']:.2f} | {r['ratio']:.2f} | "
              f"{r['common_norm']:.2f} | {r['rest_norm']:.2f} |")
    if a.json:
        open(a.json, "w", encoding="utf-8").write(json.dumps(rows, ensure_ascii=False, indent=1))
