"""読みを先に決める復号（2 段のビーム探索）。なぞり→文モデル（一体型／エンドツーエンド型）だけを使う。

  これまでのビーム探索（decode.py）は「読み＋漢字かな交じり文」をひと続きで探す。
  読みを書き終えた候補が、表記だけ違う文（今日／きょう、来て／きて）に枝分かれして枠を埋めるので、
  読みの違う候補が落ちやすい（幅 12 でも、読みの違う候補は平均 3 件ほどしか残らない）。

  ここでは 2 段に分ける。
    段 1：読みだけをビーム探索する。区切りの記号を書いたら、その読みは完成。
          点数は log P(読み | なぞり) ＋ α × CTC（decode.py と同じ、読み取り部の答えとの合い具合）。
          読みの違う候補を n_read 件まで集める。
    段 2：読みごとに、文（漢字かな交じり）をビーム探索して、いちばん点数の高い文を付ける。
  候補の並べ方は 2 通り。
    read  ：段 1 の読みの点数で並べる（読みの正しさを、表記の当たり外れと切り離して決める）
    joint ：読みの点数 ＋ 文の点数で並べる（これまでのビーム探索と同じ基準。探す範囲だけが広い）

  python decode2.py   … 1 文だけ動かして、これまでのビーム探索と候補を見比べる
"""

from __future__ import annotations

import numpy as np
import torch

from decode import CTCGuide, split_text
from swipe_llm import SEP_OUT, pad_feats


def _step(model, out, cache, live, device):
    """生き残った候補を 1 トークンのばすための、LM の計算（最後の 1 トークンだけを足す）。"""
    cache.batch_select_indices(torch.tensor([c["parent"] for c in live], device=device))
    out = model.lm(input_ids=torch.tensor([[c["ids"][-1]] for c in live], device=device), past_key_values=cache, use_cache=True)
    return out, out.past_key_values


@torch.no_grad()
def _surface_beam(model, tok, pre, read_ids, device, beams: int, max_new: int):
    """読み（区切りの記号まで）が決まったあとの、文のビーム探索。→ (文のトークン列, 対数尤度)"""
    eos = model.eos_id
    emb = torch.cat([pre, model.wte(torch.tensor(read_ids, device=device))], 0)
    out = model.lm(inputs_embeds=emb[None], use_cache=True)
    cache = out.past_key_values
    live = [{"ids": [], "lm": 0.0}]
    done: list[dict] = []
    for _ in range(max_new):
        logp = out.logits[:, -1].float().log_softmax(-1).cpu()
        top = logp.topk(beams, -1)
        cands = []
        for b, h in enumerate(live):
            for v, t in zip(top.values[b].tolist(), top.indices[b].tolist()):
                cands.append({"ids": h["ids"] if t == eos else h["ids"] + [t], "lm": h["lm"] + v, "eos": t == eos, "parent": b})
        cands.sort(key=lambda c: -c["lm"])
        live = []
        for c in cands[:beams]:
            (done if c["eos"] else live).append(c)
        done.sort(key=lambda c: -c["lm"])
        if not live or (done and live[0]["lm"] < done[0]["lm"]):      # 点数は下がる一方なので、1位に届かなくなったら終わり
            break
        out, cache = _step(model, out, cache, live, device)
    best = (done or live)[0]
    return best["ids"], best["lm"]


@torch.no_grad()
def decode_reading_first(model, tok, feats: list[np.ndarray], device: str = "cpu", beams: int = 8, alpha: float = 0.0,
                         n_read: int = 8, sbeams: int = 4, max_new: int = 80, memo: dict | None = None) -> list[dict]:
    """1文を復号して、読みの違う候補を最大 n_read 件返す（読みの点数の高い順）。

    各候補は {reading, surface, lm_read, ctc, lm_surf, total, joint}。total = lm_read + α·ctc、joint = total + lm_surf。
    memo を渡すと、段 2 の結果（読みのトークン列 → 文）を覚えておく（同じ文を α を変えて復号するときに使い回す）。
    """
    x, lens = pad_feats(feats)
    x, lens = x.to(device), lens.to(device)
    strokes, texts = model.encode_strokes(x, lens)
    pre = model.prefix(strokes, model.ctc_text_ids(texts) if model.hybrid else None)
    guide = None
    if alpha > 0:
        lp, ol = model.encoder(x, lens)
        lp = lp.float().cpu().numpy()
        guide = CTCGuide([lp[j, : int(ol[j])] for j in range(len(feats))])
    eos = model.eos_id

    # 段 1：読みだけを探す
    live = [{"ids": [], "lm": 0.0, "total": 0.0}]
    done: dict[str, dict] = {}                              # 読み → いちばん点数の高い候補
    out = model.lm(inputs_embeds=pre[None], use_cache=True)
    cache = out.past_key_values
    for _ in range(max_new):
        logp = out.logits[:, -1].float().log_softmax(-1).cpu()
        top = logp.topk(beams, -1)
        cands = []
        for b, h in enumerate(live):
            for v, t in zip(top.values[b].tolist(), top.indices[b].tolist()):
                lm = h["lm"] + v
                ids = h["ids"] if t == eos else h["ids"] + [t]
                r, _, fin = split_text(tok.decode(ids, clean_up_tokenization_spaces=False))
                end = fin or t == eos                         # 区切りの記号を書いた（または、書かずに終わった）
                ctc = guide.score(r, end) if guide else 0.0
                cands.append({"ids": ids, "lm": lm, "ctc": ctc, "total": lm + alpha * ctc, "end": end, "eos": t == eos, "reading": r, "parent": b})
        cands.sort(key=lambda c: -c["total"])
        live = []
        for c in cands[:beams]:
            if c["end"]:
                if c["reading"] not in done or c["total"] > done[c["reading"]]["total"]:
                    done[c["reading"]] = c
            else:
                live.append(c)
        ranked = sorted(done.values(), key=lambda c: -c["total"])
        if not live or (len(ranked) >= n_read and live[0]["total"] < ranked[n_read - 1]["total"]):
            break
        out, cache = _step(model, out, cache, live, device)
    ranked = sorted(done.values(), key=lambda c: -c["total"])[:n_read]
    if not ranked:                                          # 読みを書き終えた候補がない（長すぎる）ときは、途中のものを返す
        ranked = [dict(c, end=True, eos=True) for c in live[:n_read]]

    # 段 2：読みごとに文を付ける
    res = []
    for c in ranked:
        key = tuple(c["ids"]) + ((-1,) if c["eos"] else ())
        if memo is not None and key in memo:
            s_ids, s_lm = memo[key]
        elif c["eos"]:                                      # 区切りの記号を書かずに終わった：文はなし
            s_ids, s_lm = [], 0.0
        else:
            s_ids, s_lm = _surface_beam(model, tok, pre, c["ids"], device, sbeams, max_new)
        if memo is not None:
            memo[key] = (s_ids, s_lm)
        _, surface, _ = split_text(tok.decode(c["ids"] + s_ids, clean_up_tokenization_spaces=False))
        res.append({"reading": c["reading"], "surface": surface, "lm_read": c["lm"], "ctc": c["ctc"], "lm_surf": s_lm,
                    "total": c["total"], "joint": c["total"] + s_lm})
    return res


def rank(cands: list[dict], by: str = "read") -> list[dict]:
    return sorted(cands, key=lambda c: -(c["total"] if by == "read" else c["joint"]))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import jaconv

    from decode import beam_decode
    from eval_llm import load, load_sentence_trials
    from feats import featurize

    ckpt = Path(sys.argv[1] if len(sys.argv) > 1 else "results/llm_s3_small_en_mix_rw_fix.pt")
    dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
    model, tok = load(ckpt, dev)
    for _, s, trajs in load_sentence_trials()[2:4]:
        feats = [featurize(t) for t in trajs]
        gold = jaconv.hira2kata("".join(c["reading"] for c in s["chunks"]))
        print("正解:", gold, "／", s["surface"])
        for c in beam_decode(model, tok, feats, dev, beams=8, alpha=0.5, nbest=8):
            print(f"  これまで  {c['total']:8.2f}  {c['reading']} ／ {c['surface']}")
        for c in decode_reading_first(model, tok, feats, dev, beams=8, alpha=0.5):
            print(f"  読みが先  {c['total']:8.2f} (＋文 {c['lm_surf']:6.2f})  {c['reading']} ／ {c['surface']}")
