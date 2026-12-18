"""カスケード型を、文で測る（一体型と比べる相手。研究計画書 15.5 の B3・B4）。

  1. 文節ごとに、読み取り部（CTC）＋文節の辞書で候補を出す
       辞書 = 学習用の文に出てくる文節（約 8 万種類）と単語 1 万語。辞書にない文節のために、CTC の貪欲解がかなに直せるときは、それも候補に足す
  2. 文節の候補を組み合わせて、文の読みの候補を N 件作る
       点数は「CTC の対数尤度 ＋ λ·log P(文節 | 前の文節)」。P は、学習用の文で数えた文節の 2-gram と 1-gram を混ぜたもの（混ぜる割合 b）
  3. それぞれを zenz（もとの重み。LoRA なし）でかな漢字変換し、変換の対数尤度を重み w で足して並べ直す
  λ・b・w は合成の文（評価用の後ろ 100 文）で決める。実データは見ない。
    B3（言語モデルつきのカスケード）: w = 0。LLM は 1位の読みを変換するだけで、選ぶのには使わない
    B4（並べ直し）         : w > 0。LLM の変換の確からしさで、読みの候補を選び直す

  python eval_cascade.py --encoder results/enc_en_mix_rw.pt --compare results/llm_s3_small_enmix_long__enc_en_mix_rw_decode.json
  → results/<読み取り部名>_cascade.json, _cascade.md
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import math
import sys
import time
from pathlib import Path

import jaconv
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "decoder"))
from compare_encoders import mcnemar  # noqa: E402
from decode import CTCPrefix, SYM_ID  # noqa: E402
from encoder import Corpus, load_encoder  # noqa: E402
from eval_ctc import CTCLexiconDecoder  # noqa: E402
from eval_llm import cer, load_sentence_trials  # noqa: E402
from finetune_real import predict  # noqa: E402
from kana_romaji import _BASE, _SMALL_VOWEL_COMBOS, _SMALL_VOWEL_COMBOS_KUN, _SMALL_Y, _VOWELS, _YOON_HEP, _YOON_KUN, _YOON_ROWS, kana_to_romaji  # noqa: E402
from lexicon import Entry  # noqa: E402
from swipe_llm import PROMPT, SEP_OUT, ZENZ, load_tokenizer, synth_sentence  # noqa: E402
from synth2 import DwellConfig  # noqa: E402

R = HERE / "results"
K, N = 8, 20                                    # 文節ごとの候補の数、文の読みの候補の数
LAMS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
BIGS = [0.0, 0.7]                               # 2-gram を混ぜる割合（0 は 1-gram だけ）
WS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]


# ---- ローマ字 → かな（辞書にない文節のため）
def _table() -> dict:
    t = {}
    for style in ("hepburn", "kunrei"):
        units = [k for k in _BASE if len(_BASE[k]) <= 3 and not _BASE[k].startswith("x")]
        units += [c + y for c in list(_YOON_ROWS) + list(_YOON_HEP) for y in _SMALL_Y]
        units += list(_SMALL_VOWEL_COMBOS) + list(_SMALL_VOWEL_COMBOS_KUN)
        for u in units:
            t.setdefault(kana_to_romaji(u, style), u)
    return t


ROMA = _table()


def romaji_to_kana(s: str) -> str | None:
    """IME の綴り（このプロジェクトの規則。ん は 母音・y・n・語末の前で nn）→ ひらがな。直せなければ None。"""
    out, i = [], 0
    while i < len(s):
        c = s[i]
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if c == "-":
            out.append("ー"); i += 1; continue
        if c == "n" and (nxt == "n" or nxt == "" or (nxt not in _VOWELS and nxt != "y")):
            out.append("ん"); i += 2 if nxt == "n" else 1; continue
        if c == nxt and c not in _VOWELS and c != "n":
            out.append("っ"); i += 1; continue
        for L in (4, 3, 2, 1):
            if s[i:i + L] in ROMA:
                out.append(ROMA[s[i:i + L]]); i += L; break
        else:
            return None
    return "".join(out)


# ---- 文節の辞書と候補
def build_lexicon():
    corpus = Corpus("train")
    cnt, sp, big, ctx = collections.Counter(), {}, collections.Counter(), collections.Counter()
    for s in corpus.sents:
        prev = ""                                         # 文頭
        for c in s["chunks"]:
            cnt[c["reading"]] += 1; sp[c["reading"]] = (c["hepburn"], c["kunrei"])
            big[(prev, c["reading"])] += 1; ctx[prev] += 1; prev = c["reading"]
    for w in corpus.words:                                # 文節としては出てこない単語（1語だけの入力のため）
        c = w["chunks"][0]
        if c["reading"] not in cnt:
            cnt[c["reading"]] = 0.5; sp[c["reading"]] = (c["hepburn"], c["kunrei"])
    entries = [Entry(r, float(n), {"hepburn": sp[r][0], "kunrei": sp[r][1]}) for r, n in cnt.items()]
    return entries, {e.reading: i for i, e in enumerate(entries)}, (big, ctx)


def loglik(dec, lp, idx, step=4000):
    return np.concatenate([dec.loglik(lp, idx[k:k + step]) for k in range(0, len(idx), step)])


def chunk_cands(dec, index, lp, traj, greedy: str):
    """1文節の候補 [(読み, CTC の対数尤度, log P(文節))]。λ のどの値でも上位 K に入るものを集める。"""
    idx = dec.candidates(traj)
    ll = loglik(dec, lp, idx)
    best = np.full(len(dec.entries), -np.inf)
    np.maximum.at(best, dec.owner[idx], ll)
    ent = np.nonzero(best > -np.inf)[0]
    keep = set()
    for lam in LAMS:
        sc = best[ent] + lam * dec.log_prior[ent]
        keep.update(ent[np.argsort(-sc)[:K]].tolist())
    out = [(dec.entries[i].reading, float(best[i]), float(dec.log_prior[i])) for i in keep]
    kana = romaji_to_kana(greedy) if greedy and all(c in SYM_ID for c in greedy) else None
    if kana and kana not in index:                        # 辞書にない読み。出現 0.5 回ぶんの確率を与える
        out.append((kana, CTCPrefix(lp.numpy()).full(greedy), float(dec.log_prior.min() + math.log(0.5))))
    return out


def nbest(cands, lam: float, b: float = 0.0, lm=None, n: int = N):
    """文節の候補を組み合わせた、文の読みの候補 [(点数, 読み)]（点数の高い順）。b > 0 なら文節の 2-gram も使う。"""
    beams = [(0.0, "", "")]                               # (点数, ここまでの読み, 直前の文節)
    for cs in cands:
        top = heapq.nlargest(K, [(ll + lam * pr, r, ll, pr) for r, ll, pr in cs])
        merged: dict = {}
        for s0, r0, prev in beams:
            for s, r, ll, pr in top:
                if b > 0:
                    p2 = lm[0].get((prev, r), 0) / lm[1][prev] if lm[1].get(prev) else 0.0
                    s = ll + lam * math.log(b * p2 + (1 - b) * math.exp(pr))
                key = (r0 + r, r)
                merged[key] = max(merged.get(key, -np.inf), s0 + s)
        beams = heapq.nlargest(n, [(s, k[0], k[1]) for k, s in merged.items()])
    out: dict = {}
    for s, r, _ in beams:
        out[r] = max(out.get(r, -np.inf), s)
    return heapq.nlargest(n, [(s, r) for r, s in out.items()])


# ---- zenz でのかな漢字変換
class Converter:
    def __init__(self):
        from transformers import GPT2LMHeadModel
        self.tok = load_tokenizer("small")
        self.lm = GPT2LMHeadModel.from_pretrained(ZENZ["small"], torch_dtype=torch.float32).eval()
        self.eos = self.tok.eos_token_id
        self.memo: dict = {}

    @torch.no_grad()
    def convert(self, readings: list[str]):
        """ひらがなの読み → [(変換結果, 変換の対数尤度)]。同じ長さの入力をまとめて貪欲に生成する。"""
        todo = [r for r in dict.fromkeys(readings) if r not in self.memo]
        groups = collections.defaultdict(list)
        for r in todo:
            ids = self.tok(PROMPT + jaconv.hira2kata(r) + SEP_OUT, add_special_tokens=False).input_ids
            groups[len(ids)].append((r, ids))
        for L, items in groups.items():
            out = self.lm(input_ids=torch.tensor([ids for _, ids in items]), use_cache=True)
            B = len(items)
            alive, score, gen = np.ones(B, bool), np.zeros(B), [[] for _ in range(B)]
            for _ in range(L + 8):
                logp = out.logits[:, -1].log_softmax(-1)
                val, nxt = logp.max(-1)
                for b in range(B):
                    if alive[b]:
                        score[b] += float(val[b])
                        if int(nxt[b]) == self.eos:
                            alive[b] = False
                        else:
                            gen[b].append(int(nxt[b]))
                if not alive.any():
                    break
                out = self.lm(input_ids=nxt[:, None], past_key_values=out.past_key_values, use_cache=True)
            for b, (r, _) in enumerate(items):
                self.memo[r] = (self.tok.decode(gen[b], clean_up_tokenization_spaces=False), float(score[b]))
        return [self.memo[r] for r in readings]


def decode_sentences(enc, dec, index, items):
    """items: [(文節ごとの軌跡, 正解の読み（カタカナ）, 正解の文)] → 文ごとの、文節の候補のリスト。"""
    out = []
    for trajs, _, _ in items:
        greedy, lps = predict(enc, trajs, "cpu")
        out.append([chunk_cands(dec, index, lp, t, g) for lp, t, g in zip(lps, trajs, greedy)])
    return out


def run(conv, lm, cands_all, items, lam, b, w):
    rows = []
    for cands, (_, gold_r, gold_s) in zip(cands_all, items):
        nb = nbest(cands, lam, b, lm)
        cv = conv.convert([r for _, r in nb])
        order = sorted(range(len(nb)), key=lambda i: -(nb[i][0] + w * cv[i][1]))[:3]
        top = [(jaconv.hira2kata(nb[i][1]), cv[i][0]) for i in order]
        rows.append({"read": top[0][0] == gold_r, "surf": top[0][1] == gold_s, "cer": float(cer(top[0][0], gold_r)),
                     "read3": any(r == gold_r for r, _ in top), "surf3": any(s == gold_s for _, s in top),
                     "oracle": any(jaconv.hira2kata(r) == gold_r for _, r in nb), "pred": top[0][1], "cands": [s for _, s in top]})
    return rows


def summ(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("read", "surf", "cer", "read3", "surf3", "oracle")} | {"n": len(rows)}


def line(label, o):
    return f"| {label} | {o['read']:.1%} | {o['surf']:.1%} | {o['cer']:.3f} | {o['read3']:.1%} | {o['surf3']:.1%} | {o['oracle']:.1%} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--compare", default="", help="一体型の結果（eval_decode.py の json）。実データで対応のある比較をする")
    ap.add_argument("--n_dev", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731
    enc = load_encoder(Path(args.encoder))
    entries, index, lm = build_lexicon()
    dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
    conv = Converter()
    name = Path(args.encoder).stem
    log(f"文節の辞書 {len(entries)} 種類")

    sents = Corpus("test").sents
    rng = np.random.default_rng(99)                       # eval_llm.py・eval_decode.py と同じ軌跡
    synth = [(synth_sentence(s, rng, dwell=DwellConfig()), jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for s in sents]
    dev, test = synth[len(synth) - args.n_dev:], synth[: args.n_test]
    data = load_sentence_trials()
    real = [(trajs, jaconv.hira2kata("".join(c["reading"] for c in s["chunks"])), s["surface"]) for _, s, trajs in data]

    res = {"encoder": args.encoder, "K": K, "N": N, "lexicon": len(entries), "dev": {}}
    cd = decode_sentences(enc, dec, index, dev); log("合成（重みを決める文）の候補を作った")
    grid = [(lam, b, w) for lam in LAMS for b in BIGS for w in WS if not (lam == 0 and b > 0)]
    for lam, b, w in grid:
        res["dev"][f"{lam},{b},{w}"] = summ(run(conv, lm, cd, dev, lam, b, w))
    for lam in LAMS:
        for b in BIGS:
            if not (lam == 0 and b > 0):
                log(f"λ={lam} b={b}: " + "  ".join(f"w={w} {res['dev'][f'{lam},{b},{w}']['read']:.0%}" for w in WS))
    key = lambda g: (res["dev"][f"{g[0]},{g[1]},{g[2]}"]["read"], -res["dev"][f"{g[0]},{g[1]},{g[2]}"]["cer"])   # noqa: E731
    g1 = max((g for g in grid if g[1] == 0 and g[2] == 0), key=key)      # 1-gram だけ、LLM は変換だけ
    g3 = max((g for g in grid if g[2] == 0), key=key)                    # 2-gram まで、LLM は変換だけ
    g4 = max((g for g in grid if g[2] > 0), key=key)                     # LLM で並べ直す
    res["params"] = {"b2": g1, "b3": g3, "b4": g4}
    methods = [(f"文節の辞書だけ（λ={g1[0]}）", *g1), (f"B3 ＋文節の 2-gram（λ={g3[0]}、b={g3[1]}）", *g3), (f"B4 ＋LLM で並べ直す（λ={g4[0]}、b={g4[1]}、w={g4[2]}）", *g4)]
    log(f"→ {[m[0] for m in methods]}")

    head = ["| 方法 | 読みの一致（1位） | 文の一致（1位） | 読みの文字誤り率 | 上位3件に正解の読み | 上位3件に正解の文 | 候補 20 件に正解の読み |", "|---|---|---|---|---|---|---|"]
    md = [f"# カスケード型を文で測る（読み取り部 {name}）", "",
          f"文節の辞書 {len(entries)} 種類。文節ごとの候補 {K} 件、文の読みの候補 {N} 件。λ（言語モデルの重み）・b（2-gram を混ぜる割合）・w（LLM の重み）は合成の {len(dev)} 文で決めた。", "",
          "合成の文（重みを決める文）での読みの一致", "", "| λ, b＼w | " + " | ".join(str(w) for w in WS) + " |", "|---|" + "---|" * len(WS)]
    md += [f"| {lam}, {b} | " + " | ".join(f"{res['dev'][f'{lam},{b},{w}']['read']:.1%}" for w in WS) + " |" for lam in LAMS for b in BIGS if not (lam == 0 and b > 0)]
    for title, items, tag in ((f"合成の文（{len(test)} 文）", test, "synth_test"), (f"文章モードの実データ（{len(real)} 文）", real, "real")):
        if not items:
            continue
        cs = decode_sentences(enc, dec, index, items)
        md += ["", f"## {title}", ""] + head
        res[tag], res[tag + "_rows"] = {}, {}
        for label, lam, b, w in methods:
            rows = run(conv, lm, cs, items, lam, b, w)
            res[tag][label] = summ(rows); res[tag + "_rows"][label] = rows
            md.append(line(label, res[tag][label])); log(tag, md[-1])
        if tag == "real":
            res["real_grid"] = {f"{lam},{b},{w}": summ(run(conv, lm, cs, items, lam, b, w)) for lam, b, w in grid}
            md += ["", "（参考）実データでの読みの一致。実データを見て重みを選ぶのは後知恵なので、主な結果には使わない", "",
                   "| λ, b＼w | " + " | ".join(str(w) for w in WS) + " |", "|---|" + "---|" * len(WS)]
            md += [f"| {lam}, {b} | " + " | ".join(f"{res['real_grid'][f'{lam},{b},{w}']['read']:.1%}" for w in WS) + " |" for lam in LAMS for b in BIGS if not (lam == 0 and b > 0)]
            if args.compare:
                other = json.loads(Path(args.compare).read_text(encoding="utf-8"))["real_rows"]
                oname = next(k for k in other if k.startswith("ビーム探索＋CTC"))
                md += ["", f"一体型（{Path(args.compare).stem}、{oname}）との比較（読みの一致。＋は一体型だけ当たった文）", ""]
                res["vs_e2e"] = {}
                for label, *_ in methods:
                    a, b = res["real_rows"][label], other[oname]
                    v = mcnemar([r["read"] for r in a], [r["read"] for r in b])
                    lower = [x["cer"] > y["cer"] for x, y in zip(a, b)]; higher = [x["cer"] < y["cer"] for x, y in zip(a, b)]
                    res["vs_e2e"][label] = {"read": v, "e2e_cer_lower": int(sum(lower)), "e2e_cer_higher": int(sum(higher)), "sign_p": mcnemar(higher, lower)["p"],
                                            "e2e_read": float(np.mean([r["read"] for r in b])), "e2e_cer": float(np.mean([r["cer"] for r in b]))}
                    md.append(f"- {label}: +{v['only_new']}／−{v['only_base']}（p={v['p']:.3f}）。一体型の方が文字誤り率が低い文 {sum(lower)}／高い文 {sum(higher)}（p={res['vs_e2e'][label]['sign_p']:.3f}）")
            last = methods[-1][0]
            md += ["", f"文ごとの出力（正解 → {last} の上位3件。○ は 1位の読みが正解）", ""]
            for (_, s, _), r in zip(data, res["real_rows"][last]):
                md.append(f"- {'○' if r['read'] else '　'} {s['surface']} → {'、'.join(r['cands'])}")
    res["seconds"] = time.time() - t0
    (R / f"{name}_cascade.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (R / f"{name}_cascade.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("書き出し:", R / f"{name}_cascade.md")


if __name__ == "__main__":
    main()
