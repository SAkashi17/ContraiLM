"""なぞり→文モデルの事前検証の評価（研究計画書 15.8）。

  python eval_llm.py --ckpt results/llm_s3_small.pt   → results/<ckpt名>_eval.json と画面への要約

1. 合成の評価用の文（学習に使っていない 800 文。うち 400 文は最小対の語を含む）
   - 止まりの条件を3通りにした軌跡で測る：いつもの合成（止まる・減速・何もしない が混ざる）／止まりなし／必ず止まる
   - 読みの完全一致、漢字かな交じり文の完全一致、読みの文字誤り率
   - 最小対の語を含む文では、「組のもう一方の語に置き換えた読み」を出した割合（取り違え）も数える
   - 反実仮想：同じ軌跡から止まりの特徴だけを消した入力（no_dwell）でも測る
   - 入力を見ているかの検査：別の文の軌跡を入れたとき、出力がどちらの文に一致するか
2. P01 の実データ（単語モード 217 回、うち最小対 117 回）
   - 貪欲法で出した読みの完全一致（1位）。最小対の 1位（方法A は 59.8%、CTC＋頻度は 45.3%）
   - 組の2語のどちらの読みの尤度が高いか（長短の判定。方法A は 62.4%）
   - 止まりの特徴を消した入力（no_dwell）でも同じものを測る
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jaconv
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
from encoder import Corpus  # noqa: E402
from eval_encoder import load_trials  # noqa: E402
from feats import featurize  # noqa: E402
from swipe_llm import SEP_OUT, build_model, resolve_encoder, synth_sentence  # noqa: E402
from synth2 import ALWAYS_PAUSE, NO_DWELL, DwellConfig  # noqa: E402
from wordlist import PAIRS  # noqa: E402
from encoder import greedy, pad_len  # noqa: E402
from kana_romaji import kana_to_romaji  # noqa: E402


def cer(a: str, b: str) -> float:
    d = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return d[len(b)] / max(len(b), 1)


def split_output(text: str):
    if SEP_OUT in text:
        r, s = text.split(SEP_OUT, 1)
        return r, s
    return text, ""


def load(ckpt: Path, device: str, encoder: Path | None = None):
    """encoder を渡すと、学習のときとは別の読み取り部に差し替える（つなぎ部と LoRA は学習し直さない）。"""
    ck = torch.load(ckpt, map_location="cpu")
    model, tok = build_model(encoder or resolve_encoder(ck["encoder"]), ck["size"], lora=ck["lora"], r=ck.get("lora_r", 16),
                             hybrid=ck.get("hybrid", False))
    if (ck.get("args") or {}).get("proj", "plain") != "plain":     # つなぎ部の出口で大きさをそろえたモデル（train_llm.py --proj、projnorm.py）
        from projnorm import apply_proj
        apply_proj(model, ck["args"]["proj"])
    if (ck.get("args") or {}).get("lead", "none") != "none":       # 文の先頭に決まった記号を置いたモデル（train_llm.py --lead、projnorm.py）
        from projnorm import apply_lead
        apply_lead(model, ck["args"]["lead"])
    model.load_state_dict(ck["trainable"], strict=False)
    return model.to(device).eval(), tok


def pair_swap(sent: dict) -> str | None:
    """文の読みのうち、最小対の語を組のもう一方に置き換えた読み（カタカナ）。"""
    other = {a: b for a, b, _ in PAIRS} | {b: a for a, b, _ in PAIRS}
    reading = "".join(c["reading"] for c in sent["chunks"])
    for w in sent.get("pair_words", []):
        if w in reading and w in other:
            return jaconv.hira2kata(reading.replace(w, other[w], 1))
    return None


def eval_synth(model, tok, device, n_limit=None):
    test = Corpus("test").sents[: n_limit or None]
    conds = {"mixed": DwellConfig(), "no_dwell_synth": NO_DWELL, "always_pause": ALWAYS_PAUSE}
    out = {}
    for cname, cfg in conds.items():
        rng = np.random.default_rng(99)
        trajs = [synth_sentence(s, rng, dwell=cfg) for s in test]
        for feat_mode in (("dwell", "no_dwell_feat") if cname == "mixed" else ("dwell",)):
            st = {"read_exact": 0, "surf_exact": 0, "read_cer": 0.0, "n": 0,
                  "pair_n": 0, "pair_exact": 0, "pair_swapped": 0, "gen_n": 0, "gen_exact": 0}
            for s, tr in zip(test, trajs):
                feats = [featurize(t, no_dwell=feat_mode == "no_dwell_feat") for t in tr]
                text = tok.decode(model.generate(feats, device=device))
                r, surf = split_output(text)
                gold_r = jaconv.hira2kata("".join(c["reading"] for c in s["chunks"]))
                ok = r == gold_r
                st["read_exact"] += ok; st["surf_exact"] += surf == s["surface"]
                st["read_cer"] += cer(r, gold_r); st["n"] += 1
                sw = pair_swap(s)
                if s["pair_words"] and sw:
                    st["pair_n"] += 1; st["pair_exact"] += ok; st["pair_swapped"] += r == sw
                else:
                    st["gen_n"] += 1; st["gen_exact"] += ok
            key = f"{cname}/{feat_mode}"
            out[key] = {k: (v / st["n"] if k in ("read_exact", "surf_exact", "read_cer") else v) for k, v in st.items()}
            out[key]["pair_acc"] = st["pair_exact"] / max(st["pair_n"], 1)
            out[key]["pair_swap_rate"] = st["pair_swapped"] / max(st["pair_n"], 1)
            out[key]["general_acc"] = st["gen_exact"] / max(st["gen_n"], 1)
            print(f"  合成 {key:28s} 読み一致 {out[key]['read_exact']:.1%}  文一致 {out[key]['surf_exact']:.1%}  "
                  f"読みCER {out[key]['read_cer']:.3f}  最小対の文 {out[key]['pair_acc']:.1%}"
                  f"（取り違え {out[key]['pair_swap_rate']:.1%}）  一般の文 {out[key]['general_acc']:.1%}", flush=True)
    # 入力を見ているか：別の文の軌跡を入れる
    rng = np.random.default_rng(3)
    trajs = [synth_sentence(s, rng) for s in test]
    perm = np.roll(np.arange(len(test)), 1)
    follow_input, follow_orig, n = 0, 0, 0
    for i, j in enumerate(perm[:200]):
        r, _ = split_output(tok.decode(model.generate([featurize(t) for t in trajs[j]], device=device)))
        follow_input += r == jaconv.hira2kata("".join(c["reading"] for c in test[j]["chunks"]))
        follow_orig += r == jaconv.hira2kata("".join(c["reading"] for c in test[i]["chunks"]))
        n += 1
    out["swap_input"] = {"matches_input_sentence": follow_input / n, "matches_original_slot": follow_orig / n, "n": n}
    print(f"  別の文の軌跡を入れたとき：入れた軌跡の文に一致 {follow_input / n:.1%}、元の文に一致 {follow_orig / n:.1%}")
    return out


def eval_real(model, tok, device, limit=0):
    trials = load_trials()
    if limit:
        trials = [t for t in trials if t['pair_id'] is not None][:limit] + [t for t in trials if t['pair_id'] is None][:limit]
    out = {}
    for feat_mode in ("dwell", "no_dwell_feat"):
        st = {"all": [0, 0], "pair": [0, 0], "forced": [0, 0], "nonpair": [0, 0], "forced_long": [0, 0],
              "forced_short": [0, 0], "pair_long": [0, 0], "pair_short": [0, 0]}
        by_type: dict[str, list[int]] = {}
        for r in trials:
            feats = [featurize(np.asarray(r["points"], dtype=float), no_dwell=feat_mode == "no_dwell_feat")]
            pred, _ = split_output(tok.decode(model.generate(feats, max_new=40, device=device)))
            gold = jaconv.hira2kata(r["reading"])
            ok = pred == gold
            st["all"][0] += ok; st["all"][1] += 1
            if r["pair_id"] is not None:
                st["pair"][0] += ok; st["pair"][1] += 1
                a, b, _ = PAIRS[r["pair_id"]]
                other = jaconv.hira2kata(b if r["reading"] == a else a)
                cands = [tok(x + SEP_OUT, add_special_tokens=False).input_ids for x in (gold, other)]
                sc = model.score(feats, cands, device=device)
                st["forced"][0] += sc[0] > sc[1]; st["forced"][1] += 1
                side = "long" if len(gold) > len(other) else "short"         # 正解が組の長い方か短い方か
                st[f"forced_{side}"][0] += sc[0] > sc[1]; st[f"forced_{side}"][1] += 1
                st[f"pair_{side}"][0] += ok; st[f"pair_{side}"][1] += 1
                t = by_type.setdefault(r["pair_type"], [0, 0]); t[0] += ok; t[1] += 1
            else:
                st["nonpair"][0] += ok; st["nonpair"][1] += 1
        out[feat_mode] = {k: v[0] / max(v[1], 1) for k, v in st.items()}
        out[feat_mode]["n"] = {k: v[1] for k, v in st.items()}
        out[feat_mode]["pair_by_type"] = {k: v[0] / v[1] for k, v in by_type.items()}
        out[feat_mode]["forced_balanced"] = 0.5 * (out[feat_mode]["forced_long"] + out[feat_mode]["forced_short"])
        o = out[feat_mode]
        print(f"  P01 {feat_mode:14s} 全体 1位 {o['all']:.1%}  最小対 1位 {o['pair']:.1%}  "
              f"組の2語で選ぶ {o['forced']:.1%}（長い方が正解 {o['forced_long']:.1%}・短い方 {o['forced_short']:.1%}）  "
              f"最小対以外 1位 {o['nonpair']:.1%}", flush=True)
    return out


def load_sentence_trials(which: str = "common", traces: Path | None = None):
    """文章モードの実データ：文ごとに、各文節の最後に受理されたなぞりを集める（全文節がそろった文だけ）。
    which で文の組を選ぶ：common（共通の 40 文。既定）／eval2（測るための追加の 100 文）／train（学習用の文）。
    "+" でつなぐと合わせる（例 "common+eval2"）。評価に train を混ぜない。"""
    from eval_encoder import sentence_set
    by_id = sentence_set(which)
    groups: dict = {}
    for p in sorted((traces or HERE.parent / "webapp" / "data" / "traces").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("task") != "sentences" or r["phase"] != "trial" or r["status"] != "accepted":
                continue
            key = (r["pid"], r["session_id"], r["sentence_id"])
            groups.setdefault(key, {})[r["chunk_index"]] = r
    out = []
    for (pid, _, sid), chunks in groups.items():
        s = by_id.get(sid)
        if s is None or len(chunks) != len(s["chunks"]):
            continue
        out.append((pid, s, [np.asarray(chunks[k]["points"], dtype=float) for k in range(len(s["chunks"]))]))
    return out


@torch.no_grad()
def ctc_chunk_reference(model, data, device):
    """比較の基準：読み取り部だけ（辞書なし・greedy）で、文節の綴りをそのまま読み当てられる割合。
    正解の綴りはヘボン式・訓令式のどちらでもよい（参加者の実際の綴りは記録していない）。"""
    enc = model.encoder
    ok, n, ex = 0, 0, []
    for pid, s, trajs in data:
        fs = [featurize(t) for t in trajs]
        lens = torch.tensor([len(f) for f in fs])
        x = torch.zeros(len(fs), pad_len(int(lens.max())), fs[0].shape[1])
        for j, f in enumerate(fs):
            x[j, : len(f)] = torch.as_tensor(f)
        lp, ol = enc(x.to(device), lens.to(device))
        lp = lp.float().cpu()
        for j, c in enumerate(s["chunks"]):
            pred = greedy(lp[j], int(ol[j]))
            golds = {kana_to_romaji(c["reading"], "hepburn"), kana_to_romaji(c["reading"], "kunrei")}
            ok += pred in golds; n += 1
            if len(ex) < 12 and pred not in golds:
                ex.append({"reading": c["reading"], "gold": sorted(golds), "pred": pred})
    print(f"  文章モード 読み取り部だけ（greedy）文節の綴りの一致 {ok / max(n, 1):.1%}（{n} 文節）", flush=True)
    return {"chunk_exact": ok / max(n, 1), "n_chunks": n, "errors": ex}


def eval_real_sentences(model, tok, device):
    """文章モードの実データ。文全体を一度に入れる場合と、文節ごとに別々に入れる場合（文脈なし）を比べる。"""
    data = load_sentence_trials()
    if not data:
        print("  文章モードの実データはまだありません")
        return None
    out = {"ctc_reference": ctc_chunk_reference(model, data, device), "examples": []}
    for mode in ("whole/dwell", "whole/no_dwell_feat", "per_chunk/dwell"):
        st = {"read_exact": 0, "surf_exact": 0, "read_cer": 0.0, "n": 0, "pair_n": 0, "pair_exact": 0, "pair_swapped": 0}
        for pid, s, trajs in data:
            nd = mode.endswith("no_dwell_feat")
            feats = [featurize(t, no_dwell=nd) for t in trajs]
            if mode.startswith("whole"):
                r, surf = split_output(tok.decode(model.generate(feats, device=device)))
            else:
                parts = [split_output(tok.decode(model.generate([f], max_new=40, device=device))) for f in feats]
                r, surf = "".join(a for a, _ in parts), "".join(b for _, b in parts)
            gold = jaconv.hira2kata("".join(c["reading"] for c in s["chunks"]))
            ok = r == gold
            if mode == "whole/dwell":
                out["examples"].append({"pid": pid, "id": s["id"], "gold_surface": s["surface"], "pred_surface": surf,
                                        "gold_reading": gold, "pred_reading": r, "pair_words": s["pair_words"]})
            st["read_exact"] += ok; st["surf_exact"] += surf == s["surface"]; st["read_cer"] += cer(r, gold); st["n"] += 1
            sw = pair_swap(s)
            if s["pair_words"] and sw:
                st["pair_n"] += 1; st["pair_exact"] += ok; st["pair_swapped"] += r == sw
        n = max(st["n"], 1)
        out[mode] = {"read_exact": st["read_exact"] / n, "surf_exact": st["surf_exact"] / n, "read_cer": st["read_cer"] / n,
                     "pair_acc": st["pair_exact"] / max(st["pair_n"], 1), "pair_swap_rate": st["pair_swapped"] / max(st["pair_n"], 1),
                     "n": st["n"], "pair_n": st["pair_n"]}
        o = out[mode]
        print(f"  文章モード {mode:22s} 読み一致 {o['read_exact']:.1%}  文一致 {o['surf_exact']:.1%}  読みCER {o['read_cer']:.3f}  "
              f"最小対の文 {o['pair_acc']:.1%}（取り違え {o['pair_swap_rate']:.1%}、{o['pair_n']}文）  全{o['n']}文", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=0, help="合成の評価文の数を絞る（0 = 全部）")
    ap.add_argument("--skip_synth", action="store_true")
    ap.add_argument("--device", default="")
    ap.add_argument("--real_limit", type=int, default=0)
    ap.add_argument("--only_sentences", action="store_true",
                    help="文章モードの実データだけを測り、<名前>_sentences_eval.json に書く（ほかの結果を上書きしない）")
    ap.add_argument("--encoder", default="",
                    help="読み取り部を差し替える（--only_sentences のときだけ。結果は <名前>__<読み取り部>_sentences_eval.json）")
    args = ap.parse_args()
    assert not args.encoder or args.only_sentences
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(Path(args.ckpt), device, Path(args.encoder) if args.encoder else None)
    t0 = time.time()
    if args.only_sentences:
        res = {"ckpt": args.ckpt, "encoder": args.encoder, "real_sentences": eval_real_sentences(model, tok, device), "seconds": None}
        res["seconds"] = time.time() - t0
        stem = Path(args.ckpt).stem + (f"__{Path(args.encoder).stem}" if args.encoder else "")
        out = HERE / "results" / f"{stem}_sentences_eval.json"
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("書き出し:", out)
        return
    res = {"ckpt": args.ckpt}
    print("P01 の実データ", flush=True)
    res["real_P01"] = eval_real(model, tok, device, args.real_limit)
    print("文章モードの実データ", flush=True)
    res["real_sentences"] = eval_real_sentences(model, tok, device)
    if not args.skip_synth:
        print("合成の評価用の文", flush=True)
        res["synth"] = eval_synth(model, tok, device, args.limit)
    res["seconds"] = time.time() - t0
    out = HERE / "results" / f"{Path(args.ckpt).stem}_eval.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("書き出し:", out)


if __name__ == "__main__":
    main()
