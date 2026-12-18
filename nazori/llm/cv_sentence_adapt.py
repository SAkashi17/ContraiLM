"""文章モードの本物のなぞりで読み取り部を追加学習すると、同じ人の「ほかの文」で良くなるか（文ごとの交差検証）。

  40 文を 5 つに分ける。4/5 の文の文節（なぞりが途中で切れた文節は除く）を、単語モードの 217 件に足して、
  読み取り部（enc_en_mix）を追加学習する。残り 1/5 の文で測る。5 回くり返すと、40 文すべてを「学習に使っていない文」として測れる。

  比べる相手（対照）は、単語モードだけで、同じステップ数だけ追加学習した読み取り部。
    ・学習率・バッチ・本物を混ぜる割合・乱数は finetune_real.py と同じ（50 ステップの対照が、いまの enc_en_mix_rw と同じ手順）。
    ・ステップ数は 50・100・200 をすべて報告する（測る文を見て選ばない）。対照も同じステップ数にそろえる。

  測るもの
    ・読み取り部だけ（辞書なし・greedy）：測る文の文節（切れていないもの）の、綴りの一致と文字誤り率
    ・一体型（--ckpt のなぞり→文モデルの読み取り部だけを差し替える。つなぎ部と LoRA は学習し直さない）：ビーム探索＋CTC の読みの一致

  同じ人（P01）・同じ日の中での確認。ほかの人に効くかは分からない。

  python cv_sentence_adapt.py
  → results/cv_sentence_adapt.json, .md
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jaconv
import numpy as np
import torch
from torch.utils.data import DataLoader

from compare_encoders import mcnemar
from decode import beam_decode
from encoder import MAX_FRAMES, MixSamples, augment, collate, load_encoder
from eval_encoder import load_trials, spellings
from eval_llm import cer, load, load_sentence_trials
from feats import encode_raw, featurize
from finetune_real import predict, set_targets

HERE = Path(__file__).resolve().parent
R = HERE / "results"


def train_ckpts(args, items, marks, device, seed=0):
    """finetune_real.finetune と同じ追加学習。marks のステップで、重みを控えておく。"""
    torch.manual_seed(seed)
    model = load_encoder(Path(args.init)).to(device).train()
    rng = np.random.default_rng(seed)
    replay = iter(DataLoader(MixSamples(seed=seed + 50, p_futo=0.5), batch_size=None, num_workers=args.workers))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    n_real = round(args.batch * args.p_real)
    out = {}
    for step in range(1, max(marks) + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / 20)
        real = [items[i] for i in rng.integers(len(items), size=n_real)]
        batch = [(featurize(augment(it["traj"], rng)), encode_raw(it["target"])) for it in real]
        batch = [b for b in batch if len(b[0]) <= MAX_FRAMES] + [next(replay) for _ in range(args.batch - n_real)]
        x, lens, y, tl = collate(batch)
        lp, ol = model(x.to(device), lens.to(device))
        loss = ctc(lp.transpose(0, 1).float().cpu(), y, ol.cpu(), tl)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device == "mps" and step % 50 == 0:
            torch.mps.empty_cache()
        if step in marks:
            out[step] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del replay
    return out


def sign(lower: list[bool], higher: list[bool]) -> float:
    return mcnemar(higher, lower)["p"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/llm_s3_small_en_mix_rw_fix.pt")
    ap.add_argument("--init", default="results/enc_en_mix.pt")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--steps", default="50,100,200")
    ap.add_argument("--beams", type=int, default=8)
    ap.add_argument("--p_real", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", default="", help="試運転：2 つの分け方・少ないステップで動かし、結果をこのフォルダに書く")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    marks = [int(s) for s in args.steps.split(",")]
    if args.smoke:
        marks = [3, 6]
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731

    ckpt = Path(args.ckpt)
    alpha = json.loads((R / f"{ckpt.stem}_decode.json").read_text(encoding="utf-8"))["alpha"]
    model, tok = load(ckpt, device)
    own = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}      # 学習のときの読み取り部（enc_en_mix_rw）

    data = load_sentence_trials()
    chk = json.loads((R / "real_sentence_check.json").read_text(encoding="utf-8"))["rows"]
    assert len(chk) == len(data) and all(c["surface"] == s["surface"] for c, (_, s, _) in zip(chk, data))
    sents = []
    for (_, s, trajs), c in zip(data, chk):
        chunks = [{"traj": t, "reading": ch["reading"], "golds": spellings(ch["reading"]), "cut": cc["cut"]}
                  for t, ch, cc in zip(trajs, s["chunks"], c["chunks"])]
        sents.append({"surface": s["surface"], "reading": jaconv.hira2kata("".join(ch["reading"] for ch in s["chunks"])),
                      "chunks": chunks, "feats": [featurize(t) for t in trajs], "complete": c["complete"]})
    words = [{"traj": np.asarray(r["points"], dtype=float), "reading": r["reading"], "golds": spellings(r["reading"])} for r in load_trials()]
    base = load_encoder(Path(args.init)).to(device)
    set_targets(base, words, device)
    for s in sents:
        set_targets(base, s["chunks"], device)
    del base
    order = np.random.default_rng(args.seed).permutation(len(sents))
    folds = [sorted(order[k::args.folds].tolist()) for k in range(args.folds)]
    if args.smoke:
        folds = folds[:2]
    log(f"文 {len(sents)}（文節 {sum(len(s['chunks']) for s in sents)}、うち切れたもの {sum(c['cut'] for s in sents for c in s['chunks'])}）、単語 {len(words)} 件、"
        f"α={alpha}、ステップ {marks}、device={device}")

    def evaluate(state, idx, seen_readings=None):
        """読み取り部を state に差し替えて、idx の文を測る。→ 文ごとの記録と、文節ごとの記録"""
        model.encoder.load_state_dict(state)
        model.encoder.eval()
        srows, crows = {}, {}
        for i in idx:
            s = sents[i]
            ch = [(j, c) for j, c in enumerate(s["chunks"]) if not c["cut"]]
            preds, _ = predict(model.encoder, [c["traj"] for _, c in ch], device)
            model.encoder.eval()                                  # predict は最後に学習モードに戻すので、ここで戻す
            for (j, c), p in zip(ch, preds):
                crows[(i, j)] = {"exact": p in c["golds"], "cer": float(min(cer(p, g) for g in c["golds"])),
                                 "seen": (c["reading"] in seen_readings) if seen_readings is not None else None}
            cands = beam_decode(model, tok, s["feats"], device, beams=args.beams, alpha=alpha, nbest=3)
            srows[i] = {"read": cands[0]["reading"] == s["reading"], "surf": cands[0]["surface"] == s["surface"],
                        "cer": float(cer(cands[0]["reading"], s["reading"])), "read3": any(c["reading"] == s["reading"] for c in cands),
                        "pred": cands[0]["surface"]}
        return srows, crows

    every = list(range(len(sents))) if not args.smoke else sorted(i for f in folds for i in f)
    res = {"args": vars(args), "alpha": alpha, "folds": folds, "marks": marks}
    S, C = {}, {}                                                 # (種類, ステップ) → 文ごと／文節ごとの記録
    S[("own", 0)], C[("own", 0)] = evaluate(own, every)
    log(f"いまの読み取り部（学習のときのもの）: 読みの一致 {np.mean([r['read'] for r in S[('own', 0)].values()]):.1%}")

    ctrl = train_ckpts(args, words, marks, device, seed=args.seed)
    for m in marks:
        S[("ctrl", m)], C[("ctrl", m)] = evaluate(ctrl[m], every)
        log(f"対照（単語だけ）{m} ステップ: 綴りの一致 {np.mean([r['exact'] for r in C[('ctrl', m)].values()]):.1%}  読みの一致 {np.mean([r['read'] for r in S[('ctrl', m)].values()]):.1%}")
    del ctrl
    for m in marks:
        S[("adapt", m)], C[("adapt", m)] = {}, {}
    for k, test in enumerate(folds):
        train = [c for i, s in enumerate(sents) if i not in test for c in s["chunks"] if not c["cut"]]
        seen = {c["reading"] for c in train}
        states = train_ckpts(args, words + train, marks, device, seed=args.seed)
        for m in marks:
            sr, cr = evaluate(states[m], test, seen)
            S[("adapt", m)].update(sr); C[("adapt", m)].update(cr)
        del states
        log(f"分け方 {k + 1}/{len(folds)}: 学習に足した文節 {len(train)}、測る文 {len(test)}  " +
            "  ".join(f"{m}: 読み {sum(S[('adapt', m)][i]['read'] for i in test)}/{len(test)}（対照 {sum(S[('ctrl', m)][i]['read'] for i in test)}）" for m in marks))
    model.encoder.load_state_dict(own)

    comp = [s["complete"] for s in sents]
    md = ["# 文章モードの本物のなぞりで読み取り部を追加学習すると、ほかの文で良くなるか（文ごとの交差検証）", "",
          f"P01 の {len(every)} 文を {len(folds)} つに分け、測る文以外の文節（切れたものは除く）を単語モードの {len(words)} 件に足して、読み取り部を追加学習した。",
          f"対照は、単語モードだけで同じステップ数だけ追加学習した読み取り部。一体型は `{ckpt.stem}` の読み取り部だけを差し替えた（ビーム探索＋CTC、α={alpha}、幅 {args.beams}）。", "",
          "| ステップ | 読み取り部だけ：綴りの一致（対照 → 文章モードを足す） | 文字誤り率 | 一体型：読みの一致（対照 → 文章モードを足す） | なぞりがそろっている文 | 上位3件に正解の読み | 読みの文字誤り率 |",
          "|---|---|---|---|---|---|---|"]
    res["table"] = {}
    for m in marks:
        ck = sorted(C[("adapt", m)])
        a = [C[("ctrl", m)][k]["exact"] for k in ck]; b = [C[("adapt", m)][k]["exact"] for k in ck]
        ca = [C[("ctrl", m)][k]["cer"] for k in ck]; cb = [C[("adapt", m)][k]["cer"] for k in ck]
        v = mcnemar(a, b)
        ps = sign([x > y for x, y in zip(ca, cb)], [x < y for x, y in zip(ca, cb)])
        sa = [S[("ctrl", m)][i] for i in every]; sb = [S[("adapt", m)][i] for i in every]
        vr = mcnemar([r["read"] for r in sa], [r["read"] for r in sb])
        v3 = mcnemar([r["read3"] for r in sa], [r["read3"] for r in sb])
        lo = [x["cer"] > y["cer"] for x, y in zip(sa, sb)]; hi = [x["cer"] < y["cer"] for x, y in zip(sa, sb)]
        nc = sum(comp[i] for i in every)
        seen = [C[("adapt", m)][k]["seen"] for k in ck]
        t = {"n_chunks": len(ck), "chunk_exact": [float(np.mean(a)), float(np.mean(b))], "chunk_mcnemar": v,
             "chunk_cer": [float(np.mean(ca)), float(np.mean(cb))], "chunk_cer_lower": int(sum(x > y for x, y in zip(ca, cb))),
             "chunk_cer_higher": int(sum(x < y for x, y in zip(ca, cb))), "chunk_sign_p": ps,
             "read": [float(np.mean([r["read"] for r in sa])), float(np.mean([r["read"] for r in sb]))], "read_mcnemar": vr,
             "read_complete": [int(sum(r["read"] for r, i in zip(sa, every) if comp[i])), int(sum(r["read"] for r, i in zip(sb, every) if comp[i])), int(nc)],
             "read3": [float(np.mean([r["read3"] for r in sa])), float(np.mean([r["read3"] for r in sb]))], "read3_mcnemar": v3,
             "cer": [float(np.mean([r["cer"] for r in sa])), float(np.mean([r["cer"] for r in sb]))], "cer_lower": int(sum(lo)), "cer_higher": int(sum(hi)), "sign_p": sign(lo, hi),
             "seen": {tag: {"n": int(sum(1 for s in seen if s == flag)),
                            "exact": [float(np.mean([x for x, s in zip(a, seen) if s == flag] or [0])), float(np.mean([x for x, s in zip(b, seen) if s == flag] or [0]))]}
                      for tag, flag in (("seen", True), ("unseen", False))}}
        res["table"][str(m)] = t
        md.append(f"| {m} | {t['chunk_exact'][0]:.1%} → {t['chunk_exact'][1]:.1%}（+{v['only_new']}／−{v['only_base']}、p={v['p']:.3f}） | "
                  f"{t['chunk_cer'][0]:.3f} → {t['chunk_cer'][1]:.3f}（下がった {t['chunk_cer_lower']}／上がった {t['chunk_cer_higher']}、p={ps:.3f}） | "
                  f"{t['read'][0]:.1%} → {t['read'][1]:.1%}（+{vr['only_new']}／−{vr['only_base']}、p={vr['p']:.3f}） | "
                  f"{t['read_complete'][0]} → {t['read_complete'][1]} 文／{nc} 文 | {t['read3'][0]:.1%} → {t['read3'][1]:.1%}（+{v3['only_new']}／−{v3['only_base']}） | "
                  f"{t['cer'][0]:.3f} → {t['cer'][1]:.3f}（下がった {t['cer_lower']}／上がった {t['cer_higher']}、p={t['sign_p']:.3f}） |")
        log(md[-1])
    o = S[("own", 0)]
    res["own"] = {"read": float(np.mean([r["read"] for r in o.values()])), "chunk_exact": float(np.mean([r["exact"] for r in C[("own", 0)].values()])),
                  "chunk_cer": float(np.mean([r["cer"] for r in C[("own", 0)].values()]))}
    md += ["", f"- 参考：いまの読み取り部（`enc_en_mix_rw`。学習のときのもの）では、綴りの一致 {res['own']['chunk_exact']:.1%}、文字誤り率 {res['own']['chunk_cer']:.3f}、一体型の読みの一致 {res['own']['read']:.1%}。",
           "- 綴りの一致と文字誤り率は、切れていない文節だけで数えた。一体型の値は、切れた文も含む全部の文。", "",
           "測る文節の読みが、学習に足した文節にもあったか（同じ「です」「私は」など）で分けた、綴りの一致（対照 → 文章モードを足す）", "",
           "| ステップ | 学習に足した文節にもある読み | ない読み |", "|---|---|---|"]
    for m in marks:
        t = res["table"][str(m)]["seen"]
        md.append(f"| {m} | {t['seen']['n']} 個: {t['seen']['exact'][0]:.1%} → {t['seen']['exact'][1]:.1%} | {t['unseen']['n']} 個: {t['unseen']['exact'][0]:.1%} → {t['unseen']['exact'][1]:.1%} |")
    last = marks[-1]
    md += ["", f"文ごとの出力（正解 → 対照 ／ 文章モードを足す。{last} ステップ。○ は足した方の読みが正解、× は対照だけ正解）", ""]
    for i in every:
        a, b = S[("ctrl", last)][i], S[("adapt", last)][i]
        md.append(f"- {'○' if b['read'] else '×' if a['read'] else '　'} {sents[i]['surface']} → {a['pred']} ／ {b['pred']}")
    res["rows"] = {f"{kind}|{m}": {str(i): r for i, r in rows.items()} for (kind, m), rows in S.items()}
    res["chunk_rows"] = {f"{kind}|{m}": {f"{i}-{j}": r for (i, j), r in rows.items()} for (kind, m), rows in C.items()}
    res["seconds"] = time.time() - t0
    out = Path(args.smoke) if args.smoke else R
    (out / "cv_sentence_adapt.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "cv_sentence_adapt.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("書き出し:", out / "cv_sentence_adapt.md")


if __name__ == "__main__":
    main()
