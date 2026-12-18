"""少量の日本語の実データで読み取り部を追加学習する（同じ人の中で、課題をまたいで測る）。

  --train chunks : 文章モードの文節で学習 → 単語モードで測る
  --train words  : 単語モードで学習       → 文章モードの文節で測る

手順（測る側のデータを見て手順を決めないようにする）
  A. 学習側の 2 割（文ごと／語ごと）を取り分け、残りで学習しながら、取り分けた分の文字誤り率でステップ数を決める。
     取り分け方を変えて --folds 回くり返し、平均で決める。
  B. 学習側の全部で、決めたステップ数だけ学習し直す。測る側は、ここで初めて使う。

忘れないように、各バッチの (1 - p_real) は元の学習データ（--replay synth|mix）にする。
学習率は一定（決めたステップ数で打ち切っても同じ手順になるように）。実データは毎回少し揺らす（encoder.augment）。
同じ人の中での確認なので、他の人に効くかは分からない。測る側の語が学習側にも出てくるか（見た語／見ていない語）で分けた結果も出す。

  python finetune_real.py --init results/enc_en_mix.pt --replay mix --train chunks --name enc_en_mix_rc
  → results/<name>.pt, results/<name>_finetune.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "decoder"))
sys.path.insert(0, str(HERE.parent / "webapp"))
from compare_encoders import mcnemar, score  # noqa: E402
from encoder import MAX_FRAMES, MixSamples, StrokeSamples, augment, collate, greedy, load_encoder, pad_len  # noqa: E402
from eval_ctc import CTCLexiconDecoder  # noqa: E402
from eval_encoder import load_sentence_chunks, load_trials, spellings  # noqa: E402
from feats import FEAT_DIM, encode_raw, featurize  # noqa: E402
from lexicon import load_ja  # noqa: E402
from wordlist import PAIRS  # noqa: E402

EVAL_STEPS = [0, 25, 50, 100, 150, 200, 300, 400, 600]


def items_of(kind: str) -> list[dict]:
    rows = load_sentence_chunks() if kind == "chunks" else load_trials()
    out = []
    for r in rows:
        traj = np.asarray(r["points"], dtype=float)                             # 長すぎる例は、学習のバッチを作るときだけ除く
        out.append({"traj": traj, "reading": r["reading"], "golds": spellings(r["reading"]), "row": r,
                    "group": (r["pid"], r["sentence_id"]) if kind == "chunks" else (r["pid"], r["reading"])})
    return out


@torch.no_grad()
def predict(model, trajs, device):
    """greedy の綴りと、フレームごとの対数確率（CPU）。"""
    model.eval()
    preds, lps = [], []
    for k in range(0, len(trajs), 128):
        fs = [featurize(t) for t in trajs[k:k + 128]]
        lens = torch.tensor([len(f) for f in fs])
        x = torch.zeros(len(fs), pad_len(int(lens.max())), FEAT_DIM)
        for j, f in enumerate(fs):
            x[j, : len(f)] = torch.as_tensor(f)
        lp, ol = model(x.to(device), lens.to(device))
        lp = lp.float().cpu()
        for j in range(len(fs)):
            lps.append(lp[j, : int(ol[j])]); preds.append(greedy(lp[j], int(ol[j])))
    model.train()
    return preds, lps


def set_targets(model, items, device):
    """ヘボン式と訓令式で綴りが違う語は、追加学習の前の読み取り部で尤度が高い方を目標にする。"""
    _, lps = predict(model, [it["traj"] for it in items], device)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="sum")
    for it, lp in zip(items, lps):
        cands = sorted(it["golds"])
        if len(cands) > 1:
            loss = [ctc(lp.unsqueeze(1), torch.tensor([encode_raw(c)]), torch.tensor([len(lp)]), torch.tensor([len(c)])).item() for c in cands]
            cands = [cands[int(np.argmin(loss))]]
        it["target"] = cands[0]


def finetune(args, train_items, steps, device, held=None, seed=0):
    """追加学習。held があれば EVAL_STEPS ごとに文字誤り率を記録する。"""
    torch.manual_seed(seed)
    model = load_encoder(Path(args.init)).to(device).train()
    rng = np.random.default_rng(seed)
    ds = MixSamples(seed=seed + 50, p_futo=0.5) if args.replay == "mix" else StrokeSamples(seed=seed + 50)
    replay = iter(DataLoader(ds, batch_size=None, num_workers=args.workers))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    n_real = round(args.batch * args.p_real)
    curve = {}

    def check(step):
        if held is not None and step in EVAL_STEPS:
            preds, _ = predict(model, [it["traj"] for it in held], device)
            s = score(preds, [it["golds"] for it in held])
            curve[step] = {"cer": s["cer"], "exact": s["exact"]}

    check(0)
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / 20)
        real = [train_items[i] for i in rng.integers(len(train_items), size=n_real)]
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
        check(step)
    del replay
    return model, curve


def lexicon_eval(lps, items, dec, index, lam):
    """辞書ありの 1位、組の2語の判定（試行ごと）。eval_encoder.py と同じ計算。"""
    ok, forced = [], []
    for it, lp in zip(items, lps):
        r = it["row"]
        idx = dec.candidates(it["traj"]); ll = dec.loglik(lp, idx)
        top = dec.rank(idx, ll, lam, topk=1)
        g = index.get(r["reading"], -1)
        ok.append(bool(top) and top[0] == g)
        f = None
        if r["pair_id"] is not None:
            a, b, _ = PAIRS[r["pair_id"]]
            other = b if r["reading"] == a else a
            both = dec.rank(idx, ll, lam, topk=len(dec.entries))
            ra = both.index(g) if g in both else 10 ** 9
            rb = both.index(index[other]) if index.get(other) in both else 10 ** 9
            f = ra < rb
        forced.append(f)
    return ok, forced


def pct(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--train", choices=["chunks", "words"], required=True)
    ap.add_argument("--replay", choices=["synth", "mix"], required=True, help="元の学習データ（忘れないように混ぜる）")
    ap.add_argument("--name", required=True)
    ap.add_argument("--p_real", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=0, help="0 なら手順 A で決める")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    R = HERE / "results"
    t0 = time.time()
    train_items = items_of(args.train)
    test_kind = "words" if args.train == "chunks" else "chunks"
    test_items = items_of(test_kind)
    base = load_encoder(Path(args.init)).to(device)
    set_targets(base, train_items, device)
    res = {"args": vars(args), "n_train": len(train_items), "n_test": len(test_items)}
    print(f"{args.name}: 学習 {args.train} {len(train_items)} 件 → 測る {test_kind} {len(test_items)} 件  device={device}", flush=True)

    # A. ステップ数を決める（学習側の中だけで）
    steps = args.steps
    if not steps:
        groups = sorted({it["group"] for it in train_items})
        order = np.random.default_rng(args.seed + 7).permutation(len(groups))
        curves = []
        for k in range(args.folds):
            held_g = {groups[i] for i in order[k::5]}                       # 2 割ずつ、重ならない取り分け
            tr = [it for it in train_items if it["group"] not in held_g]
            he = [it for it in train_items if it["group"] in held_g]
            _, c = finetune(args, tr, max(EVAL_STEPS), device, held=he, seed=args.seed + k)
            curves.append(c)
            print(f"  A-{k} 取り分け {len(he)} 件: " + "  ".join(f"{s}:{v['cer']:.3f}" for s, v in c.items()), f"{time.time() - t0:.0f}s", flush=True)
        mean = {s: float(np.mean([c[s]["cer"] for c in curves])) for s in EVAL_STEPS}
        steps = min(mean, key=lambda s: (round(mean[s], 4), s))
        res["select"] = {"curves": curves, "mean_cer": mean, "steps": steps,
                         "mean_exact": {s: float(np.mean([c[s]["exact"] for c in curves])) for s in EVAL_STEPS}}
        print("  取り分けた分の文字誤り率（平均）:", {s: round(v, 3) for s, v in mean.items()}, "→ ステップ数", steps, flush=True)
    res["steps"] = steps

    # B. 学習側の全部で学習し直し、測る側で測る
    if steps:
        model, _ = finetune(args, train_items, steps, device, seed=args.seed)
    else:
        model = base
    ck = torch.load(args.init, map_location="cpu")
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "arch": ck["arch"],
                "args": {**vars(args), "finetuned_from": args.init}, "step": steps}, R / f"{args.name}.pt")

    trajs = [it["traj"] for it in test_items]; golds = [it["golds"] for it in test_items]
    p0, lp0 = predict(base, trajs, device); p1, lp1 = predict(model, trajs, device)
    s0, s1 = score(p0, golds), score(p1, golds)
    e0, e1 = s0.pop("_exact"), s1.pop("_exact")
    res["greedy"] = {"before": s0, "after": s1, "mcnemar": mcnemar(e0, e1)}
    # 測る側の語が、学習側にも出てくるか
    train_readings = [it["reading"] for it in train_items]
    if test_kind == "words":
        seen = [any(it["reading"] in tr for tr in train_readings) for it in test_items]       # 文節の中にその語の読みがある
    else:
        seen = [any(tr in it["reading"] for tr in train_readings) for it in test_items]       # 文節の中に学習した語の読みがある
    res["seen"] = {"n_seen": int(sum(seen)), "n_unseen": int(len(seen) - sum(seen))}
    for tag, flag in (("seen", True), ("unseen", False)):
        sel = [i for i, s in enumerate(seen) if s == flag]
        if sel:
            a = score([p0[i] for i in sel], [golds[i] for i in sel]); b = score([p1[i] for i in sel], [golds[i] for i in sel])
            res["greedy"][tag] = {"n": len(sel), "before_exact": a["exact"], "after_exact": b["exact"], "before_cer": a["cer"], "after_cer": b["cer"],
                                  "mcnemar": mcnemar(a["_exact"], b["_exact"])}
    print(f"  辞書なしの綴りの一致 {s0['exact']:.1%} → {s1['exact']:.1%}（{res['greedy']['mcnemar']}）  文字誤り率 {s0['cer']:.3f} → {s1['cer']:.3f}"
          f"  余分 {s0['extra']:.3f} → {s1['extra']:.3f}  抜け {s0['missing']:.3f} → {s1['missing']:.3f}", flush=True)
    for tag in ("seen", "unseen"):
        if tag in res["greedy"]:
            g = res["greedy"][tag]
            print(f"    {'学習側にも出る語' if tag == 'seen' else '学習側に出ない語'} {g['n']} 件: 一致 {g['before_exact']:.1%} → {g['after_exact']:.1%}"
                  f"  文字誤り率 {g['before_cer']:.3f} → {g['after_cer']:.3f}  {g['mcnemar']}", flush=True)

    if test_kind == "words":                                                # 辞書あり（λ は追加学習の前の読み取り部の値のまま）
        stem = Path(args.init).stem
        lam = json.loads((R / ("encoder_real.json" if stem == "encoder" else f"{stem}_real.json")).read_text(encoding="utf-8"))["lambda"]
        entries = load_ja(10000)
        index = {e.reading: i for i, e in enumerate(entries)}
        dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
        ok0, f0 = lexicon_eval(lp0, test_items, dec, index, lam); ok1, f1 = lexicon_eval(lp1, test_items, dec, index, lam)
        pair = [it["row"]["pair_id"] is not None for it in test_items]
        lex = {"lambda": lam}
        for tag, ok, f in (("before", ok0, f0), ("after", ok1, f1)):
            lex[tag] = {"all": pct(ok), "pair": pct([o for o, p in zip(ok, pair) if p]), "nonpair": pct([o for o, p in zip(ok, pair) if not p]), "forced": pct(f)}
        lex["mcnemar_all"] = mcnemar(ok0, ok1)
        lex["mcnemar_pair"] = mcnemar([o for o, p in zip(ok0, pair) if p], [o for o, p in zip(ok1, pair) if p])
        lex["mcnemar_forced"] = mcnemar([x for x in f0 if x is not None], [x for x in f1 if x is not None])
        for tag, flag in (("seen", True), ("unseen", False)):
            sel = [i for i, s in enumerate(seen) if s == flag]
            if sel:
                lex[tag] = {"n": len(sel), "before": pct([ok0[i] for i in sel]), "after": pct([ok1[i] for i in sel]),
                            "mcnemar": mcnemar([ok0[i] for i in sel], [ok1[i] for i in sel])}
        res["lexicon"] = lex
        b, a = lex["before"], lex["after"]
        print(f"  辞書あり 全体 1位 {b['all']:.1%} → {a['all']:.1%}（{lex['mcnemar_all']}）  最小対 {b['pair']:.1%} → {a['pair']:.1%}（{lex['mcnemar_pair']}）"
              f"  最小対以外 {b['nonpair']:.1%} → {a['nonpair']:.1%}  組の2語で選ぶ {b['forced']:.1%} → {a['forced']:.1%}（{lex['mcnemar_forced']}）", flush=True)
        for tag in ("seen", "unseen"):
            if tag in lex:
                print(f"    {'学習側にも出る語' if tag == 'seen' else '学習側に出ない語'} {lex[tag]['n']} 件: 1位 {lex[tag]['before']:.1%} → {lex[tag]['after']:.1%}  {lex[tag]['mcnemar']}", flush=True)
    res["seconds"] = time.time() - t0
    (R / f"{args.name}_finetune.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"  書き出し: results/{args.name}.pt, results/{args.name}_finetune.json  {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
