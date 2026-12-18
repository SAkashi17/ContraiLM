"""段階①：読み取り部を CTC で学習する（止まりの特徴あり、重複を縮めない綴り）。

  python train_encoder.py --steps 10000          → results/encoder.pt, encoder.log
  python train_encoder.py --data futo --name enc_en                       # 英語の実データで事前学習
  python train_encoder.py --data synth --init results/enc_en.pt --name enc_en_ft   # 日本語の合成で追加学習
  python train_encoder.py --data mix --p_futo 0.5 --init results/enc_en.pt --name enc_en_mix

--data synth のときは、日本語の合成の開発データの CTC 損失が最も良いモデルを保存する（従来どおり）。
それ以外のときは最後のモデルを保存する（合成データでの選択が、合成への過剰適合を招かないように）。
英語の実データの開発用 2000 件でも、毎回 CTC 損失と greedy の完全一致を測る。

開発用データ（評価用の文の文節と単語の合成ストローク）で CTC 損失を測り、最も良いモデルを保存する。
CTC 損失は MPS 未対応の環境があるので CPU で計算する。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from encoder import (FutoSamples, GestureEncoder, MixSamples, StrokeSamples, bucketed_batches, collate, dev_items,
                     futo_dev_items, greedy)
from feats import encode_raw, featurize

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def dev_eval(model, items, device):
    model.eval()
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="sum")
    total, n_tok, exact = 0.0, 0, 0
    for k in range(0, len(items), 256):
        chunk = items[k:k + 256]
        x, lens, y, tl = collate([(featurize(it["traj"]), encode_raw(it["keys"])) for it in chunk])
        lp, ol = model(x.to(device), lens.to(device))
        lp = lp.float().cpu()
        total += ctc(lp.transpose(0, 1), y, ol.cpu(), tl).item()
        n_tok += int(tl.sum())
        exact += sum(greedy(lp[j], int(ol[j])) == it["keys"] for j, it in enumerate(chunk))
    model.train()
    return total / n_tok, exact / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--name", default="encoder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=["synth", "futo", "mix"], default="synth")
    ap.add_argument("--p_futo", type=float, default=0.5)
    ap.add_argument("--init", default=None, help="初期値にする読み取り部（例: results/enc_en.pt）")
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    arch = {"d": args.d, "layers": args.layers, "ff": args.d * 8 // 3}
    model = GestureEncoder(**arch)
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        assert ck.get("arch", arch) == arch, (ck.get("arch"), arch)
        model.load_state_dict(ck["model"])
    model = model.to(device)
    items = dev_items()
    en_items = futo_dev_items()

    ds = {"synth": lambda: StrokeSamples(seed=args.seed + 1),
          "futo": lambda: FutoSamples(seed=args.seed + 1),
          "mix": lambda: MixSamples(seed=args.seed + 1, p_futo=args.p_futo)}[args.data]()
    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0)
    batches = bucketed_batches(iter(dl), args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    best, t0, hist = float("inf"), time.time(), []
    with open(out_dir / f"{args.name}.log", "w", encoding="utf-8") as log:
        def p(msg):
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        p(f"{args.name} device={device} params={sum(q.numel() for q in model.parameters())} args={vars(args)}")
        run = 0.0
        for step in range(1, args.steps + 1):
            x, lens, y, tl = next(batches)
            lp, ol = model(x.to(device), lens.to(device))
            loss = ctc(lp.transpose(0, 1).float().cpu(), y, ol.cpu(), tl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 100 == 0:
                if device == "mps":
                    torch.mps.empty_cache()                  # 長さの違うバッチでキャッシュが膨らむのを防ぐ
                p(f"step {step} train {run:.3f} {time.time() - t0:.0f}s")
            if step % args.eval_every == 0 or step == args.steps:
                dl_loss, exact = dev_eval(model, items, device)
                en_loss, en_exact = dev_eval(model, en_items, device)
                hist.append({"step": step, "train_loss": run, "dev_loss_per_token": dl_loss, "dev_greedy_exact": exact,
                             "en_dev_loss_per_token": en_loss, "en_dev_greedy_exact": en_exact})
                tag = ""
                save = dl_loss < best if args.data == "synth" else step == args.steps
                if args.data == "synth":
                    best = min(best, dl_loss)
                if save:
                    torch.save({"model": model.state_dict(), "arch": arch, "args": vars(args), "step": step},
                               out_dir / f"{args.name}.pt")
                    tag = " *saved"
                p(f"step {step} train {run:.3f} ja合成 dev/token {dl_loss:.4f} exact {exact:.3f} | "
                  f"英語実 dev/token {en_loss:.4f} exact {en_exact:.3f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s{tag}")
    (out_dir / f"{args.name}_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
