"""CTC の推定モデルを合成データで学習する。

例:
  python train_ctc.py --target collapsed --steps 8000     # 提案手法（重複を縮めたキー列を学習）
  python train_ctc.py --target raw --steps 8000           # 補正なしの比較用（綴りそのまま）

学習データは毎回作り直す合成軌跡（ctc_data.SynthGestures）。開発用データ（testsets の dev）で
CTC 損失を測り、最も良いときのモデルを保存する。Apple Silicon の GPU（MPS）があれば使う。
CTC 損失は MPS 未対応の環境があるため CPU で計算する。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from keyboard import collapse  # noqa: E402
from ctc_data import SYMBOLS, SynthGestures, collate, encode, featurize  # noqa: E402
from ctc_model import GestureCTC  # noqa: E402
import testsets  # noqa: E402


def bucketed_batches(sample_iter, batch: int, pool: int = 32):
    """長さの近いサンプルでバッチを作る（パディングを減らして速くする）。"""
    while True:
        buf = [next(sample_iter) for _ in range(batch * pool)]
        buf.sort(key=lambda s: len(s[0]))
        chunks = [buf[i:i + batch] for i in range(0, len(buf), batch)]
        random.shuffle(chunks)
        for c in chunks:
            yield collate(c)


def greedy(lp: torch.Tensor, olen: int) -> str:
    ids = lp[:olen].argmax(-1).tolist()
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(SYMBOLS[i - 1])
        prev = i
    return "".join(out)


@torch.no_grad()
def dev_eval(model, dev_items, target, device):
    model.eval()
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="sum")
    total, n_tok, exact = 0.0, 0, 0
    for k in range(0, len(dev_items), 256):
        chunk = dev_items[k:k + 256]
        x, lens, y, tl = collate([(featurize(it["traj"]), encode(it["keys"], target)) for it in chunk])
        lp, ol = model(x.to(device), lens.to(device))
        lp = lp.float().cpu()
        total += ctc(lp.transpose(0, 1), y, ol, tl).item()
        n_tok += int(tl.sum())
        for j, it in enumerate(chunk):
            ref = collapse(it["keys"]) if target == "collapsed" else it["keys"]
            exact += greedy(lp[j], int(ol[j])) == ref
    model.train()
    return total / n_tok, exact / len(dev_items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--target", default="collapsed", choices=["collapsed", "raw"])
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    name = f"ctc_{args.lang}_{args.target}"
    out_dir = HERE / "results" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{name}.log"

    entries = testsets.entries_for(args.lang)
    dev = testsets.get(args.lang, "dev")
    dev_items = dev["mid/freq"] + dev["mid/uniform"]

    ds = SynthGestures(entries, target=args.target, seed=args.seed + 1)
    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0)
    batches = bucketed_batches(iter(dl), args.batch)

    model = GestureCTC().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    best, t0, hist = float("inf"), time.time(), []
    with open(log_path, "w", encoding="utf-8") as log:
        def p(msg):
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        p(f"{name} device={device} params={sum(q.numel() for q in model.parameters())} args={vars(args)}")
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
            if step % args.eval_every == 0 or step == args.steps:
                dl_loss, exact = dev_eval(model, dev_items, args.target, device)
                hist.append({"step": step, "train_loss": run, "dev_loss_per_token": dl_loss, "dev_greedy_exact": exact})
                tag = ""
                if dl_loss < best:
                    best = dl_loss
                    torch.save({"model": model.state_dict(), "args": vars(args), "step": step}, out_dir / f"{name}.pt")
                    tag = " *saved"
                p(f"step {step} train {run:.3f} dev/token {dl_loss:.4f} greedy_exact {exact:.3f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s{tag}")
    (out_dir / f"{name}_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
