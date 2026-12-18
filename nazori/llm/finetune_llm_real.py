"""なぞり→文モデルの LLM の側（つなぎ部と LoRA）に、本物のなぞりを見せる（P01 の単語モード）。

これまで、つなぎ部と LoRA は合成のなぞりだけで学習していた（本物のなぞりを見たのは読み取り部だけ）。
少量の本物のなぞりを混ぜて追加学習すると、文章モードの 40 文（学習にもステップ数の決定にも使わない）で良くなるかを見る。

  ・1 回のバッチ：本物の単語（座標のゆらぎを足す）25% ＋ 合成の文・単語 75%（忘れないため）。学習率は一定。読み取り部は固定のまま。
  ・手順 A：単語モードの語の 25% を取り分けて、ステップ数を決める（取り分けた語での損失が最も低いステップ数。0 ステップもありうる）。
  ・手順 B：そのステップ数で、単語モードの全部を使って学習し直し、保存する。文章モードは eval_decode.py で別に測る。

  python finetune_llm_real.py --init results/llm_s3_small_en_mix_rw_fix.pt --name llm_s3_small_en_mix_rw_fix_real
  → results/<name>.pt, results/<name>_finetune.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from encoder import augment
from eval_encoder import load_trials
from eval_llm import load
from feats import featurize
from swipe_llm import SEP_OUT, SentenceSamples, collate_sents, target_ids
from train_llm import dev_set, token_acc

HERE = Path(__file__).resolve().parent
R = HERE / "results"
EVAL_STEPS = [0, 25, 50, 100, 200, 400]


def real_items(tok):
    out = []
    for r in load_trials():
        sent = {"chunks": [{"reading": r["reading"]}], "surface": r["surface"]}
        out.append({"traj": np.asarray(r["points"], dtype=float), "target": target_ids(tok, sent), "group": r["reading"]})
    return out


@torch.no_grad()
def evaluate(model, items, device, sep_ids, batch: int = 16):
    """items: [(文節ごとの特徴量, 目標トークン)] → (損失, 読みの部分の次トークン正解率)。"""
    model.eval()
    tot, acc, n = 0.0, 0.0, 0
    for k in range(0, len(items), batch):
        x, lens, counts, targets = collate_sents(items[k:k + batch])
        loss, logits, lab = model(x.to(device), lens.to(device), counts, targets)
        _, r = token_acc(logits, lab, sep_ids)
        m = len(targets)
        tot += loss.item() * m; acc += r * m; n += m
    model.train(); model.encoder.eval()
    return tot / max(n, 1), acc / max(n, 1)


def finetune(args, device, train, steps, held=None, synth_dev=None):
    model, tok = load(Path(args.init), device)
    model.train(); model.encoder.eval()
    sep_ids = tok(SEP_OUT, add_special_tokens=False).input_ids
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    dl = iter(DataLoader(SentenceSamples("small", seed=args.seed + 777, max_sent_frames=800), batch_size=None, num_workers=args.workers))
    n_real = max(1, round(args.batch * args.p_real))
    curve = {}

    def check(step):
        if held is not None and step in EVAL_STEPS:
            hl, ha = evaluate(model, [([featurize(it["traj"])], it["target"]) for it in held], device, sep_ids)
            sl, sa = evaluate(model, synth_dev, device, sep_ids)
            curve[step] = {"held_loss": hl, "held_read_acc": ha, "synth_loss": sl, "synth_read_acc": sa}

    check(0)
    for step in range(1, steps + 1):
        idx = rng.choice(len(train), n_real, replace=False)
        batch = [([featurize(augment(train[i]["traj"], rng))], train[i]["target"]) for i in idx] + [next(dl) for _ in range(args.batch - n_real)]
        x, lens, counts, targets = collate_sents(batch)
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / 20)
        loss, _, _ = model(x.to(device), lens.to(device), counts, targets)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if device == "mps" and step % 50 == 0:
            torch.mps.empty_cache()
        check(step)
    return model, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--p_real", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=0, help="0 なら手順 A で決める")
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()
    ck = torch.load(args.init, map_location="cpu")
    from swipe_llm import load_tokenizer
    tok = load_tokenizer(ck["size"])
    items = real_items(tok)
    print(f"{args.name}: 本物の単語 {len(items)} 件（{len({it['group'] for it in items})} 語）  device={device}", flush=True)
    res = {"args": vars(args), "n_real": len(items)}

    steps = args.steps
    if not steps:                                        # 手順 A：語の 25% を取り分けて、ステップ数を決める
        groups = sorted({it["group"] for it in items})
        order = np.random.default_rng(args.seed).permutation(len(groups))
        held_g = {groups[i] for i in order[::4]}
        held = [it for it in items if it["group"] in held_g]; train = [it for it in items if it["group"] not in held_g]
        synth_dev = dev_set(tok, n_sent=60, n_word=40)
        global EVAL_STEPS
        EVAL_STEPS = [s for s in EVAL_STEPS if s <= args.max_steps]
        _, curve = finetune(args, device, train, max(EVAL_STEPS), held, synth_dev)
        steps = min(curve, key=lambda s: (round(curve[s]["held_loss"], 4), s))
        res["select"] = {"n_held": len(held), "n_train": len(train), "curve": curve, "steps": steps}
        for s, c in curve.items():
            print(f"  {s:4d} ステップ: 取り分けた語 損失 {c['held_loss']:.3f} 読みの正解率 {c['held_read_acc']:.3f}   合成 損失 {c['synth_loss']:.3f} 読みの正解率 {c['synth_read_acc']:.3f}", flush=True)
        print(f"  → ステップ数 {steps}  {time.time() - t0:.0f}s", flush=True)
    res["steps"] = steps

    # 手順 B：全部の語で学習し直して保存する（0 ステップなら、もとのモデルをそのまま保存する）
    model, _ = finetune(args, device, items, steps)
    torch.save({"trainable": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
                "args": {**vars(args), "finetuned_from": args.init}, "step": steps, "size": ck["size"], "lora": ck["lora"],
                "lora_r": ck.get("lora_r", 16), "encoder": ck["encoder"], "hybrid": ck.get("hybrid", False)}, R / f"{args.name}.pt")
    res["seconds"] = time.time() - t0
    (R / f"{args.name}_finetune.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  書き出し: results/{args.name}.pt  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
