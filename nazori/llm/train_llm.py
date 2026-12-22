"""段階②・③：つなぎ部（と LoRA）を学習する。

  python train_llm.py --stage 2 --steps 1500                       → results/llm_s2_small.pt
  python train_llm.py --stage 3 --steps 4000 --init results/llm_s2_small.pt   → results/llm_s3_small.pt

学習中は、目標トークンのうち読みの部分の次トークン正解率（teacher forcing）を記録する。
段階②でこれが急に上がるのが「整合」の合図（研究計画書 15.8）。
開発用データ（評価用の文と単語の合成。学習には使わない）で損失と正解率を測り、最も損失が低いときを保存する。
保存するのは学習した部分（つなぎ部・区切り・LoRA）だけ。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from encoder import Corpus
from feats import featurize
from swipe_llm import SEP_OUT, SentenceSamples, build_model, collate_sents, synth_sentence, target_ids

HERE = Path(__file__).resolve().parent


def batches_from(it, batch: int, pool: int = 16):
    while True:
        buf = [next(it) for _ in range(batch * pool)]
        buf.sort(key=lambda s: sum(len(f) for f in s[0]))
        chunks = [buf[i:i + batch] for i in range(0, len(buf), batch)]
        random.shuffle(chunks)
        for c in chunks:
            yield collate_sents(c)


def dev_set(tok, n_sent: int = 300, n_word: int = 200, seed: int = 7):
    rng = np.random.default_rng(seed)
    test = Corpus("test")
    items = []
    for i in rng.choice(len(test.sents), n_sent, replace=False):
        s = test.sents[i]
        items.append(([featurize(t) for t in synth_sentence(s, rng)], target_ids(tok, s)))
    for i in rng.choice(len(test.words), n_word, replace=False):
        s = test.words[i]
        items.append(([featurize(t) for t in synth_sentence(s, rng)], target_ids(tok, s)))
    return items


def reading_mask(lab: torch.Tensor, sep_ids: list[int]) -> torch.Tensor:
    """目標トークンのうち、 より前（読みの部分）だけ True。"""
    m = torch.zeros_like(lab, dtype=torch.bool)
    for b in range(lab.shape[0]):
        row = lab[b].tolist()
        start = next((j for j, v in enumerate(row) if v >= 0), None)
        if start is None:
            continue
        end = len(row)
        for j in range(start, len(row) - len(sep_ids) + 1):
            if row[j:j + len(sep_ids)] == sep_ids:
                end = j
                break
        m[b, start:end] = True
    return m


def token_acc(logits, lab, sep_ids):
    pred = logits[:, :-1].argmax(-1)
    tgt = lab[:, 1:]
    valid = tgt >= 0
    rmask = reading_mask(lab, sep_ids)[:, 1:]
    ok = (pred == tgt) & valid
    return ok.sum().item() / max(valid.sum().item(), 1), (ok & rmask).sum().item() / max(rmask.sum().item(), 1)


@torch.no_grad()
def dev_eval(model, items, device, sep_ids, batch: int = 12, amp=contextlib.nullcontext):
    model.eval()
    tot, n, acc_all, acc_read = 0.0, 0, 0.0, 0.0
    for k in range(0, len(items), batch):
        x, lens, counts, targets = collate_sents(items[k:k + batch])
        with amp():
            loss, logits, lab = model(x.to(device), lens.to(device), counts, targets)
        a, r = token_acc(logits, lab, sep_ids)
        m = len(targets)
        tot += loss.item() * m; acc_all += a * m; acc_read += r * m; n += m
    model.train()
    model.encoder.eval()
    return tot / n, acc_all / n, acc_read / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[2, 3], required=True)
    ap.add_argument("--size", default="small", choices=["small", "xsmall", "medium"])
    ap.add_argument("--encoder", default=str(HERE / "results" / "encoder.pt"))
    ap.add_argument("--init", default="")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--max_sent_frames", type=int, default=440, help="1文のフレーム数の上限（長い文は学習から除く）")
    ap.add_argument("--hybrid", action="store_true", help="CTC の推定結果のローマ字もテキストで入れる（混合型 B6）")
    ap.add_argument("--dev_sent", type=int, default=300)
    ap.add_argument("--dev_word", type=int, default=200)
    ap.add_argument("--amp", default="auto", choices=["auto", "on", "off"], help="混合精度（fp16）。auto は CUDA のときだけ使う")
    ap.add_argument("--grad_ckpt", default="auto", choices=["auto", "on", "off"], help="勾配チェックポイント（省メモリ・低速）。auto は CUDA 以外で使う")
    ap.add_argument("--forms", default="", help="文の入力の形の割合（一筆入力の実験 1）。例 one:0.5,lift1:0.15,lift2:0.1,chunk:0.25。空なら、これまでの道")
    ap.add_argument("--max_stroke_frames", type=int, default=256, help="なぞり 1 本のフレーム数の上限（長い例は学習から除く）。--forms のときだけ使う")
    ap.add_argument("--save", default="best", choices=["best", "last"], help="last なら、最後の更新の重みを <名前>.pt に保存する")
    ap.add_argument("--out_dir", default="", help="出力先。空なら results/")
    ap.add_argument("--overwrite", action="store_true", help="--forms のとき、同じ名前の出力があっても上書きする")
    ap.add_argument("--synth", default="v1", choices=["v1", "real", "stitch", "stitcho", "stitchod"], help="--forms のときの合成器。v1＝これまで（common/synth2.py）、real＝本物の線に近づけた合成（realsynth.py）")
    ap.add_argument("--merge_p", default="0.1,0.9", help="--forms の merge（文節をまとめてなぞる形）で、文ごとに引く「切れ目で離す割合」の下と上（onestroke.MergeOpts。2026-12-15）")
    ap.add_argument("--p_iphone", type=float, default=0.0, help="--forms のとき、iPhone の配置で合成して学習の配置に直した線を混ぜる割合（2026-12-15）。0 はこれまでと同じ")
    ap.add_argument("--corpus", default="", help="--forms のとき、読みを直した学習の文（data/sentences_train_<名前>.jsonl・words_<名前>.jsonl。fix_readings.py）。空ならこれまでの文")
    ap.add_argument("--proj", default="plain", choices=["plain", "ln"], help="つなぎ部の形。plain＝これまで、ln＝出口で大きさを言葉の埋め込みにそろえる（projnorm.py）")
    ap.add_argument("--lead", default="none", choices=["none", "ctx", "bos"], help="文の先頭に置く記号。none＝これまで（なぞりが先頭）、ctx＝zenz の文脈の記号、bos＝<s>（projnorm.py）")
    ap.add_argument("--text_only", action="store_true", help="アブレーション：線のベクトルを入れず、CTC の貪欲解の文字列だけを入れる（textonly.py、2026-12-20）")
    args = ap.parse_args()
    if args.synth != "v1" and not args.forms:
        ap.error("--synth は --forms と一緒に使う")
    if not args.forms and (args.merge_p != "0.1,0.9" or args.p_iphone or args.corpus):
        ap.error("--merge_p・--p_iphone・--corpus は --forms と一緒に使う")
    if not args.forms and args.max_stroke_frames != 256:
        ap.error("--max_stroke_frames は --forms と一緒に使う（文節ごとのまま上限だけ変えるなら --forms chunk:1）")
    if args.forms:                                   # 一筆入力の実験 1。onestroke はここで初めて読み込む
        import onestroke as osk
        osk.precheck_train_llm(args, ap, HERE)
    lr = args.lr or (1e-3 if args.stage == 2 else 3e-4)
    name = args.name or f"llm_s{args.stage}_{args.size}" + ("_hybrid" if args.hybrid else "")

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = args.device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device == "cuda" and args.amp != "off"
    grad_ckpt = args.grad_ckpt == "on" or (args.grad_ckpt == "auto" and device != "cuda")
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    model, tok = build_model(Path(args.encoder), args.size, lora=args.stage == 3, r=args.lora_r, hybrid=args.hybrid, grad_ckpt=grad_ckpt)
    if args.text_only:                               # アブレーション（textonly.py）。apply_lead より前に置く
        from textonly import apply_text_only
        apply_text_only(model)
    if args.proj != "plain":                         # つなぎ部の出口で大きさをそろえる（projnorm.py）。既定の plain はこれまでと同じ
        from projnorm import apply_proj
        apply_proj(model, args.proj)
    if args.lead != "none":                          # 文の先頭に決まった記号を置く（projnorm.py）。既定の none はこれまでと同じ
        from projnorm import apply_lead
        apply_lead(model, args.lead)
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        if (ck.get("args") or {}).get("proj", "plain") != args.proj:
            ap.error(f"--init の重みのつなぎ部は {(ck.get('args') or {}).get('proj', 'plain')}、--proj は {args.proj}。そろえる")
        if (ck.get("args") or {}).get("lead", "none") != args.lead:
            ap.error(f"--init の重みの先頭の記号は {(ck.get('args') or {}).get('lead', 'none')}、--lead は {args.lead}。そろえる")
        missing = model.load_state_dict(ck["trainable"], strict=False)
        print("init from", args.init, "unexpected:", missing.unexpected_keys[:5])
    model.to(device)
    model.train()
    model.encoder.eval()
    sep_ids = tok(SEP_OUT, add_special_tokens=False).input_ids
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)

    if args.forms:
        items, dev_parts, dl, batches, os_stats = osk.setup_train_llm(args, tok, model, batches_from, name, HERE)
    else:                                            # これまでの 3 行（字下げだけ変わる）
        items = dev_set(tok, args.dev_sent, args.dev_word)
        dl = DataLoader(SentenceSamples(args.size, seed=args.seed + 11 * args.stage + 101 * bool(args.init), max_sent_frames=args.max_sent_frames), batch_size=None,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
        batches = batches_from(iter(dl), args.batch)
        dev_parts = os_stats = None
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))

    out_dir = HERE / "results"
    if args.out_dir:
        out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    best, t0, hist = float("inf"), time.time(), []
    with open(out_dir / f"{name}.log", "w", encoding="utf-8") as log:
        def p(msg):
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        p(f"{name} device={device} amp={use_amp} grad_ckpt={grad_ckpt} trainable={n_train} lr={lr} args={vars(args)}")
        run_loss, run_acc, run_read, skipped = 0.0, 0.0, 0.0, 0
        for step in range(1, args.steps + 1):
            x, lens, counts, targets = next(batches)
            with amp():
                loss, logits, lab = model(x.to(device), lens.to(device), counts, targets)
            opt.zero_grad()
            if scaler is None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            else:                                    # 混合精度：勾配が壊れたステップは GradScaler が飛ばす。その回数を数える
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                s0 = scaler.get_scale()
                scaler.step(opt); scaler.update()
                skipped += scaler.get_scale() < s0
            sched.step()
            if step % 10 == 0 or step == 1:
                a, r = token_acc(logits.detach(), lab, sep_ids)
                w = 0.0 if step == 1 else 0.8
                run_loss = w * run_loss + (1 - w) * loss.item()
                run_acc = w * run_acc + (1 - w) * a
                run_read = w * run_read + (1 - w) * r
            if step % 50 == 0:
                if device == "mps":
                    torch.mps.empty_cache()
                mem = f" mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB skipped {skipped}" if device == "cuda" else ""
                p(f"step {step} loss {run_loss:.3f} acc {run_acc:.3f} read_acc {run_read:.3f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s{mem}")
                hist.append({"step": step, "loss": run_loss, "acc": run_acc, "read_acc": run_read})
                if os_stats is not None:
                    snap = osk.stats_snapshot(os_stats); p("  " + osk.stats_line(snap)); hist.append({"step": step, **snap})
            if step % args.eval_every == 0 or step == args.steps:
                dl_loss, dl_acc, dl_read = dev_eval(model, items, device, sep_ids, amp=amp)
                tag = ""
                if dl_loss < best:
                    best = dl_loss
                    torch.save({"trainable": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
                                "args": vars(args), "step": step, "size": args.size, "lora": args.stage == 3,
                                "lora_r": args.lora_r, "encoder": args.encoder, "hybrid": args.hybrid}, out_dir / f"{name}.pt")
                    tag = " *saved"
                p(f"  dev step {step} loss {dl_loss:.3f} acc {dl_acc:.3f} read_acc {dl_read:.3f}{tag}")
                hist.append({"step": step, "dev_loss": dl_loss, "dev_acc": dl_acc, "dev_read_acc": dl_read})
                if dev_parts:                        # 形ごとの開発用の成績（--forms のときだけ）
                    for form, part in dev_parts.items():
                        fl, fa, fr = dev_eval(model, part, device, sep_ids, amp=amp)
                        p(f"  dev[{form}] step {step} loss {fl:.3f} acc {fa:.3f} read_acc {fr:.3f}")
                        hist.append({"step": step, "dev_form": form, "form_loss": fl, "form_acc": fa, "form_read_acc": fr})
            if args.save == "last" and step == args.steps:      # 上の「最も良い時点」の保存を、最後の重みで置き換える
                torch.save({"trainable": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
                            "args": vars(args), "step": step, "size": args.size, "lora": args.stage == 3,
                            "lora_r": args.lora_r, "encoder": args.encoder, "hybrid": args.hybrid}, out_dir / f"{name}.pt")
                p(f"  最後の重みを保存: step {step}")
    (out_dir / f"{name}_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    if os_stats is not None:
        osk.finish_train_llm(args, name, out_dir, model, os_stats)


if __name__ == "__main__":
    main()
