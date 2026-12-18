"""読み取り部を、長いなぞり（一筆・続いた文節・離れた形の切れ端）を混ぜて CTC で学習する（一筆入力の実験 1）。

  python train_encoder_os.py --init results/enc_en_mix.pt --name os1_enc --steps 4000
  → results/onestroke/os1_enc.pt, os1_enc.log, os1_enc_history.json, os1_enc_lengths.jsonl, os1_enc_manifest.json

train_encoder.py の学習の輪（学習率の形、勾配の切り方、CTC を CPU で計算、100 ステップごとの torch.mps.empty_cache()、保存の形式）を
そのまま写してある。違うのは、データ・バッチ・開発用の成績・出力先・記録だけ。
  ・データ：英語の実データ（--p_futo）と日本語の合成。日本語の合成は 4 種類を --ja_mix の割合で混ぜる
      short（今と同じ単語・文節）／span（続いた 2〜3 文節）／whole（文全体）／piece（離れた形の切れ端）
    日本語の合成の 1 本の上限は --max_frames（既定 1,024）。超えた例は切り詰めずに外して、数える。英語の上限は 256 のまま
    （英語で外した数は数えていない。256 フレームを超える割合だけを、開発用データで 1 回測って manifest に書く）。
  ・バッチ：件数 × 詰めたあとの長さ² ≤ --cost（既定 128×384²）、件数 ≤ --max_batch（onestroke.budget_batches）。
  ・保存するのは、最後のステップの重みだけ（形式は {"model", "arch", "args", "step"}。encoder.load_encoder がそのまま読める）。
  ・開発用の成績：①これまでと同じ 2 つ（日本語の合成の文節・単語と、英語の実データ。train_encoder.dev_eval）。
    ②長いなぞりの開発用データ（監視用の文から作る。種類別・長さ別。onestroke.dev_eval_long）。
    K や割合を決めるときは ② だけを見る（① の日本語の合成は評価用の 800 文全体から引くので、測る文の文節も入っている）。

対照（長いなぞりなし）は、同じスクリプトで --ja_mix short:1 --max_frames 256。
このとき --seed 0 --lr 5e-4 --warmup 500 なら、既存の train_encoder.py --data mix --seed 0 --lr 5e-4 と同じ学習になる。

代わりの手段（--real words）：P01 の単語モードの実データを各バッチに混ぜた、短い追加学習。
finetune_real.py の 50 ステップ（復習データが 256 フレーム以下だけ）で長いなぞりを忘れたときに使う。復習に長いなぞりが入る。
  python train_encoder_os.py --init results/onestroke/os1_enc.pt --real words --p_real 0.25 --sched const --steps 50 --lr 2e-4 \
      --seed 0 --workers 4 --name os1_enc_rwl
finetune_real.py と同じ乱数の列にはならない（復習のバッチを長さでそろえるため）。ステップ数を取り分けで決める手順はない。

同じ名前の出力があれば、始める前に止まる（--overwrite で解除）。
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

import onestroke as osk
import runlog
from encoder import GestureEncoder, dev_items, futo_dev_items
from train_encoder import dev_eval

HERE = Path(__file__).resolve().parent
SUFFIXES = (".pt", ".log", "_history.json", "_lengths.jsonl", "_manifest.json")     # この実行が書くファイル（<名前> のあとに付く）


def add_counts(total: dict, part: dict, scale: float | None = None) -> None:
    for k, v in part.items():
        total[k] = total.get(k, 0) + (v if scale is None else v * scale)


def add_skipped(total: dict, part: dict) -> None:
    for kind, d in part.items():
        add_counts(total.setdefault(kind, {}), d)


def new_tally() -> dict:
    """バッチの記録を足していく入れ物：バッチの数、件数と長さの範囲、種類別の件数・フレーム数・更新の重み、外した数（種類 × 理由）。"""
    return {"batches": 0, "B_min": None, "B_max": None, "T_min": None, "T_max": None,
            "count": {}, "frames": {}, "weight": {}, "skipped": {}, "n_real_drawn": 0, "n_real": 0}


def tally(t: dict, info: dict) -> None:
    t["batches"] += 1
    for key, v in (("B", info["B"]), ("T", info["T"])):
        t[key + "_min"] = v if t[key + "_min"] is None else min(t[key + "_min"], v)
        t[key + "_max"] = v if t[key + "_max"] is None else max(t[key + "_max"], v)
    add_counts(t["count"], info["kinds"])
    add_counts(t["frames"], info["frames"])
    add_counts(t["weight"], info["kinds"], 1.0 / info["B"])        # 更新の重み：1 ÷ バッチの件数 の合計（損失はバッチの平均なので）
    add_skipped(t["skipped"], info["skipped"])
    t["n_real_drawn"] += info.get("n_real_drawn", 0)
    t["n_real"] += info.get("n_real", 0)


def tally_line(t: dict, mem) -> str:
    kinds = [k for k in ("futo", "real") + osk.KINDS if k in t["count"]] + sorted(k for k in t["count"] if k not in ("futo", "real") + osk.KINDS)
    per = "、".join(f"{k} {t['count'][k]}/{t['frames'][k]}/{t['weight'][k]:.2f}" for k in kinds)
    sk = "、".join(f"{kind}/{reason} {n}" for kind, d in sorted(t["skipped"].items()) for reason, n in sorted(d.items())) or "なし"
    real = f" ｜実データ 引いた {t['n_real_drawn']}・入った {t['n_real']}" if t["n_real_drawn"] else ""
    return (f"  バッチ {t['batches']} 個: 件数 {t['B_min']}〜{t['B_max']}、長さ {t['T_min']}〜{t['T_max']}"
            f" ｜種類別 件数/フレーム/更新の重み: {per} ｜外した: {sk}{real}"
            f" ｜MPS {'%.2fGB' % (mem / 2 ** 30) if mem is not None else '—'}")


def long_line(res: dict) -> str:
    def cell(c):
        return "—" if not c["n"] else f"{c['loss_per_token']:.3f}/{c['exact']:.2f}/{c['cer']:.3f}({c['n']})"
    return ("  長いなぞり（損失/完全一致/文字誤り率(件数)）: 全体 " + cell(res["all"])
            + " ｜" + " ".join(f"{k} {cell(c)}" for k, c in res["kind"].items())
            + " ｜" + " ".join(f"{k} {cell(c)}" for k, c in res["len"].items())
            + (f" ｜CTC に入らない {res['ctc_nofit']}" if res["ctc_nofit"] else ""))


def main():
    ap = argparse.ArgumentParser(description="読み取り部を、長いなぞりを混ぜて学習する（一筆入力の実験 1）")
    ap.add_argument("--init", required=True, help="もとの読み取り部（例: results/enc_en_mix.pt）。形（arch）はここから引き継ぐ")
    ap.add_argument("--name", required=True, help="出力の名前（例: os1_enc）")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--sched", choices=["cosine", "const"], default="cosine",
                    help="学習率の形。cosine は train_encoder.py と同じ式。const は lr × min(1, step / 20) の一定（finetune_real.py と同じ式。--real words のときに使う）")
    ap.add_argument("--p_futo", type=float, default=0.5, help="英語の実データの割合（件数）")
    ap.add_argument("--ja_mix", default=osk.DEFAULT_JA_MIX, help="日本語の合成の中の割合（件数）。種類は short・span・whole・piece")
    ap.add_argument("--max_frames", type=int, default=osk.OS_MAX_FRAMES, help="日本語の合成の 1 本のフレーム数の上限（超えた例は外す）")
    ap.add_argument("--cost", type=int, default=0, help="バッチの上限（件数 × 詰めたあとの長さ²）。0 なら 128×384²")
    ap.add_argument("--max_batch", type=int, default=128)
    ap.add_argument("--pool_items", type=int, default=4096, help="バッチを組む前にためる例の数")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--device", default="", help="空なら自動（mps → cuda → cpu）。cpu は検査用")
    ap.add_argument("--dev_n", type=int, default=2000, help="これまでと同じ 2 つの開発用データの件数（検査と見積もりのときだけ小さくする）")
    ap.add_argument("--long_dev_n", type=int, default=200, help="長いなぞりの開発用データの文の数（× 4 種類）")
    ap.add_argument("--real", choices=["words"], default=None, help="words なら、P01 の単語モードの実データを各バッチに混ぜる（代わりの手段）")
    ap.add_argument("--p_real", type=float, default=0.25, help="--real のとき、バッチに占める実データの割合")
    ap.add_argument("--synth", default="v1", choices=["v1", "real", "stitch", "stitcho", "stitchod"], help="日本語の合成器。v1＝これまで（common/synth2.py）、real＝本物の線に近づけた合成（realsynth.py）")
    ap.add_argument("--en_no_double", action="store_true", help="英語の実データから、重なる文字を含む語を外す（英語の人は重なる文字で止まらないので）")
    ap.add_argument("--out_dir", default=str(HERE / "results" / "onestroke"))
    ap.add_argument("--overwrite", action="store_true", help="同じ名前の出力があっても上書きする")
    args = ap.parse_args()

    try:
        mix = osk.parse_mix(args.ja_mix, osk.KINDS)
    except ValueError as e:
        ap.error(f"--ja_mix: {e}")
    if args.steps < 1 or args.warmup < 1 or args.max_frames < 1 or args.max_batch < 1 or args.pool_items < 1 or args.cost < 0:
        ap.error("--steps・--warmup・--max_frames・--max_batch・--pool_items は 1 以上、--cost は 0 以上にする")
    if args.real and not 0 < args.p_real < 1:
        ap.error("--p_real は 0 より大きく 1 より小さくする")
    cost = args.cost or osk.ENC_COST
    out_dir = Path(args.out_dir)
    there = [f"{args.name}{s}" for s in SUFFIXES if (out_dir / f"{args.name}{s}").exists()]
    if there and not args.overwrite:
        ap.error(f"同じ名前の出力がある（{out_dir}: {', '.join(there)}）。名前を変えるか、--overwrite を付ける")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ここから train_encoder.py と同じ順番（種 → モデルを作る → 初期値を読む → 開発用データ → データとバッチ）。
    # 順番を変えると乱数の進み方が変わり、ドロップアウトが変わる（test_backcompat.py の BC5 で見つかる）。
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = args.device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(args.init, map_location="cpu")
    arch = dict(ck.get("arch", {}))
    model = GestureEncoder(**arch)
    model.load_state_dict(ck["model"])
    model = model.to(device)

    real_items, real_rec = None, None
    if args.real:                                              # 代わりの手段：P01 の単語モードの実データ（finetune_real.py の手順 B と同じ並び）
        import eval_encoder
        import finetune_real
        real_items = finetune_real.items_of("words")
        if not real_items:
            ap.error("単語モードの実データが 1 件もない（webapp/data/traces）")
        finetune_real.set_targets(model, real_items, device)   # 追加学習の前の読み取り部で、綴りの方式を選ぶ
        real_rec = {"n_items": len(real_items), "p_real": args.p_real,
                    "traces": {p.name: {"size": int(p.stat().st_size), "sha256": runlog.sha256_file(p)}
                               for p in sorted(eval_encoder.TRACES.glob("*.jsonl"))}}
        if args.sched != "const":
            print("注意: --real words は --sched const（finetune_real.py と同じ、一定の学習率）で使う想定", flush=True)

    items = dev_items(args.dev_n)
    en_items = futo_dev_items(args.dev_n)
    long_items = osk.long_dev_items(n_sent=args.long_dev_n)

    data_seed = args.seed + 50 if args.real else args.seed + 1     # 種の式：ふつうは train_encoder.py と同じ。--real は finetune_real.py と同じ
    ds = osk.MixLongSamples(seed=data_seed, p_futo=args.p_futo, mix=mix, max_frames=args.max_frames, synth=args.synth, en_double=not args.en_no_double)
    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0)
    if args.real:
        replay = osk.budget_batches(iter(dl), cost=int(cost * (1 - args.p_real)), max_batch=round(args.max_batch * (1 - args.p_real)),
                                    pool_items=args.pool_items, raw=True)
        batches = osk.real_mix_batches(replay, real_items, np.random.default_rng(args.seed), args.p_real, max_frames=args.max_frames)
    else:
        batches = osk.budget_batches(iter(dl), cost=cost, max_batch=args.max_batch, pool_items=args.pool_items, with_info=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    if args.sched == "cosine":
        lam = lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))   # noqa: E731
    else:
        lam = lambda s: min(1.0, (s + 1) / 20)                                                                       # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    t0, hist = time.time(), []
    part, total, mem_max, eval_secs = new_tally(), new_tally(), None, []
    with open(out_dir / f"{args.name}.log", "w", encoding="utf-8") as log, \
            open(out_dir / f"{args.name}_lengths.jsonl", "w", encoding="utf-8") as lengths:
        def p(msg):
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        p(f"{args.name} device={device} params={sum(q.numel() for q in model.parameters())} args={vars(args)}")
        p(f"  データ: 英語の実データ {args.p_futo:g}、日本語の合成 {', '.join(f'{k} {v:g}' for k, v in mix)}、上限 {args.max_frames} フレーム"
          f" ｜バッチ: 件数 × 長さ² ≤ {cost}、件数 ≤ {args.max_batch}、溜め {args.pool_items}"
          + (f" ｜実データ {len(real_items)} 件を各バッチの {args.p_real:g}" if args.real else ""))
        run = 0.0
        for step in range(1, args.steps + 1):
            t_a = time.time()
            x, lens, y, tl, info = next(batches)
            t_b = time.time()
            if info["B"] * info["T"] ** 2 > cost:              # 計算に入る前に止める（--real で、長い実データが入ったときだけ起こりうる）
                raise RuntimeError(f"step {step} のバッチ（{info['B']} 件 × {info['T']} フレーム）が上限 {cost} を超えている")
            lp, ol = model(x.to(device), lens.to(device))
            loss = ctc(lp.transpose(0, 1).float().cpu(), y, ol.cpu(), tl)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr_now = sched.get_last_lr()[0]
            opt.step(); sched.step()
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            mem = osk.mps_mem(device)
            mem_max = mem if mem_max is None or (mem is not None and mem > mem_max) else mem_max
            tally(part, info); tally(total, info)
            lengths.write(json.dumps({"i": step, "t": round(time.time() - t0, 4), "wait_s": round(t_b - t_a, 4),
                                      "step_s": round(time.time() - t_b, 4), "loss": float(loss.item()), "lr": float(lr_now),
                                      **info, "mps_mem": mem}, ensure_ascii=False) + "\n")
            lengths.flush()
            if step % 100 == 0:
                if device == "mps":
                    torch.mps.empty_cache()                  # 長さの違うバッチでキャッシュが膨らむのを防ぐ
                p(f"step {step} train {run:.3f} {time.time() - t0:.0f}s")
            if step % 100 == 0 or step == args.steps:        # この間のバッチの記録（最後のステップでも出す）
                p(tally_line(part, mem))
                part = new_tally()
            if step % args.eval_every == 0 or step == args.steps:
                t_e = time.time()
                dl_loss, exact = dev_eval(model, items, device)
                en_loss, en_exact = dev_eval(model, en_items, device)
                long_res = osk.dev_eval_long(model, long_items, device, cost)
                eval_secs.append(round(time.time() - t_e, 2))
                hist.append({"step": step, "train_loss": run, "dev_loss_per_token": dl_loss, "dev_greedy_exact": exact,
                             "en_dev_loss_per_token": en_loss, "en_dev_greedy_exact": en_exact, "long": long_res})
                tag = ""
                if step == args.steps:                       # 保存するのは最後のステップの重みだけ
                    torch.save({"model": model.state_dict(), "arch": arch, "args": vars(args), "step": step},
                               out_dir / f"{args.name}.pt")
                    tag = " *saved"
                p(f"step {step} train {run:.3f} ja合成 dev/token {dl_loss:.4f} exact {exact:.3f} | "
                  f"英語実 dev/token {en_loss:.4f} exact {en_exact:.3f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s{tag}")
                p(long_line(long_res))
    (out_dir / f"{args.name}_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")

    extra = {"device": device, "step": args.steps, "seconds": round(time.time() - t0, 1), "cost": cost, "data_seed": data_seed,
             "ja_mix": [[k, v] for k, v in mix], "arch": arch,
             "batches": {k: total[k] for k in ("batches", "B_min", "B_max", "T_min", "T_max")},
             "count": total["count"], "frames": total["frames"], "weight": total["weight"], "skipped": total["skipped"],
             "futo_over_rate": osk.futo_over_rate(),         # 英語の開発用データで 256 フレームを超える割合（外した数そのものは数えていない）
             "mps_mem_max": mem_max, "eval_seconds": eval_secs,
             "dev_last": hist[-1] if hist else None}
    if args.real:
        extra["real"] = dict(real_rec, n_drawn=total["n_real_drawn"], n_used=total["n_real"])
    man = runlog.manifest(vars(args), {"init": args.init, "out": out_dir / f"{args.name}.pt"}, extra)
    runlog.write_json(out_dir / f"{args.name}_manifest.json", man, overwrite=args.overwrite)
    print(f"書き出し: {out_dir}/{args.name}.pt, .log, _history.json, _lengths.jsonl, _manifest.json", flush=True)


if __name__ == "__main__":
    main()
