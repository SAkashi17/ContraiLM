"""同じバッチで通常の CTC と、隣接キーの対照損失を足した CTC を追加学習する。

python train_adjacent.py --device mps
python train_adjacent.py --device mps --focus --run focused
python train_adjacent.py --device mps --focus --timing --run timing
python train_adjacent.py --device mps --focus --timing --mix --run mixed
出力は results/adjacent_contrast/ 以下。既存の重みには書き込まない。
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from encoder import Corpus, FutoSamples, POS, augment, collate, load_encoder, spelling
from eval_pilot import spellings
from feats import KEY_XY, SYMBOLS, encode_raw, featurize
from synth2 import random_style, synth_stroke
from synth_adjacent import FocusedSamples, pair_pool

ROOT = Path(__file__).resolve().parent / "results"
BASE = ROOT / "cv_enc_EC1_rw.pt"
OUT = ROOT / "adjacent_contrast"
NEIGHBORS = {
    a: tuple(b for b, y in zip(SYMBOLS, KEY_XY)
             if a != b and "-" not in (a, b) and np.linalg.norm(x - y) < 1.2)
    for a, x in zip(SYMBOLS, KEY_XY)
}


def fits(target, frames):
    """CTC は同じ文字が続く所に空白が 1 コマ必要。"""
    return len(target) + sum(a == b for a, b in zip(target, target[1:])) <= frames


def substitutions(keys, accepted, frames):
    for j, a in enumerate(keys):
        for b in NEIGHBORS[a]:
            alt = keys[:j] + b + keys[j + 1:]
            if alt not in accepted and fits(alt, frames):
                yield alt, a + "→" + b


def nll(lp, lengths, targets, sizes):
    return F.ctc_loss(lp.transpose(0, 1), targets, lengths, sizes, reduction="none")


@torch.no_grad()
def hardest(lp, lengths, japanese):
    """行ごとに全置換の CTC を比較。選択後の 1 個だけ別途勾配を計算する。"""
    owners, candidates, pairs = [], [], []
    for i, (keys, accepted) in enumerate(japanese):
        for alt, pair in substitutions(keys, accepted, int(lengths[i])):
            owners.append(i)
            candidates.append(encode_raw(alt))
            pairs.append(pair)
    if not owners:
        return [], [], []
    costs = []
    # 長い線が混ざっても全候補分のフレームを一度に複製しない。
    for start in range(0, len(owners), 256):
        ids = torch.tensor(owners[start:start + 256])
        ys = candidates[start:start + 256]
        ll = lengths[ids]
        data = lp[:, :int(ll.max())].index_select(0, ids)
        loss = nll(data, ll, torch.tensor([v for y in ys for v in y]), torch.tensor(list(map(len, ys))))
        costs.extend(loss.tolist())
    best = {}
    for k, i in enumerate(owners):
        if i not in best or costs[k] < costs[best[i]]:
            best[i] = k
    return list(best), [candidates[k] for k in best.values()], [pairs[k] for k in best.values()]


def objective(lp, lengths, y, sizes, japanese, weight):
    """各線で正解長あたりの損失を計算し、通常 CTC と同じく全バッチで平均する。"""
    pos = nll(lp, lengths, y, sizes)
    standard = (pos / sizes).mean()
    extra = standard.new_zeros(())
    pairs = []
    if weight:
        idx, wrong, pairs = hardest(lp, lengths, japanese)
        if idx:
            neg = nll(lp[idx], lengths[idx], torch.tensor([v for w in wrong for v in w]), sizes[idx])
            # pos と neg は負の対数確率。誤りの確率が高いほど大きく罰する。
            extra = (F.softplus(pos[idx] - neg) / sizes[idx]).sum() / len(sizes)
    return standard + weight * extra, standard.item(), extra.item(), pairs


@lru_cache(maxsize=8192)
def accepted_spellings(reading):
    return frozenset(spellings(reading))


def sample_examples(items, corpus, en, rng):
    examples, japanese = [], []
    while len(examples) < 40:
        if len(examples) < 16:
            item = items[rng.integers(len(items))]
            keys, reading = item["target"], item["reading"]
            f = featurize(augment(item["traj"], rng))
        else:
            chunk = corpus.sample_chunk(rng)
            keys, reading = spelling(chunk, rng), chunk["reading"]
            f = featurize(synth_stroke(keys, POS, rng, **random_style(rng)))
        if not keys or len(f) > 512 or not fits(keys, (len(f) + 1) // 2):
            continue
        examples.append((f, encode_raw(keys)))
        japanese.append((keys, accepted_spellings(reading)))
    while len(examples) < 64:
        f, target = next(en)
        if target and fits(target, (len(f) + 1) // 2):
            examples.append((f, target))
    return examples, japanese


def make_batches(items, corpus, en, rng, focus):
    examples, japanese = sample_examples(items, corpus, en, rng)
    if focus is None:
        batch = collate(examples)
        return {"ctc": batch, "contrast": batch}, japanese
    # 通常の合成 24 本を引いた後で最後の 12 本を置換。既存の抽選順を保つ。
    targeted = examples.copy()
    timed = examples.copy() if focus.clock is not None else None
    mixed = examples.copy() if focus.mix is not None else None
    for i, (keys, accepted, normal, hard, *changed) in enumerate(focus.batch(fits, accepted_spellings), 28):
        if i >= 40:
            raise ValueError("合成が 12 本を超えています")
        examples[i] = normal, encode_raw(keys)
        targeted[i] = hard, encode_raw(keys)
        if timed is not None:
            timed[i] = changed[0], encode_raw(keys)
        if mixed is not None:
            mixed[i] = changed[1], encode_raw(keys)
        japanese[i] = keys, accepted
    batches = {"matched": collate(examples), "targeted": collate(targeted)}
    if timed is not None:
        batches["timed"] = collate(timed)
        focus.stats["wider_batches"] += int(batches["timed"][0].shape[1] >
            max(batches[k][0].shape[1] for k in ("matched", "targeted")))
    # dropout に同じサイズの乱数を使うため、パディングの幅もそろえる。
    width = max(x.shape[1] for x, *_ in batches.values())
    if timed is not None:
        del batches["matched"]
    if mixed is not None:
        # 前回の timing とバッチ幅を完全にそろえてから混合版へ差し替える。
        del batches["timed"]
        batches["mixed"] = collate(mixed)
        if batches["mixed"][0].shape[1] > width:
            raise ValueError("混合版の長さが両方の元データを超えました")
    for k, (x, *rest) in batches.items():
        batches[k] = (F.pad(x, (0, 0, 0, width - x.shape[1])), *rest)
    return batches, japanese


def save(path, state, arch, args, variant, seeds):
    with path.open("xb") as f:
        torch.save({"model": state, "arch": arch, "step": args.steps,
                    "args": {**vars(args), "variant": variant, "seeds": seeds,
                             "finetuned_from": BASE.name}}, f)


def train_pair(args, seed, device, base, items, corpus, out, pool, weights):
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    en = iter(FutoSamples(seed=seed))
    focus = FocusedSamples(pool, seed, timing=args.timing, mix=args.mix) if pool is not None else None
    models = {k: load_encoder(base).to(device).train() for k in weights}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.01) for k, m in models.items()}
    history, counts = [], {k: Counter() for k in weights}
    for step in range(1, args.steps + 1):
        batches, japanese = make_batches(items, corpus, en, rng, focus)
        row = {}
        for k, model in models.items():
            x, lens, y, sizes = batches[k]
            torch.manual_seed(seed * 100000 + step)
            opt = opts[k]
            opt.param_groups[0]["lr"] = args.lr * min(1., step / 20)
            opt.zero_grad(set_to_none=True)
            lp, lengths = model(x.to(device), lens.to(device))
            loss, ctc, extra, pairs = objective(lp.float().cpu(), lengths.cpu(), y, sizes, japanese, weights[k])
            if step == 1 and k == "contrast" and not np.isclose(row["ctc"], ctc, atol=1e-6):
                raise RuntimeError("初回の CTC が一致しません")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            row[k] = ctc
            if weights[k]:
                row["extra" if k == "contrast" else k + "_extra"] = extra
                counts[k].update(pairs)
        history.append(row)
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(seed, step, {k: round(v, 5) for k, v in row.items()},
                  f"{time.monotonic() - start:.1f}s", flush=True)
    arch = torch.load(base, map_location="cpu")["arch"]
    for k, model in models.items():
        save(out / f"{k}_{seed}.pt", model.cpu().state_dict(), arch, args, k, [seed])
    with (out / f"train_{seed}.json").open("x", encoding="utf-8") as f:
        log = {"training": history, "pairs": counts["contrast"] if focus is None else counts}
        if focus is not None:
            log["synthesis"] = focus.stats
            log["pool"] = {pair: len(rows) for pair, rows in pool.items()}
        json.dump(log, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--weight", type=float, default=1.)
    ap.add_argument("--focus", action="store_true", help="同じ訓練語の組で通常合成と重点合成を比較")
    ap.add_argument("--timing", action="store_true", help="重点合成で通過する h/g の減速を変えて比較")
    ap.add_argument("--mix", action="store_true", help="従来の減速と変更後の減速を約半分ずつ混ぜる")
    ap.add_argument("--run", default="paired")
    args = ap.parse_args()
    if args.timing and not args.focus:
        ap.error("--timing には --focus が必要です")
    if args.mix and not args.timing:
        ap.error("--mix には --focus --timing が必要です")
    if (Path(args.run).name != args.run or args.run in ("", "..") or len(set(args.seeds)) != len(args.seeds)
            or args.steps < 1 or args.weight <= 0 or args.lr <= 0):
        ap.error("出力名、種、回数、係数、学習率を確認してください")
    out = OUT / args.run
    out.mkdir(parents=True, exist_ok=False)
    frozen = OUT / "frozen_X.pt"
    if not frozen.exists():
        with frozen.open("xb") as f:
            f.write(BASE.read_bytes())
    if frozen.read_bytes() != BASE.read_bytes():
        raise RuntimeError("X と控えが一致しません")
    from finetune_personal import items_of
    from finetune_real import set_targets
    torch.set_num_threads(4)
    items = items_of("words")
    if len(items) != 514:
        raise ValueError("学習用の 217 本と練習用の 297 本を確認してください")
    set_targets(load_encoder(frozen), items, "cpu")
    corpus = Corpus("train")
    pool = pair_pool(corpus) if args.focus else None
    weights = ({"matched": args.weight, "targeted": args.weight} if args.focus else
               {"ctc": 0., "contrast": args.weight})
    if args.timing:
        weights = {"targeted": args.weight, ("mixed" if args.mix else "timed"): args.weight}
    print(torch.__version__, vars(args), flush=True)
    for seed in args.seeds:
        train_pair(args, seed, args.device, frozen, items, corpus, out, pool, weights)
    for k in weights:
        ck = [torch.load(out / f"{k}_{s}.pt", map_location="cpu") for s in args.seeds]
        mean = {p: torch.stack([c["model"][p] for c in ck]).mean(0) for p in ck[0]["model"]}
        save(out / f"{k}_mean.pt", mean, ck[0]["arch"], args, k, args.seeds)


if __name__ == "__main__":
    main()
