"""通常の追加学習と、同じ入力の隣接 1 文字に対照損失を加えた追加学習を比較する。

python train_lm_adjacent.py --device mps --run kana
python train_lm_adjacent.py --device mps --run teacher_kl --lr 1e-5 --steps 40 --kl-weight 2
"""
import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from lm_adjacent_model import KL_ARMS, STANDARD_ARMS, OUT, SOURCES, adapt, restore
from lm_adjacent_data import Examples
from swipe_llm import collate_sents


def locations(labels, tags):
    """正解の 1 文字を出す直前の位置。読みの前の軌跡の長さは行ごとに異なる。"""
    starts = (labels != -100).int().argmax(dim=1).tolist()
    coords = []
    for i, tag in enumerate(tags):
        if tag is None:
            continue
        col = starts[i] + tag.index
        if col < 1 or int(labels[i, col]) != tag.positive or tag.positive == tag.negative:
            raise ValueError("対照位置が正解と一致しません")
        coords.append((i, col-1, tag.positive, tag.negative))
    if not coords:
        raise ValueError("対照位置がありません")
    return torch.tensor(coords, dtype=torch.long).T.contiguous()


def objective(logits, labels, coords, weight):
    """同じ軌跡と正解接頭辞のもとで、指定された隣の 1 文字の確率を正解と比較する。"""
    labels_next = labels[:, 1:].reshape(-1)
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels_next)
    i, j, pos, neg = coords.unbind()
    gap = logits[i, j, pos] - logits[i, j, neg]
    extra = F.softplus(-gap).mean()
    loss = ce + weight * extra if weight else ce
    return loss, torch.stack((ce.detach(), extra.detach(), (gap.detach() > 0).float().mean()))


def protected_positions(labels, coords):
    """次トークンの教師信号があり、対照対象ではない予測位置。"""
    valid = labels[:, 1:] != -100
    valid[coords[0], coords[1]] = False
    if not valid.any():
        raise ValueError("KL 制約をかける位置がありません")
    return valid


def teacher_kl(student_logits, teacher_logits, valid):
    """全語彙にわたる KL(教師 || 生徒) を指定位置で平均。温度は 1。"""
    teacher = F.log_softmax(teacher_logits.detach()[:, :-1].float(), dim=-1)
    student = F.log_softmax(student_logits[:, :-1].float(), dim=-1)
    divergence = (teacher.exp() * (teacher - student)).sum(dim=-1)
    return (divergence * valid).sum() / valid.sum()


def deterministic_logits(lm, inputs, mask):
    """KL を測るときだけドロップアウトを止める。生徒には勾配を流す。"""
    training = lm.training
    try:
        lm.eval()
        return lm(inputs_embeds=inputs, attention_mask=mask, use_cache=False).logits
    finally:
        lm.train(training)


def parameters(lm):
    return {k: p for k, p in lm.named_parameters() if p.requires_grad}


def state(lm):
    return {k: p.detach().cpu().clone() for k, p in parameters(lm).items()}


def train(args, out):
    t0 = time.monotonic()
    model, tok = restore()
    teacher = None
    arms = STANDARD_ARMS
    columns = ["ce", "pair", "pair_acc"]
    if args.kl_weight:
        arms = KL_ARMS
        columns.append("kl")
        teacher = copy.deepcopy(model.lm).requires_grad_(False).eval().to(args.device)
    torch.manual_seed(41)
    adapt(model, args.rank)
    initial = state(model.lm)
    examples = Examples(tok)
    model.to(args.device)
    models = {arms[0]: model.lm, arms[1]: copy.deepcopy(model.lm)}
    print("LoRA", sum(p.numel() for p in initial.values()), "pool",
          {k: len(v) for k, v in examples.pool.items()}, flush=True)
    for seed in args.seeds:
        opts = {}
        for name, lm in models.items():
            lm.load_state_dict(initial, strict=False)
            opts[name] = torch.optim.AdamW(parameters(lm).values(), lr=args.lr, weight_decay=0.)
        counts = Counter()
        history = []
        for step, (batch, tags) in enumerate(examples.batches(seed, args.steps), 1):
            counts.update(tag.direction for tag in tags if tag)
            x, lens, sizes, targets = collate_sents(batch)
            with torch.no_grad():
                inputs, mask, lab = model.build(x.to(args.device), lens.to(args.device), sizes, targets)
                labels = lab.cpu()
                positions = locations(labels, tags)
                coords = positions.to(args.device)
                if teacher is not None:
                    valid = protected_positions(labels, positions).to(args.device)
                    reference = teacher(inputs_embeds=inputs, attention_mask=mask, use_cache=False).logits
            warm = min(20, args.steps)
            decay = max(0, step-warm) / max(1, args.steps-warm)
            lr = args.lr * min(1., step / warm) * .5 * (1 + math.cos(math.pi * decay))
            record = {"step": step, "lr": lr}
            for name, lm in models.items():
                opt = opts[name]
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                torch.manual_seed(seed*10000+step)
                logits = lm(inputs_embeds=inputs, attention_mask=mask, use_cache=False).logits
                loss, stats = objective(logits, lab, coords, 0. if name == "ce" else args.weight)
                loss.backward()
                del logits, loss
                if teacher is not None:
                    # 先に通常損失の勾配を計算し、同じ重みのまま KL の勾配を足す。
                    with torch.set_grad_enabled(name == "kl"):
                        kl = teacher_kl(deterministic_logits(lm, inputs, mask), reference, valid)
                    if name == "kl":
                        (args.kl_weight * kl).backward()
                    stats = torch.cat((stats, kl.detach().reshape(1)))
                torch.nn.utils.clip_grad_norm_(parameters(lm).values(), 1., error_if_nonfinite=True)
                opt.step()
                record[name] = stats.cpu().tolist()
            if step == 1:
                if max(abs(a-b) for a,b in zip(record[arms[0]], record[arms[1]])) > 1e-5:
                    raise ValueError("初期値の不一致")
                if teacher is not None and abs(record["kl"][-1]) > 1e-6:
                    raise ValueError("教師と学習前の生徒が一致しません")
            history.append(record)
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(seed, step, record[arms[0]], record[arms[1]], f"{time.monotonic()-t0:.1f}s", flush=True)
        for name, lm in models.items():
            weights = state(lm)
            if not all(torch.isfinite(p).all() for p in weights.values()):
                raise ValueError("学習中に非有限値が生じました")
            with (out / f"{name}_{seed}.pt").open("xb") as f:
                torch.save(dict(adapter=weights, args=vars(args), sources=SOURCES, seed=seed, arm=name), f)
        with (out / f"train_{seed}.json").open("x") as f:
            json.dump(dict(history=history, counts=counts, columns=columns), f, indent=1, allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps", choices=["mps", "cpu", "cuda"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seeds", type=int, nargs="+", default=[41,42,43])
    ap.add_argument("--weight", type=float, default=.15)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-weight", type=float, default=0.,
                    help="正の値で、同じ対照学習の KL 制約なし・ありを比較する")
    args = ap.parse_args()
    if (Path(args.run).name != args.run or args.run in ("","..") or args.steps < 1 or args.lr <= 0
            or not math.isfinite(args.kl_weight) or args.kl_weight < 0
            or args.weight <= 0 or args.rank <= 0 or len(set(args.seeds)) != len(args.seeds)):
        ap.error("実験名と学習条件を確認してください")
    torch.set_num_threads(4)
    dest = OUT / args.run
    dest.mkdir(parents=True, exist_ok=False)
    print(vars(args), flush=True)
    train(args, dest)
