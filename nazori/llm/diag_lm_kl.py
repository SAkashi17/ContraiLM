"""開発用の実入力で、正しい接頭辞から次の読みを予測した分布が教師からどれだけ動いたか測る。"""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from lm_adjacent_model import KL_ARMS, OUT, adapt, restore, saved_arms
from lm_adjacent_data import Examples
from eval_adjacent import SETS, WORK, kata
from feats import featurize
from swipe_llm import collate_sents
from train_lm_adjacent import locations


@torch.no_grad()
def reference_batches(model, tok, dataset):
    rows = json.loads((WORK / f"{dataset}.json").read_text())
    if len(rows) != SETS[dataset]:
        raise ValueError("開発用の件数が違います")
    for start in range(0, len(rows), 6):
        batch = []
        for row in rows[start:start+6]:
            ids = tok(kata(row["reading"]), add_special_tokens=False).input_ids
            batch.append(([featurize(s) for s in row["strokes"]], ids))
        x, mask, labels = model.build(*collate_sents(batch))
        valid = labels[:, 1:] >= 0
        logits = model.lm(inputs_embeds=x, attention_mask=mask, use_cache=False).logits
        yield x, mask, valid, labels[:, 1:][valid], logits[:, :-1][valid]


@torch.no_grad()
def compare(lm, batches):
    totals = Counter()
    for x, mask, valid, y, reference in batches:
        logits = lm(inputs_embeds=x, attention_mask=mask, use_cache=False).logits[:, :-1][valid]
        # 変化がごく小さい場合も丸めで埋もれないよう、診断では倍精度で集計。
        p = reference.double().log_softmax(-1)
        q = logits.double().log_softmax(-1)
        totals.update(tokens=len(y), kl_sum=float((p.exp() * (p - q)).sum()),
                      top_changed=int((p.argmax(-1) != q.argmax(-1)).sum()),
                      teacher_correct=int((p.argmax(-1) == y).sum()),
                      student_correct=int((q.argmax(-1) == y).sum()))
    totals["kl_mean"] = totals["kl_sum"] / totals["tokens"]
    return dict(totals)


@torch.no_grad()
def training_pairs(run, teacher, tok):
    """実際に抽選した対照位置のうち、学習前から正解が勝っていた数を調べる。"""
    ck = torch.load(run / "kl_mean.pt", map_location="cpu")
    student, _ = restore()
    adapt(student, ck["rank"])
    student.lm.load_state_dict(ck["adapter"], strict=False)
    student.eval()
    student.lm = student.lm.merge_and_unload(safe_merge=True)
    samples = Examples(tok)
    groups = {k: Counter() for k in ("hg", "gh", "other")}
    for seed in ck["args"]["seeds"]:
        for batch, tags in samples.batches(seed, ck["args"]["steps"]):
            selected = [(row, tag) for row, tag in zip(batch, tags) if tag is not None]
            data, targets = zip(*selected)
            x, mask, labels = teacher.build(*collate_sents(data))
            i, j, pos, neg = locations(labels, targets)
            gaps = []
            for lm in (teacher.lm, student.lm):
                logits = lm(inputs_embeds=x, attention_mask=mask, use_cache=False).logits
                gaps.append((logits[i, j, pos] - logits[i, j, neg]).tolist())
            for tag, a, b in zip(targets, *gaps):
                counts = groups.get(tag.direction, groups["other"])
                counts.update(n=1, teacher_wins=int(a > 0), student_wins=int(b > 0),
                              gained=int(a <= 0 < b), lost=int(b <= 0 < a),
                              teacher_margin_gt3=int(a > 3))
    print("学習用の対照位置", groups, flush=True)
    with (run / "training_pairs.json").open("x") as f:
        json.dump(groups, f, indent=2)


def diagnose(run, check_train=False):
    if saved_arms(run) != KL_ARMS:
        raise ValueError("KL 比較の実験名を指定してください")
    torch.set_num_threads(4)
    teacher, tok = restore()
    if check_train:
        return training_pairs(run, teacher, tok)
    references = {d: list(reference_batches(teacher, tok, d)) for d in SETS}
    del teacher
    results = {}
    for arm in ("focus", *KL_ARMS):
        path = OUT / "kana" if arm == "focus" else run
        ck = torch.load(path / f"{arm}_mean.pt", map_location="cpu")
        m, _ = restore()
        adapt(m, ck["rank"])
        m.lm.load_state_dict(ck["adapter"], strict=False)
        m.eval()
        m.lm = m.lm.merge_and_unload(safe_merge=True)
        results[arm] = {k: compare(m.lm, batches) for k, batches in references.items()}
        print(arm, results[arm], flush=True)
        del m
    with (run / "drift.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="teacher_kl")
    ap.add_argument("--training-pairs", action="store_true")
    args = ap.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".."):
        ap.error("実験名を確認してください")
    diagnose(OUT / args.run, args.training_pairs)
