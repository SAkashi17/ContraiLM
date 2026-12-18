"""大きい LLM の選び直しの力を、モデル S に覚えさせる（蒸留）。決め方は results/distill/決め方.md。2026-12-16

  cands   学習の文に合成の線を作り、S で候補を 8 つ出す。候補ごとに S の点数（s0）と CTC の点数も書く（出力は partNN.pkl）
  dev     同じことを、学習に使っていない監視用の文でする（dev.pkl）
  teacher 候補の文を大きい LLM（llm-jp-3-150m）で採点する（big.json）
  stats   候補の中での正解の数を、S の点数・先生の点数で数える
  train   S から続けて学習する。--arm C（今まで通りの学習だけ）／T（先生の並べ方をまねる）／G（正解の読みを選ばせる。大きい LLM は使わない）
  synth   合成の測る文（m1・m2 の 400 文）を読む（<名前>_synth.jsonl）
  real    本物の 180 文を読む。Mac だけで動かす（線は外に出さない）
  python distill.py <段> --help

点数は、どれも「文 1 つの対数尤度の合計」。先生の点数 ＝ s0 ＋ α·CTC ＋ u·log P(文＋「。」)。α 0.5、u 1.0（前に決めた値。選び直さない）。
生徒の点数 ＝ s ＋ α·CTC。候補の中での割合（softmax）を、先生の割合に近づける（KL）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "decoder")]
import jaconv  # noqa: E402
import torch  # noqa: E402

OUT = HERE / "results" / "distill"
S_CKPT = HERE / "results/stitch_lm/llm_s3_small_merge_encC_stitcho.pt"
ENC = HERE / "results/st_enc_stitcho_rw.pt"
BIG = "llm-jp/llm-jp-3-150m"
ALPHA, U, BEAMS = 0.5, 1.0, 8
FORMS = "merge:0.6,chunk:0.2,one:0.2"                     # S の学習と同じ割合
CAND_SEED, CE_SEED, DEV_SEED, TEST_SEED = 5000, 900, 20261216, 20261217


def device_of(name: str) -> str:
    return name or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load_model(ckpt: Path, device: str, train: bool = False):
    """S と同じ形のモデル。train=True なら、途中の計算を覚えておくための省メモリの仕組みを切る（速い）。"""
    from projnorm import apply_lead
    from swipe_llm import build_model
    ck = torch.load(ckpt, map_location="cpu")
    model, tok = build_model(ENC, ck["size"], lora=True, r=ck.get("lora_r", 16), grad_ckpt=False)
    apply_lead(model, ck["args"]["lead"])
    miss = model.load_state_dict(ck["trainable"], strict=False)
    assert not miss.unexpected_keys, miss.unexpected_keys[:3]
    want = {k for k, p in model.named_parameters() if p.requires_grad}
    assert want == set(ck["trainable"]), "重みの名前が合わない"
    model.to(device)
    model.train(train); model.encoder.eval()
    return model, tok, ck


def cand_ids(tok, reading: str, surface: str) -> list[int]:
    from swipe_llm import SEP_OUT
    return tok(reading + SEP_OUT + surface, add_special_tokens=False).input_ids + [tok.eos_token_id]


def score_cands(model, feats: list[list[np.ndarray]], cands: list[list[list[int]]], device: str) -> list[torch.Tensor]:
    """文ごとに、候補（トークン列）の対数尤度の合計を返す。なぞりの部分は文ごとに 1 回だけ計算して使い回す。勾配も流れる。"""
    from swipe_llm import pad_feats
    x, lens = pad_feats([f for fs in feats for f in fs])
    strokes, _ = model.encode_strokes(x.to(device), lens.to(device))
    pres, k = [], 0
    for fs in feats:
        pres.append(model.prefix(strokes[k:k + len(fs)])); k += len(fs)
    plen = torch.tensor([len(p) for p in pres], device=device)
    Lp = int(plen.max())
    inp = torch.stack([torch.nn.functional.pad(p, (0, 0, 0, Lp - len(p))) for p in pres])
    att = (torch.arange(Lp, device=device)[None] < plen[:, None]).long()
    pos = torch.arange(Lp, device=device)[None].expand(len(pres), -1)
    out = model.lm(inputs_embeds=inp, attention_mask=att, position_ids=pos, use_cache=True)
    last = out.logits[torch.arange(len(pres), device=device), plen - 1].float().log_softmax(-1)          # 候補の 1 番目のトークンの分
    own = torch.tensor([i for i, cs in enumerate(cands) for _ in cs], device=device)
    flat = [c for cs in cands for c in cs]
    Lt = max(map(len, flat))
    ids = torch.tensor([c + [0] * (Lt - len(c)) for c in flat], device=device)
    tmask = torch.tensor([[1] * len(c) + [0] * (Lt - len(c)) for c in flat], device=device)
    cache = out.past_key_values
    cache.batch_select_indices(own)
    pos2 = plen[own][:, None] + torch.arange(Lt, device=device)[None]
    out2 = model.lm(input_ids=ids, attention_mask=torch.cat([att[own], tmask], 1), position_ids=pos2, past_key_values=cache, use_cache=True)
    lp = out2.logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
    s = last[own, ids[:, 0]] + (lp * tmask[:, 1:]).sum(-1)
    return list(s.split([len(c) for c in cands]))


# ---------------------------------------------------------------- 候補を作る

def one_item(model, tok, device, feats, gold_r: str, gold_s: str, info: dict) -> dict:
    """1 文：ビーム探索で候補を出し、正解も足して、同じ採点のしかたで点数を付ける。"""
    from decode import CTCGuide, beam_decode
    from swipe_llm import pad_feats
    beam = [c for c in beam_decode(model, tok, feats, device, beams=BEAMS, alpha=ALPHA, nbest=BEAMS) if c["surface"]]
    cands = [(c["reading"], c["surface"]) for c in beam]
    cands = list(dict.fromkeys(cands))
    n_beam = len(cands)
    if (gold_r, gold_s) not in cands:
        cands.append((gold_r, gold_s))
    with torch.no_grad():
        x, lens = pad_feats(feats)
        lp, ol = model.encoder(x.to(device), lens.to(device))
        lp = lp.float().cpu().numpy()
        guide = CTCGuide([lp[j, : int(ol[j])] for j in range(len(feats))])
        ids = [cand_ids(tok, r, s) for r, s in cands]
        s0 = score_cands(model, [feats], [ids], device)[0].cpu().numpy()
    return {**info, "feats": [np.asarray(f, np.float32) for f in feats], "gold": (gold_r, gold_s), "cands": cands, "n_beam": n_beam,
            "ids": ids, "s0": s0.astype(np.float64), "ctc": np.array([guide.score(r, True) for r, _ in cands]),
            "beam_lm": [c["lm"] for c in beam]}


def train_items(seed: int, words: bool = False):
    """学習の文から、合成の線を次々に作る（words=True なら単語だけ。変更 1）。S の学習と同じ作り方で、種だけ違う。"""
    from onestroke import TRAIN_FORMS, MergeOpts, MixedFormSamples, load_corpus, parse_mix
    ds = MixedFormSamples("small", seed=seed, p_word=1.0 if words else 0.0, forms=parse_mix(FORMS, TRAIN_FORMS), max_stroke_frames=1024, max_sent_frames=1024,
                          synth="stitcho", merge=MergeOpts(0.1, 0.9), p_iphone=0.5, corpus="r2")
    corpus = load_corpus("train", "r2")
    for feats, _, tag in ds:
        s = corpus.sents[tag["sid"]] if tag["sid"] >= 0 else corpus.words[-1 - tag["sid"]]
        yield feats, gold_reading(s), s["surface"], {"sid": tag["sid"], "form": tag["form"]}


def gold_reading(sent: dict) -> str:
    return jaconv.hira2kata("".join(c["reading"] for c in sent["chunks"]))


def test_items(spec: str, seed: int):
    """評価用の文（学習に使っていない）に、本物に近い合成の線を付ける。形は「まとめる」、キーの配置は半分ずつ。文の番号ごとに乱数を決める。"""
    from encoder import Corpus
    from feats import featurize
    from onestroke import MergeOpts, parse_idx, synth_form
    sents = Corpus("test").sents
    for i in parse_idx(spec):
        rng = np.random.default_rng([seed, i])
        layout = "iphone" if rng.random() < 0.5 else "v1"
        trajs, _ = synth_form(sents[i], rng, "merge", synth="stitcho", merge=MergeOpts(0.1, 0.9), layout=layout)
        yield [featurize(t) for t in trajs], gold_reading(sents[i]), sents[i]["surface"], {"sid": i, "form": "merge"}


def write_items(it, path: Path, n: int, device: str, ckpt: Path) -> None:
    if path.exists():
        print("出力があるので飛ばす", path.name); return
    model, tok, _ = load_model(ckpt, device)
    t0, rows = time.time(), []
    for feats, r, s, info in it:
        rows.append(one_item(model, tok, device, feats, r, s, info))
        if len(rows) % 50 == 0:
            print(f"{path.name} {len(rows)}/{n} {time.time() - t0:.0f}s", flush=True)
        if len(rows) >= n:
            break
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(rows, f, protocol=4)
    tmp.rename(path)
    print(f"{path.name} できた {len(rows)} 文 {time.time() - t0:.0f}s", flush=True)


def cmd_cands(a):
    if a.threads: torch.set_num_threads(a.threads)
    if a.words: write_items(train_items(CAND_SEED + 500 + a.part, True), a.out / f"word{a.part:02d}.pkl", a.n, device_of(a.device), S_CKPT)
    else: write_items(train_items(CAND_SEED + a.part), a.out / f"part{a.part:02d}.pkl", a.n, device_of(a.device), S_CKPT)


def cmd_dev(a):
    if a.threads: torch.set_num_threads(a.threads)
    write_items(test_items("mon", DEV_SEED), a.out / "dev.pkl", a.n or 10 ** 9, device_of(a.device), S_CKPT)


def load_items(d: Path, names: str = "part*.pkl") -> list[dict]:
    rows = []
    for p in sorted(d.glob(names)):
        with p.open("rb") as f:
            rows += pickle.load(f)
    return rows


def cmd_teacher(a):
    from eval_biglm import BigLM
    p = a.out / "big.json"
    big = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    todo = sorted({s for r in load_items(a.out) + load_items(a.out, "dev.pkl") for _, s in r["cands"]} - set(big), key=len)
    print("採点する文", len(todo), flush=True)
    if not todo:
        return
    lm, t0 = BigLM(BIG, device_of(a.device)), time.time()
    for k in range(0, len(todo), 6400):
        part = todo[k:k + 6400]
        big.update(zip(part, lm.score(part, batch=a.batch)))
        print(k + len(part), f"{time.time() - t0:.0f}s", flush=True)
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(big, ensure_ascii=False), encoding="utf-8"); tmp.rename(p)


def targets(r: dict, big: dict, arm: str) -> np.ndarray:
    """候補の中での、めざす割合。T：先生の点数の割合。G：読みが正解の候補だけに、S の点数の割合で配る。W：S の点数の割合のまま（単語を保つ項。変更 1）。"""
    t = r["s0"] + ALPHA * r["ctc"]
    if arm == "T":
        t = t + U * np.array([big[s] for _, s in r["cands"]])
    elif arm == "G":
        t = np.where([c[0] == r["gold"][0] for c in r["cands"]], t, -np.inf)
    e = np.exp(t - t.max())
    return e / e.sum()


def cmd_stats(a):
    big = json.loads((a.out / "big.json").read_text(encoding="utf-8"))
    for name, rows in (("学習の文", load_items(a.out)), ("監視用の文", load_items(a.out, "dev.pkl"))):
        if not rows:
            continue
        for form in ["全部"] + sorted({r["form"] for r in rows}):
            R = [r for r in rows if form in ("全部", r["form"])]
            top = lambda r, t, n: r["cands"][int(np.argmax(t[:n]))][0] == r["gold"][0]  # noqa: E731
            sb = lambda r: r["s0"] + ALPHA * r["ctc"]  # noqa: E731
            tb = lambda r: sb(r) + U * np.array([big[s] for _, s in r["cands"]])  # noqa: E731
            n = len(R)
            own, tea = [top(r, sb(r), r["n_beam"]) for r in R], [top(r, tb(r), r["n_beam"]) for r in R]
            inb = [any(c[0] == r["gold"][0] for c in r["cands"][: r["n_beam"]]) for r in R]
            plus, minus = sum(t and not o for t, o in zip(tea, own)), sum(o and not t for t, o in zip(tea, own))
            print(f"{name} {form} {n} 文：S の 1 位 {sum(own) / n:.1%}、先生の 1 位 {sum(tea) / n:.1%}（+{plus}／−{minus}）、候補 8 つの中に正解 {sum(inb) / n:.1%}、読みの種類 {np.mean([len({c[0] for c in r['cands'][: r['n_beam']]}) for r in R]):.1f}")
        d = [abs(x - y) for r in rows for x, y in zip(r["s0"], r["beam_lm"])]
        print(f"  採点のしかたの確かめ：ビーム探索の点数との差 中央値 {np.median(d):.4f}、95% 点 {np.percentile(d, 95):.4f}、最大 {max(d):.3f}")


# ---------------------------------------------------------------- 学習

@torch.no_grad()
def dev_cands(model, dev, big, device, batch: int = 8) -> dict:
    """監視用の文の候補を、今のモデルで並べ直す：1 位の読みが正解か、先生の割合との近さ（KL）。"""
    model.eval()
    ok, kl = 0, 0.0
    for k in range(0, len(dev), batch):
        B = dev[k:k + batch]
        for r, s in zip(B, score_cands(model, [r["feats"] for r in B], [r["ids"] for r in B], device)):
            t = s.double().cpu().numpy() + ALPHA * r["ctc"]
            ok += r["cands"][int(t[: r["n_beam"]].argmax())][0] == r["gold"][0]
            q = targets(r, big, "T"); lp = t - t.max(); lp = lp - np.log(np.exp(lp).sum())
            kl += float((q * (np.log(q + 1e-30) - lp)).sum())
    model.train(); model.encoder.eval()
    return {"top1": ok / len(dev), "kl": kl / len(dev)}


def cmd_train(a):
    from torch.utils.data import DataLoader
    from onestroke import TRAIN_FORMS, MergeOpts, MixedFormSamples, dev_set_forms, new_stats, parse_mix, strip_meta
    from train_llm import batches_from, dev_eval
    from swipe_llm import SEP_OUT
    name = a.name or f"S_{a.arm}"
    final = a.out / f"{name}.pt"
    if final.exists():
        print("出力があるので飛ばす", final.name); return
    device = device_of(a.device)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    model, tok, ck = load_model(S_CKPT, device, train=True)
    params = [p for p in model.parameters() if p.requires_grad]
    sep = tok(SEP_OUT, add_special_tokens=False).input_ids
    big = json.loads((a.out / "big.json").read_text(encoding="utf-8"))
    rows = load_items(a.out) if a.arm != "C" else []
    wrows = load_items(a.out, "word*.pkl") if a.arm != "C" and a.n_word else []
    assert not a.n_word or a.arm == "C" or wrows, "単語の候補がない"
    dev = load_items(a.out, "dev.pkl")[: a.n_dev or None]
    ds = MixedFormSamples("small", seed=CE_SEED + a.seed, p_word=0.3, forms=parse_mix(FORMS, TRAIN_FORMS), max_stroke_frames=1024, max_sent_frames=1024,
                          synth="stitcho", merge=MergeOpts(0.1, 0.9), p_iphone=0.5, corpus="r2")      # S の学習と同じ作り方、違う種
    dl = DataLoader(ds, batch_size=None, num_workers=a.workers, persistent_workers=a.workers > 0)
    batches = batches_from(strip_meta(iter(dl), new_stats()), a.batch)
    parts = dev_set_forms(tok, forms=("merge",), n_sent=min(100, a.n_dev or 100), n_word=min(100, a.n_dev or 100))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    rng, rngw, order, hist, t0 = np.random.default_rng(a.seed), np.random.default_rng([a.seed, 1]), [], [], time.time()

    def pick(n):
        nonlocal order
        while len(order) < n:
            order += [int(i) for i in rng.permutation(len(rows))]
        out, order = order[:n], order[n:]
        return [rows[i] for i in out]

    with (a.out / f"{name}.log").open("w", encoding="utf-8") as log:
        def say(m):
            print(m, flush=True); log.write(m + "\n"); log.flush()

        def check(step):
            d = dev_cands(model, dev, big, device)
            w = {f: dev_eval(model, parts[f], device, sep) for f in ("merge", "word")}
            say(f"  dev step {step} 候補の 1 位が正解 {d['top1']:.1%} 先生との KL {d['kl']:.3f} ｜" + "、".join(f"{f} loss {v[0]:.3f} read_acc {v[2]:.3f}" for f, v in w.items()))
            hist.append({"step": step, **d, **{f"{f}_loss": v[0] for f, v in w.items()}, **{f"{f}_read": v[2] for f, v in w.items()}})

        say(f"{name} device={device} 候補の文 {len(rows)}、単語 {len(wrows)}、監視用 {len(dev)}、args={ {k: str(v) for k, v in vars(a).items() if k != 'fn'} }")
        check(0)
        ce_m, kl_m = [], []
        for step in range(1, a.steps + 1):
            opt.zero_grad()
            x, lens, counts, tg = next(batches)
            ce = model(x.to(device), lens.to(device), counts, tg)[0]
            ce.backward(); ce_m.append(ce.item())
            if a.arm != "C":
                B = [(r, a.arm) for r in pick(a.n_sent)]
                if wrows: B += [(wrows[int(i)], "W") for i in rngw.integers(len(wrows), size=a.n_word)]
                kl = 0.0
                for (r, arm), s in zip(B, score_cands(model, [r["feats"] for r, _ in B], [r["ids"] for r, _ in B], device)):
                    q = torch.tensor(targets(r, big, arm), dtype=torch.float32, device=device)
                    lp = (s + torch.tensor(ALPHA * r["ctc"], dtype=torch.float32, device=device)).log_softmax(-1)
                    kl = kl + (torch.special.xlogy(q, q) - q * lp).sum() / (a.n_sent if arm != "W" else a.n_word)
                (a.lam * kl).backward(); kl_m.append(kl.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if step % 50 == 0 or step == a.steps:
                mem = f" mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB" if device == "cuda" else ""
                say(f"step {step} CE {np.mean(ce_m):.3f}" + (f" 候補の KL {np.mean(kl_m):.3f}" if kl_m else "") + f" lr {sched.get_last_lr()[0]:.1e} {time.time() - t0:.0f}s{mem}")
                ce_m, kl_m = [], []
                if device == "mps": torch.mps.empty_cache()
            if step % a.eval_every == 0 or step == a.steps:
                check(step)
    args = dict(ck["args"], name=name, distill={k: str(v) for k, v in vars(a).items() if k != "fn"}, init=str(S_CKPT.relative_to(HERE)), encoder=str(ENC.relative_to(HERE)))
    (a.out / f"{name}_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    tmp = final.with_suffix(".tmp")
    torch.save({"trainable": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}, "args": args, "step": a.steps,
                "size": ck["size"], "lora": True, "lora_r": ck.get("lora_r", 16), "encoder": str(ENC.relative_to(HERE)), "hybrid": False}, tmp)
    tmp.rename(final)
    print("保存した", final)


# ---------------------------------------------------------------- 測る（ふだんと同じ読み方：ビーム 8、α 0.5）

def ckpt_of(name: str) -> Path:
    return S_CKPT if name == "S" else OUT / f"{name}.pt"


def decode_items(items, path: Path, ckpt: Path, device: str) -> None:
    from decode import beam_decode
    if path.exists():
        print("出力があるので飛ばす", path.name); return
    model, tok, _ = load_model(ckpt, device)
    t0, tmp = time.time(), path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for k, (feats, r, s, info) in enumerate(items, 1):
            c = beam_decode(model, tok, feats, device, beams=BEAMS, alpha=ALPHA, nbest=BEAMS)
            f.write(json.dumps({**info, "gold": [r, s], "cands": c}, ensure_ascii=False) + "\n"); f.flush()
            if k % 50 == 0: print(path.name, k, f"{time.time() - t0:.0f}s", flush=True)
    tmp.rename(path)
    print("読んだ", path.name, f"{time.time() - t0:.0f}s", flush=True)


def cmd_synth(a):
    if a.threads: torch.set_num_threads(a.threads)
    import itertools
    it = itertools.chain(test_items("m1", TEST_SEED), test_items("m2", TEST_SEED))
    decode_items(itertools.islice(it, a.n or None), a.out / f"{a.name}_synth.jsonl", ckpt_of(a.name), device_of(a.device))


def cmd_real(a):
    """本物の 180 文（前の 80 文＋新しい 100 文）。この Mac の中だけで読む。"""
    cmp_dir = HERE.parents[1] / "nazori-ios" / "compare"
    sys.path[:0] = [str(HERE.parent / "webapp"), str(cmp_dir)]
    import data
    from feats import featurize
    torch.set_num_threads(a.threads or 4)

    def items():
        import new_run
        for it in data.load(("m2", "c1", "s40")) + new_run.load():
            yield [featurize(s) for s in data.for_ours(it)], it["reading"], it["surface"], {"id": it["id"], "set": it["set"]}
    decode_items(items(), a.out / f"{a.name}_real.jsonl", ckpt_of(a.name), "cpu")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    def add(cmd, fn, **extra):
        p = sub.add_parser(cmd); p.set_defaults(fn=fn)
        p.add_argument("--out", type=Path, default=OUT); p.add_argument("--device", default=""); p.add_argument("--threads", type=int, default=0)
        for k, v in extra.items():
            p.add_argument("--" + k, type=type(v), default=v)
        return p
    add("cands", cmd_cands, part=0, n=2500, words=0)
    add("dev", cmd_dev, n=0)
    add("teacher", cmd_teacher, batch=64)
    add("stats", cmd_stats)
    p = add("train", cmd_train, name="", steps=3000, batch=8, n_sent=4, lr=1e-4, lam=1.0, warmup=100, seed=0, workers=3, eval_every=500, n_dev=0, n_word=0)
    p.add_argument("--arm", choices=["C", "T", "G"], required=True)
    add("synth", cmd_synth, name="S", n=0)
    add("real", cmd_real, name="S")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.fn(a)


if __name__ == "__main__":
    main()
