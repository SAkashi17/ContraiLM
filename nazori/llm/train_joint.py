"""読み取り部の固定をはずし、言語モデルの側と一緒に学習する。決め方は results/joint/決め方.md。2026-12-16
  python train_joint.py --enc results/st_enc_stitcho_rw.pt --base results/distill/S_T.pt --cands results/distill --dir results/joint --name J1
出力：<dir>/<name>.pt（つなぎ部と LoRA）と <dir>/<name>_enc.pt（読み取り部。distill_x.py の --enc に渡せる）
損失 ＝ 今まで通りの学習（CE）＋ 候補の KL（T と同じ）＋ 単語を保つ項（T と同じ）＋ 読み取り部の CTC（正解の綴り）。読み取り部の学習率は、ほかより小さくする。"""
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np, torch
import distill as D
from feats import encode_raw, featurize
from onestroke import MAX_CTX, N_PROMPT, TRAIN_FORMS, MergeOpts, MixedFormSamples, dev_set_forms, length_reason, load_corpus, parse_mix, synth_fns, synth_form, _pick
from swipe_llm import SEP_OUT, STACK, load_tokenizer, pad_feats, target_ids
from torch.utils.data import DataLoader, get_worker_info


class JointSamples(MixedFormSamples):
    """MixedFormSamples と同じ例（同じ種なら同じ文・同じ線）。なぞりごとの正解の綴りも出す。"""
    def __iter__(self):
        wi = get_worker_info(); w = int(wi.id) if wi else 0; style_fn = synth_fns(self.synth)[1]; rs = np.random.default_rng([self.seed, w, 0]); corpus = load_corpus("train", self.corpus); tok = load_tokenizer(self.size); n = 0
        while True:
            n += 1
            if rs.random() < self.p_word: i = int(rs.choice(len(corpus.words), p=corpus.wp) if rs.random() < 0.5 else rs.integers(len(corpus.words))); sent, word = corpus.words[i], True
            else: sent, word = corpus.sents[int(rs.integers(len(corpus.sents)))], False
            style = style_fn(rs); sp = "hepburn" if rs.random() < 0.5 else "kunrei"; rt = np.random.default_rng([self.seed, w, 1, n]); u = rt.random(); form = "word" if word else _pick(self.forms, u)
            layout = "iphone" if self.p_iphone > 0 and rt.random() < self.p_iphone else "v1"
            trajs, meta = synth_form(sent, rt, "chunk" if word else form, style=style, spelling=sp, dwell=self.dwell, lift=self.lift, synth=self.synth, merge=self.merge, layout=layout)
            f = [featurize(t) for t in trajs]; tgt = target_ids(tok, sent)
            if length_reason([len(x) for x in f], len(tgt), self.n_prompt, self.max_stroke_frames, self.max_sent_frames, self.max_ctx): continue
            yield f, tgt, [encode_raw(k) for k in meta["target_keys"]]


def batches(it, batch, pool=16):                     # train_llm.batches_from と同じ組み方
    while True:
        buf = [next(it) for _ in range(batch * pool)]; buf.sort(key=lambda s: sum(len(f) for f in s[0])); ch = [buf[i:i + batch] for i in range(0, len(buf), batch)]; random.shuffle(ch); yield from ch


def main():
    ap = argparse.ArgumentParser()
    for k, v in dict(enc="", base="", cands="", dir="results/joint", name="J1", steps=3000, batch=8, n_sent=4, n_word=4, lr=1e-4, lr_enc=3e-5, lam=1.0, mu=1.0, warmup=100, seed=0, workers=3, eval_every=500, n_dev=0, device="").items(): ap.add_argument("--" + k, type=type(v), default=v)
    a = ap.parse_args(); out, cd = D.HERE / a.dir, D.HERE / a.cands; out.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.pt").exists(): print("出力があるので飛ばす", a.name); return
    from train_llm import dev_eval
    D.ENC = D.HERE / a.enc; device = D.device_of(a.device); torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    model, tok, ck = D.load_model(D.HERE / a.base, device, train=True); lmp = [p for p in model.parameters() if p.requires_grad]
    for p in model.encoder.parameters(): p.requires_grad_(True)
    encp = list(model.encoder.parameters()); store = {}

    def encode_strokes(x, lens):                     # swipe_llm.SwipeLLM.encode_strokes から、勾配を止める所だけをはずしたもの（混合型は使わない）
        h, ol = model.encoder.hidden(x, lens); store["h"], store["ol"] = h, ol; s, t, d = h.shape; t2 = math.ceil(t / STACK) * STACK
        e = model.proj(torch.nn.functional.pad(h, (0, 0, 0, t2 - t)).reshape(s, t2 // STACK, d * STACK)); el = torch.div(ol + STACK - 1, STACK, rounding_mode="floor"); return [e[i, : int(el[i])] for i in range(s)], [""] * s
    model.encode_strokes = encode_strokes
    big = json.loads((cd / "big.json").read_text(encoding="utf-8")); rows, wrows, dev = D.load_items(cd), D.load_items(cd, "word*.pkl"), D.load_items(cd, "dev.pkl")[: a.n_dev or None]; sep = tok(SEP_OUT, add_special_tokens=False).input_ids
    ds = JointSamples("small", seed=D.CE_SEED + a.seed, p_word=0.3, forms=parse_mix(D.FORMS, TRAIN_FORMS), max_stroke_frames=1024, max_sent_frames=1024, synth="stitcho", merge=MergeOpts(0.1, 0.9), p_iphone=0.5, corpus="r2")
    B = batches(iter(DataLoader(ds, batch_size=None, num_workers=a.workers, persistent_workers=a.workers > 0)), a.batch); parts = dev_set_forms(tok, forms=("merge",), n_sent=min(100, a.n_dev or 100), n_word=min(100, a.n_dev or 100))
    opt = torch.optim.AdamW([{"params": lmp, "lr": a.lr}, {"params": encp, "lr": a.lr_enc}], weight_decay=0.0); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True); rng, rngw, order, hist, t0, M = np.random.default_rng(a.seed), np.random.default_rng([a.seed, 1]), [], [], time.time(), []
    with (out / f"{a.name}.log").open("w", encoding="utf-8") as log:
        def say(m): print(m, flush=True); log.write(m + "\n"); log.flush()

        def check(step):
            d = D.dev_cands(model, dev, big, device); w = {f: dev_eval(model, parts[f], device, sep) for f in ("merge", "word")}; say(f"  dev step {step} 候補の 1 位が正解 {d['top1']:.1%} 先生との KL {d['kl']:.3f} ｜" + "、".join(f"{f} loss {v[0]:.3f} read_acc {v[2]:.3f}" for f, v in w.items())); hist.append({"step": step, **d, **{f"{f}_loss": v[0] for f, v in w.items()}, **{f"{f}_read": v[2] for f, v in w.items()}})
        say(f"{a.name} device={device} 候補の文 {len(rows)}、単語 {len(wrows)}、読み取り部の数値 {sum(p.numel() for p in encp)}、args={vars(a)}"); check(0)
        for step in range(1, a.steps + 1):
            opt.zero_grad(); b = next(B); x, lens = pad_feats([f for s in b for f in s[0]]); ce = model(x.to(device), lens.to(device), [len(s[0]) for s in b], [s[1] for s in b])[0]
            keys = [k for s in b for k in s[2]]; lp = model.encoder.out(store["h"]).float().log_softmax(-1); cl = ctc(lp.transpose(0, 1).cpu(), torch.tensor([i for k in keys for i in k]), store["ol"].cpu(), torch.tensor([len(k) for k in keys])); (ce + a.mu * cl.to(device)).backward()
            while len(order) < a.n_sent: order += [int(i) for i in rng.permutation(len(rows))]
            P = [(rows[i], "T") for i in order[: a.n_sent]]; order = order[a.n_sent:]; P += [(wrows[int(i)], "W") for i in rngw.integers(len(wrows), size=a.n_word)]; kl = 0.0
            for (r, arm), s in zip(P, D.score_cands(model, [r["feats"] for r, _ in P], [r["ids"] for r, _ in P], device)):
                q = torch.tensor(D.targets(r, big, arm), dtype=torch.float32, device=device); l = (s + torch.tensor(D.ALPHA * r["ctc"], dtype=torch.float32, device=device)).log_softmax(-1); kl = kl + (torch.special.xlogy(q, q) - q * l).sum() / (a.n_sent if arm != "W" else a.n_word)
            (a.lam * kl).backward(); torch.nn.utils.clip_grad_norm_(lmp, 1.0); torch.nn.utils.clip_grad_norm_(encp, 1.0); opt.step(); sched.step(); M.append((ce.item(), kl.item(), cl.item()))
            if step % 50 == 0 or step == a.steps: m = np.mean(M, 0); M = []; say(f"step {step} CE {m[0]:.3f} 候補の KL {m[1]:.3f} CTC {m[2]:.3f} {time.time() - t0:.0f}s" + (f" mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB" if device == "cuda" else ""))
            if step % a.eval_every == 0 or step == a.steps: check(step)
    (out / f"{a.name}_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8"); e0 = torch.load(D.ENC, map_location="cpu")
    torch.save({"model": {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()}, "arch": e0.get("arch", {}), "args": vars(a), "step": a.steps}, out / f"{a.name}_enc.pt")
    torch.save({"trainable": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad and not k.startswith("encoder.")}, "args": dict(ck["args"], name=a.name, joint=vars(a)), "step": a.steps, "size": ck["size"], "lora": True, "lora_r": ck.get("lora_r", 16), "encoder": f"{a.dir}/{a.name}_enc.pt", "hybrid": False}, out / f"{a.name}.pt"); print("保存した", a.name)


if __name__ == "__main__":
    main()
