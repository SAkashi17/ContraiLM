"""P01 の文の線で、読み取り部を少しだけ追加学習する（Mac だけ。決め方は results/person/決め方.md）。 python finetune_sent.py X|Y
線の座標は、どこにも書き出さない（重みと、誤りの数だけ）。2026-12-17"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "decoder"), str(HERE.parent / "webapp"), str(HERE.parents[1] / "nazori-ios/compare")]
from torch.utils.data import DataLoader
import onestroke as osk
from encoder import augment, collate, greedy, load_encoder, pad_len
from eval_pilot import spellings
from eval_stitch import lines, ops
from feats import FEAT_DIM, encode_raw, featurize
BASE, O, DEV = HERE / "results/lg_enc_LL1_rw.pt", HERE / "results/person", "mps" if torch.backends.mps.is_available() else "cpu"
STEPS, B, NR, LR, MIX = [0, 25, 50, 100, 200, 400], 64, 16, 2e-4, (("short", .4), ("span", .2), ("whole", .3), ("piece", .1))
CTC = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="sum")


@torch.no_grad()
def logp(m, T):
    m.eval(); out = []
    for t in T:
        f = featurize(t); x = torch.zeros(1, pad_len(len(f)), FEAT_DIM); x[0, :len(f)] = torch.as_tensor(f); lp, ol = m(x.to(DEV), torch.tensor([len(f)]).to(DEV))[:2]; out.append(lp[0, :int(ol[0])].float().cpu())
    return out


def best_spelling(lp, kana):
    c = [g for g in spellings(kana) if len(g) <= len(lp)]; return min(c, key=lambda g: CTC(lp.unsqueeze(1), torch.tensor([encode_raw(g)]), torch.tensor([len(lp)]), torch.tensor([len(g)])).item())


def split_by_line(lps, g):
    """文の綴り g を、いちばん確からしい並べ方（CTC の Viterbi）で線ごとに分ける。"""
    lp = torch.cat(lps).numpy(); y = encode_raw(g); s = [0] + [v for c in y for v in (int(c), 0)]; T, N = len(lp), len(s); D = np.full((T, N), -np.inf); P = np.zeros((T, N), int); D[0, 0], D[0, 1] = lp[0, 0], lp[0, s[1]]
    for t in range(1, T):
        for j in range(N):
            k = [j] + ([j - 1] if j else []) + ([j - 2] if j > 1 and s[j] and s[j] != s[j - 2] else []); b = max(k, key=lambda q: D[t - 1, q]); D[t, j], P[t, j] = D[t - 1, b] + lp[t, s[j]], b
    j = N - 1 if D[-1, N - 1] >= D[-1, N - 2] else N - 2; first = {}
    for t in range(T - 1, -1, -1):
        if j % 2: first[j // 2] = t
        j = P[t, j]
    e = np.cumsum([len(x) for x in lps]); out = [""] * len(lps)
    for i, c in enumerate(g): out[int(np.searchsorted(e, first[i], side="right"))] += c
    return out


def make_items(which, base):
    if which == "A":
        L = lines(); return [{"p": p, "y": best_spelling(lp, k), "g": ("文", str(sid))} for (_, sid, k, p), lp in zip(L, logp(base, [x[3] for x in L]))]
    if which == "W":
        from eval_encoder import load_trials
        R = load_trials(); T = [np.asarray(r["points"], float) for r in R]; return [{"p": t, "y": best_spelling(lp, r["reading"]), "g": ("語", r["reading"])} for r, t, lp in zip(R, T, logp(base, T))]
    import data, new_run
    out = []
    for it in new_run.load():
        S = [np.asarray(s, float) for s in data.for_ours(it)]; lps = logp(base, S); g = best_spelling(torch.cat(lps), it["reading"]); parts = split_by_line(lps, g); assert "".join(parts) == g
        out += [{"p": s, "y": q, "g": ("文", str(it["id"]))} for s, q in zip(S, parts) if q]
    return out


def cer(m, I):
    h = ["".join(greedy(lp, len(lp))) for lp in logp(m, [i["p"] for i in I])]; return sum(ops(a, i["y"])[0] for a, i in zip(h, I)) / sum(len(i["y"]) for i in I)


def train(I, steps, held=None, seed=0):
    torch.manual_seed(seed); m = load_encoder(BASE).to(DEV).train(); r = np.random.default_rng(seed); dl = iter(DataLoader(osk.MixLongSamples(seed=50 + seed, p_futo=.5, mix=MIX, max_frames=512, synth="stitcho"), batch_size=None, num_workers=3)); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=.01); ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True); c = {}
    if held: c[0] = cer(m, held); m.train()
    for k in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = LR * min(1., k / 20)
        b = [(featurize(augment(I[i]["p"], r)), encode_raw(I[i]["y"])) for i in r.integers(len(I), size=NR)]; b = [x for x in b if len(x[0]) <= 1024] + [next(dl)[:2] for _ in range(B - NR)]
        x, n, y, tl = collate(b); lp, ol = m(x.to(DEV), n.to(DEV))[:2]; loss = ctc(lp.transpose(0, 1).float().cpu(), y, ol.cpu(), tl); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        if held and k in STEPS: c[k] = cer(m, held); m.train()
    return m, c


def main():
    n = sys.argv[1]; t0 = time.time(); torch.set_num_threads(3); base = load_encoder(BASE).to(DEV); S = make_items("A" if n == "X" else "B", base); W = make_items("W", base); G = sorted({i["g"] for i in S}); o = np.random.default_rng(7).permutation(len(G)); C = []
    print(f"{n}：文の線 {len(S)} 本（{len(G)} 文）、単語の線 {len(W)} 本、{DEV}", flush=True)
    for k in range(3):
        h = {G[i] for i in o[k::5]}; _, c = train([i for i in S if i["g"] not in h] + W, max(STEPS), [i for i in S if i["g"] in h], k); C.append(c); print(f"  取り分け {k}：" + "  ".join(f"{s}:{v:.3f}" for s, v in c.items()), f"{time.time() - t0:.0f}s", flush=True)
    a = {s: float(np.mean([c[s] for c in C])) for s in STEPS}; s = min(a, key=lambda x: (round(a[x], 4), x)); print("  平均", {k: round(v, 4) for k, v in a.items()}, "→", s, "回", flush=True)
    m, _ = train(S + W, s); ck = torch.load(BASE, map_location="cpu", weights_only=False); ck["model"] = {k: v.detach().cpu() for k, v in m.state_dict().items()}; ck["step"] = s; torch.save(ck, HERE / f"results/ps_enc_{n}.pt"); (O / f"{n}_回数.json").write_text(json.dumps({"curves": C, "mean": a, "steps": s}, ensure_ascii=False)); print(n, "保存した", f"{time.time() - t0:.0f}s")


if __name__ == "__main__": main()
