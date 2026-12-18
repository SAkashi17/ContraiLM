"""「隣のキー」の読み違いは、指の位置の決まったずれのせいか（学習なし）。2026-12-16
 (1) キーごとに、指がいちばん近づいた点の、キーの中心からのずれ（中央値）。(2) 線全体を (dx, dy) ずらして読み取り部 C に読ませた文字の誤り。
 ずらす量は前の線 281 本で選び、新しい 100 文の線で 1 回確かめる。線の座標は書き出さない。"""
import collections, os, sys
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True; HERE = Path(__file__).resolve().parent; CMP = HERE.parents[1] / "nazori-ios" / "compare"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp"), str(CMP)]
import data, new_run, stitch
from encoder import greedy, load_encoder
from eval_pilot import spellings
from eval_stitch import lines, ops
from feats import featurize
from stitch import KID, XY, align
from swipe_llm import pad_feats
torch.set_num_threads(4); enc = load_encoder(HERE / "results/st_enc_stitcho_rw.pt").eval()


@torch.no_grad()
def read(S, dx=0., dy=0.):
    out = [None] * len(S); F = [featurize(np.asarray(P, float) + np.array([dx, dy, 0.])) for P in S]; o = np.argsort([len(f) for f in F])
    for i in range(0, len(o), 16):
        j = o[i:i + 16]; lp, ol = enc(*pad_feats([F[k] for k in j]))[:2]
        for q, k in enumerate(j): out[k] = greedy(lp[q], int(ol[q]))
    return out


old = [(P, spellings(k)) for _, _, k, P in lines()]; new = [([s for s in data.for_ours(i)], spellings(i["reading"])) for i in new_run.load()]
def err_old(dx, dy): H = read([P for P, _ in old], dx, dy); E = [min((ops(h, g)[0], len(g)) for g in G) for h, (_, G) in zip(H, old)]; return np.array(E, float)  # noqa: E704
def err_new(dx, dy):  # noqa: E302
    H = read([P for S, _ in new for P in S], dx, dy); E = []; k = 0
    for S, G in new: h = "".join(H[k:k + len(S)]); k += len(S); E.append(min((ops(h, g)[0], len(g)) for g in G))
    return np.array(E, float)
D = (-.3, -.2, -.1, 0., .1, .2, .3); rate = lambda E: E[:, 0].sum() / E[:, 1].sum()  # noqa: E305,E731
T = {(dx, 0.): rate(err_old(dx, 0.)) for dx in D} | {(0., dy): rate(err_old(0., dy)) for dy in D}
print("前の 281 本：左右にずらす", {d: f"{T[d, 0.]:.1%}" for d in D}); print("前の 281 本：上下にずらす", {d: f"{T[0., d]:.1%}" for d in D})
b = min(T, key=T.get); e0, e1 = err_new(0., 0.), err_new(*b); rng = np.random.default_rng(0); w = rng.integers(0, 100, (10000, 100)); q = (e1[:, 0] - e0[:, 0])[w].sum(1) / e0[:, 1][w].sum(1)
print(f"選んだずらし {b}：新しい 100 文 {rate(e0):.1%} → {rate(e1):.1%}（差 {rate(e1) - rate(e0):+.1%}、95% {np.percentile(q, 2.5):+.1%}〜{np.percentile(q, 97.5):+.1%}）")
stitch.MAX_DIST = 1.5; O = collections.defaultdict(list); H = read([P for S, _ in new for P in S]); k = 0
for S, G in new:
    h = "".join(H[k:k + len(S)]); k += len(S)
    if len(S) != 1 and min(ops(h, g)[0] for g in G) > 3: continue
    g = min(G, key=lambda g: ops(h, g)[0])
    if len(S) == 1: segs = [(S[0], g)]
    else:                                                            # 複数の線は、読み取り部の答えの長さに沿って綴りを分ける（よく読めた文だけ）
        import difflib; segs = []; a = 0; m = difflib.SequenceMatcher(None, h, g, autojunk=False); pos = 0
        for P, hh in zip(S, H[k - len(S):k]):
            pos += len(hh); c = len(g) if P is S[-1] else max([bb + n + min(0, pos - aa - n) for aa, bb, n in m.get_matching_blocks() if aa < pos] or [a]); segs.append((P, g[a:c])); a = c
    for P, s in segs:
        c = "".join(x for i, x in enumerate(s) if i == 0 or s[i - 1] != x)
        if not c: continue
        P = np.asarray(P, float); idx = align(P, np.array([KID[x] for x in c]))
        if idx is None: continue
        for x, i in zip(c, idx): O[x].append(P[i, :2] - XY[KID[x]])
A = np.concatenate([np.array(v) for v in O.values()]); print(f"いちばん近い点のずれ：全部 {len(A)} 点 横 {np.median(A[:, 0]):+.2f}、縦 {np.median(A[:, 1]):+.2f}（キーの幅＝1、右と下が＋）")
for x in "ghrtuiosn": v = np.array(O[x]); print(f"  {x}: {len(v)} 点 横 {np.median(v[:, 0]):+.2f}（四分位 {np.percentile(v[:, 0], 25):+.2f}〜{np.percentile(v[:, 0], 75):+.2f}）、縦 {np.median(v[:, 1]):+.2f}")
