"""止まった時間だけが違う線の組を混ぜて、読み取り部を学習する。決め方は results/pairs/決め方.md。2026-12-16

ねらい：読み取り部は、重なる文字（きって の tt）での止まりをほとんど見ていない。線の形や文字の並びだけで当てられてしまうためと見ている。
そこで、形がまったく同じ線を 2 本作る。片方はそのまま（正解 kite）、片方は 1 つのキーの上の時間だけを伸ばす（正解 kitte）。
2 本は必ず同じ数だけ出るので、時間を見ないと、どちらかは分からない。綴りの半分は、実在の文節、半分は意味のない並び。

学習の輪は train_encoder_os.py をそのまま使い、データの所だけを差し替える。

  python train_pairs.py train --p_pair 0.3 -- <train_encoder_os.py の引数>      # 条件 P。--p_pair 0 なら条件 H（止まりを強めるだけ、組はなし）
  python train_pairs.py check 名前=重み …                                         # 合成の組（学習とは別の種）を、どれだけ見分けられるか
  python train_pairs.py calib                                                     # 合成の組の、キーの上の時間
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "decoder"), str(HERE.parent / "webapp")]
from torch.utils.data import IterableDataset, get_worker_info  # noqa: E402

import onestroke as osk  # noqa: E402
import stitch  # noqa: E402
from encoder import POS, Corpus  # noqa: E402
from encoder import spelling as chunk_spelling  # noqa: E402
from feats import encode_raw, featurize  # noqa: E402

HOLD = (float(np.log(2.1)), 0.35)        # 重なる文字のキーの上の時間の倍率（対数の平均と標準偏差）。P01 の「続けて・練習文」の線での見分けやすさ（時間の AUC 0.72）に合わせた。測る単語の線は見ていない
P_HES, HES = 0.2, (float(np.log(1.4)), 0.3)   # 重ならないキーでの、短いためらい（2 本に同じように入れる）
VOWELS = "aiueo"
SYL = [c + v for c in ("", "k", "s", "t", "n", "h", "m", "r", "g", "z", "d", "b", "p") for v in VOWELS] + \
      ["ya", "yu", "yo", "wa", "wo", "sha", "shu", "sho", "shi", "cha", "chu", "cho", "chi", "tsu", "fu", "ja", "ju", "jo", "ji", "kya", "kyu", "kyo", "ryo", "gyo"]


def split_runs(keys: str) -> list[list]:
    out: list = []
    for c in keys:
        if out and out[-1][0] == c: out[-1][1] += 1
        else: out.append([c, 1])
    return out


def spots(r: list[list]) -> list[int]:
    """重ねても日本語のローマ字として自然なキー：母音と n はどこでも（語頭の n は除く）、ほかの子音は母音のすぐ後だけ。"""
    return [j for j, (c, n) in enumerate(r) if n <= 2 and (c in VOWELS or (j > 0 and r[j - 1][0] in VOWELS and c in "kstpgzdbcjmnf"))]


def stretch(P: np.ndarray, idx: np.ndarray, kid: np.ndarray, j: int, f: float, spread: bool) -> np.ndarray:
    """j 番目のキーの上（0.6 キー以内で、頂点から続く所）にいる時間を f 倍にする。形は変えない。"""
    if f <= 1: return P
    k = int(idx[j]); near = np.linalg.norm(P[:, :2] - stitch.XY[kid[j]], axis=1) < 0.6; a = b = k
    while a > 0 and near[a - 1]: a -= 1
    while b < len(P) - 1 and near[b + 1]: b += 1
    if b == a: a, b = max(a - 1, 0), min(b + 1, len(P) - 1)
    dt = np.diff(P[:, 2]); more = (f - 1) * float(dt[a:b].sum())
    if spread: dt[a:b] *= f                                       # 全体をゆっくり
    else: dt[min(max(k, a), b - 1)] += more                       # 頂点の 1 か所で止まる
    Q = P.copy(); Q[:, 2] = np.concatenate([[P[0, 2]], P[0, 2] + np.cumsum(dt)]); return Q


def draw(rng, par) -> float:
    return float(np.clip(np.exp(rng.normal(*par)), 1.0, 10.0))


def with_holds(P, keys_runs, rng, hesitate: bool = True):
    """綴りの重なる文字に止まりを入れ、ときどき、ほかのキーにためらいを入れる。キーとの対応がつかなければ None。"""
    kid = np.array([stitch.KID[c] for c, _ in keys_runs]); idx = stitch.align(P, kid)
    if idx is None: return None
    for j, (c, n) in enumerate(keys_runs):
        if n > 1: P = stretch(P, idx, kid, j, draw(rng, HOLD), rng.random() < .5)
    if hesitate and rng.random() < P_HES:
        one = [j for j, (c, n) in enumerate(keys_runs) if n == 1]
        if one: P = stretch(P, idx, kid, int(one[int(rng.integers(len(one)))]), draw(rng, HES), rng.random() < .5)
    return P, idx, kid


def make_pair(corpus, rng):
    """→ [(線, 綴り（重ねない）), (線, 綴り（重ねる）)] か None。"""
    if rng.random() < .5: keys = chunk_spelling(corpus.sample_chunk(rng), rng)
    else: keys = "".join(SYL[int(i)] for i in rng.integers(len(SYL), size=int(rng.integers(2, 6))))
    r = split_runs(keys); js = spots(r)
    if "-" in keys or len(r) < 2 or not js: return None
    j = int(js[int(rng.integers(len(js)))]); one = [x[:] for x in r]; one[j][1] = 1; two = [x[:] for x in r]; two[j][1] = 2
    text = lambda q: "".join(c * n for c, n in q)  # noqa: E731
    got = with_holds(stitch.stroke_stitch(text(one), POS, rng, **stitch.style_stitch_over(rng)), one, rng)      # 形は「重ねない」綴りから 1 回だけ作る
    if got is None: return None
    P, idx, kid = got
    return [(P, text(one)), (stretch(P, idx, kid, j, draw(rng, HOLD), rng.random() < .5), text(two))]


class PairMix(IterableDataset):
    """train_encoder_os.py のデータ（英語の本物＋日本語の合成）に、組を混ぜる。日本語の合成の重なる文字にも、同じ強さの止まりを入れる。"""
    p_pair = 0.3

    def __init__(self, seed=0, p_futo=0.5, mix=(("short", 1.0),), max_frames=1024, synth="stitcho", en_double=True, **kw):
        assert synth == "stitcho" and not en_double, "--synth stitcho --en_no_double で使う"
        self.seed, self.max_frames, self.pp = seed, max_frames, type(self).p_pair
        self.p_futo, self.mix = p_futo, osk._mix_pairs(mix, osk.KINDS)

    def __iter__(self):
        wi = get_worker_info(); w = wi.id if wi else 0; rng = np.random.default_rng([self.seed, w, 2026]); corpus = Corpus("train")
        en = iter(osk.FutoSamples(self.seed, double=False)); mix = [(k, p) for k, p in self.mix if p > 0]; skipped: list = []
        while True:
            u = rng.random()
            if u < self.pp:                                                 # 組。2 本を続けて出す
                pair = make_pair(corpus, rng)
                if pair is None: continue
                F = [(featurize(P), k) for P, k in pair]
                if any(len(f) > self.max_frames or not osk.ctc_fits(len(f), k) for f, k in F): skipped.append(["pair", "ctc"]); continue
                for f, k in F: yield f, encode_raw(k), {"kind": "pair", "sid": -1, "skipped": skipped}; skipped = []
                # 例の数では 2 本で 1 回と数えるので、p_pair 0.3 のとき、組の線は全体の約 46%
            elif rng.random() < self.p_futo:
                f, y = next(en); yield f, y, {"kind": "futo", "sid": -1, "skipped": []}
            else:
                kind = osk._pick(mix, rng.random())
                if kind == "short": keys = chunk_spelling(corpus.sample_chunk(rng), rng)
                else: keys = osk._kind_keys(corpus.sents[int(rng.integers(len(corpus.sents)))], "hepburn" if rng.random() < .5 else "kunrei", kind, rng)
                P = stitch.stroke_stitch(keys, POS, rng, **stitch.style_stitch_over(rng)); got = with_holds(P, split_runs(keys), rng)
                f = featurize(got[0] if got else P)                         # 対応がつかない線（長音を含むものなど）は、止まりを足さずに使う
                if len(f) > self.max_frames or not osk.ctc_fits(len(f), keys): skipped.append([kind, "ctc"]); continue
                yield f, encode_raw(keys), {"kind": kind, "sid": -1, "skipped": skipped}; skipped = []


def dev_pairs(n: int = 400, seed: int = 99_001):
    rng, corpus, out = np.random.default_rng(seed), Corpus("train"), []
    while len(out) < n:
        p = make_pair(corpus, rng)
        if p: out.append(p)
    return out


def check(args: list[str]) -> int:
    import torch
    from sklearn.metrics import roc_auc_score
    from encoder import load_encoder
    torch.set_num_threads(3); D = dev_pairs()

    @torch.no_grad()
    def gap(m, P, a, b):
        f = torch.as_tensor(featurize(P))[None]; lp, ol = m(f, torch.tensor([f.shape[1]]))[:2]; lp = lp[0, :int(ol[0])]
        s = [-float(torch.nn.functional.ctc_loss(lp[:, None], torch.tensor([encode_raw(g)]), torch.tensor([len(lp)]), torch.tensor([len(g)]), reduction="sum")) for g in (a, b)]
        return s[1] - s[0]
    for a in args:
        n, p = a.split("=", 1); m = load_encoder(Path(p)).eval(); z = np.array([[gap(m, P, one[1], two[1]) for P, _ in (one, two)] for one, two in D])
        print(f"{n}: 合成の組 {len(D)}　AUC {roc_auc_score([0] * len(z) + [1] * len(z), np.concatenate([z[:, 0], z[:, 1]])):.3f}、同じ組の中で止まりありの点が高い {np.mean(z[:, 1] > z[:, 0]):.1%}、そのままの判定 {np.mean(np.concatenate([z[:, 0] < 0, z[:, 1] > 0])):.1%}", flush=True)
    return 0


def calib() -> int:
    from sklearn.metrics import roc_auc_score
    T = [[], []]
    for pair in dev_pairs():
        r = split_runs(pair[0][1]); q = split_runs(pair[1][1]); j = next(i for i, (x, y) in enumerate(zip(r, q)) if x != y); kid = np.array([stitch.KID[c] for c, _ in r])
        for t, (P, _) in zip(T, pair):
            idx = stitch.align(P, kid); near = np.linalg.norm(P[:, :2] - stitch.XY[kid[j]], axis=1) < .6; a = b = int(idx[j])
            while a > 0 and near[a - 1]: a -= 1
            while b < len(P) - 1 and near[b + 1]: b += 1
            t.append((P[b, 2] - P[a, 2]) * 1000)
    print(f"組 {len(T[0])}　キーの上の時間（中央値）：重ねない {np.median(T[0]):.0f} ms、重ねる {np.median(T[1]):.0f} ms、時間だけの AUC {roc_auc_score([0] * len(T[0]) + [1] * len(T[1]), T[0] + T[1]):.3f}"); return 0


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "check": sys.exit(check(rest))
    if cmd == "calib": sys.exit(calib())
    k = rest.index("--"); assert cmd == "train" and rest[0] == "--p_pair"
    PairMix.p_pair = float(rest[1]); osk.MixLongSamples = PairMix
    import train_encoder_os
    sys.argv = ["train_encoder_os.py", *rest[k + 1:]]; train_encoder_os.main()
