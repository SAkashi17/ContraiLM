"""英語の本物のなぞり（FUTO Swipe、MIT）を継ぎ合わせて、日本語ローマ字のなぞりを作る（2026-12-15）。

ねらい：日本語ローマ字の本物のなぞりの公開データは見つからなかった。英語の本物の線（約 92 万本、同じ QWERTY・同じ段のずれ）には、
「k から a」「s から h」のような動きが人の指で入っている。それをキーごとに切り出してつなげば、行き過ぎ・止まり・角の丸まりが本物に近い、
ローマ字の線になる。合成器（common/synth2.py）は、右端で折り返すときの行き過ぎが本物の半分ほどしかなかった。

部品（ユニット）：1 つのキー b のまわりの動き。前のキー a との中間から、次のキー c との中間まで。綴りの中で b が続く所（重なる文字）は別に持つ。
  切り出し：単語の綴り（同じキーの連続は 1 つに縮める）と線を、順番を保った割り当てで対応づける（各キーに、いちばん近い点を 1 つずつ。動的計画法）。
            キーから離れすぎた線（どれかのキーで 1.2 キー幅より遠い）は使わない。
つなぎ方：綴りの各キーに、①同じ (a, b, c, 重なり) ②重なりを問わない同じ (a, b, c) ③同じ段で同じ形の動き（平行移動）④前半と後半を別のユニットから、
            の順で部品を選ぶ。つなぎ目のずれは、キーの所（折り返しの頂点）を動かさずに、中間に向かって少しずつ直す。
            速さは、もとの線ごとの速さの中央値でそろえてから、1 本の線のねらいの速さに合わせる。
座標は、ほかと同じ学習の配置（qwerty-v1。キーの中心が整数、2 段目 0.5・3 段目 1.5 のずれ、t は秒）。

  python stitch.py build            # 部品の表 data/stitch_units.npz を作る（約 2〜3 分。あれば止まる）
  python stitch.py stats            # 部品の数と、日本語の並びを覆える割合
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
from encoder import DATA, POS, FutoData  # noqa: E402
from synth2 import runs  # noqa: E402

UNITS = DATA / "stitch_units.npz"
KEYS = "abcdefghijklmnopqrstuvwxyz-"
KID = {c: i for i, c in enumerate(KEYS)}
EDGE = 27                                   # 線の始まり・終わりの印（a・c に使う）
XY = np.array([POS[c] for c in KEYS], dtype=float)
CAP = 250                                   # 同じ (a, b, c, 重なり) のユニットの上限
MAX_DIST = 1.2                              # 割り当てた点とキーの中心の距離の上限（キー幅）


def align(P: np.ndarray, kid: np.ndarray) -> np.ndarray | None:
    """線の点 P (n, 3) と、縮めた綴りのキーの番号 kid (m,) → 各キーに当たる点の番号（増える順）。合わなければ None。"""
    n, m = len(P), len(kid)
    if n < 2 * m or m < 1:
        return None
    d = ((P[:, None, :2] - XY[kid][None]) ** 2).sum(-1)                  # (n, m)
    d = d + 1e-4 * np.arange(n)[:, None] * (np.arange(m) == 0)            # 最初のキーは、なるべく早い点
    D = np.full((m, n), np.inf)
    back = np.zeros((m, n), dtype=np.int32)
    D[0] = d[:, 0]
    for j in range(1, m):
        prev = D[j - 1]
        best = np.minimum.accumulate(prev)
        arg = np.where(prev <= best, np.arange(n), 0)
        arg = np.maximum.accumulate(np.where(prev == best, arg, 0))
        D[j, 1:] = d[1:, j] + best[:-1]
        back[j, 1:] = arg[:-1]
    i = int(D[m - 1].argmin())
    idx = np.empty(m, dtype=np.int64)
    for j in range(m - 1, -1, -1):
        idx[j] = i
        if j:
            i = int(back[j, i])
    if m > 1 and np.any(np.diff(idx) < 1):
        return None
    if np.sqrt(((P[idx, :2] - XY[kid]) ** 2).sum(-1)).max() > MAX_DIST:
        return None
    return idx


def mids(P: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """隣り合うキーの間で、道のりがちょうど半分になる点の番号。返り値は [0, 中間…, n−1]。"""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
    out = [0]
    for a, b in zip(idx, idx[1:]):
        k = int(np.searchsorted(s[a:b + 1], (s[a] + s[b]) / 2)) + int(a)
        out.append(min(max(k, int(a) + 1), int(b)) if b > a + 1 else int(b))
    return np.array(out + [len(P) - 1])


def build(seed: int = 0, max_traces: int = 400_000) -> dict:
    data = FutoData("train")
    rng = np.random.default_rng(seed)
    words = np.array(data.words, dtype=object)
    cache = {}
    for w in set(data.words):
        seq, dbl = runs(w)
        cache[w] = (np.array([KID[c] for c in seq]), np.array(dbl, dtype=bool))
    count = collections.Counter()
    pts, meta, off, used, bad = [], [], [0], 0, 0
    order = rng.permutation(len(words))
    total = 0
    for q, i in enumerate(order):
        if used >= max_traces:
            break
        kid, dbl = cache[words[i]]
        m = len(kid)
        if m < 2:
            continue
        ctx = [(int(kid[j - 1]) if j else EDGE, int(kid[j]), int(kid[j + 1]) if j + 1 < m else EDGE, bool(dbl[j])) for j in range(m)]
        want = [j for j, x in enumerate(ctx) if count[x] < CAP]
        if not want:
            continue
        P = data.traj(int(i))
        used += 1
        idx = align(P, kid)
        dt = np.diff(P[:, 2])
        if idx is None or len(P) < 6 or np.any(dt <= 0) or dt.max() > 0.6:
            bad += 1
            continue
        sp = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) / dt
        v = float(np.median(sp[sp > 1.0])) if np.any(sp > 1.0) else 0.0
        if not 4.0 < v < 90.0:
            bad += 1
            continue
        cut = mids(P, idx)
        for j in want:
            a, b = int(cut[j]), int(cut[j + 1])
            if b - a < 1:
                continue
            seg = P[a:b + 1].astype(np.float32).copy()
            seg[:, 2] -= seg[0, 2]
            pts.append(seg)
            total += len(seg)
            off.append(total)
            meta.append((*ctx[j][:3], int(ctx[j][3]), int(idx[j]) - a, v, int(i)))
            count[ctx[j]] += 1
    M = np.array(meta, dtype=np.float64)
    return {"pts": np.concatenate(pts), "off": np.array(off), "ctx": M[:, :4].astype(np.int16), "apex": M[:, 4].astype(np.int32),
            "v": M[:, 5].astype(np.float32), "src": M[:, 6].astype(np.int64), "used": used, "bad": bad}


class Stitcher:
    """部品の表から、綴り 1 本分の線を作る。"""

    def __init__(self, path: Path = UNITS):
        z = np.load(path)
        self.pts, self.off, self.ctx, self.apex, self.v = z["pts"], z["off"], z["ctx"], z["apex"], z["v"]
        self.by4, self.by3, self.geo, self.inn, self.out = (collections.defaultdict(list) for _ in range(5))
        for u, (a, b, c, d) in enumerate(self.ctx.tolist()):
            self.by4[(a, b, c, d)].append(u)
            self.by3[(a, b, c)].append(u)
            self.geo[self._geo(a, b, c, d)].append(u)
            self.inn[(a, b, d)].append(u)
            self.out[(b, c, d)].append(u)
        self.stat = collections.Counter()

    @staticmethod
    def _geo(a, b, c, d):
        v = lambda k: None if k == EDGE else tuple(np.round(XY[k] - XY[b], 2).tolist())  # noqa: E731
        return v(a), v(c), d, float(XY[b][1])

    def unit(self, u: int) -> tuple[np.ndarray, int, float]:
        return self.pts[self.off[u]:self.off[u + 1]].astype(float), int(self.apex[u]), float(self.v[u])

    def _pick(self, a, b, c, d, rng, least: int = 5):
        """キー b の動き（b の中心からの位置, 頂点の番号, 時刻は速さ 1 にそろえたもの）。"""
        for name, pool in (("同じ並び", self.by4.get((a, b, c, d), ())), ("重なりを問わない", self.by3.get((a, b, c), ()) if not d else ()),
                           ("平行移動", self.geo.get(self._geo(a, b, c, d), ()))):
            if len(pool) >= least:
                u = int(pool[int(rng.integers(len(pool)))])
                P, k, v = self.unit(u)
                P[:, :2] -= XY[int(self.ctx[u][1])]
                P[:, 2] *= v
                self.stat[name] += 1
                return P, k
        I = self.inn.get((a, b, d)) or self.inn.get((a, b, 0)) or self.inn.get((a, b, 1))
        O = self.out.get((b, c, d)) or self.out.get((b, c, 0)) or self.out.get((b, c, 1))
        if not I or not O:
            return None
        (P, k, v), (Q, l, w) = self.unit(int(I[int(rng.integers(len(I)))])), self.unit(int(O[int(rng.integers(len(O)))]))
        P[:, 2] *= v
        Q[:, 2] *= w
        head, tail = P[:k + 1].copy(), Q[l:].copy()
        tail[:, :2] += head[-1, :2] - tail[0, :2]
        tail[:, 2] += head[-1, 2] - tail[0, 2]
        R = np.concatenate([head, tail[1:]])
        R[:, :2] -= XY[b]
        self.stat["前半と後半"] += 1
        return R, k

    def stroke(self, keys: str, rng, v0: float | None = None, over: float = 0.0, dwell: tuple | None = None,
               xy: np.ndarray | None = None) -> np.ndarray | None:
        """綴り（重なる文字を含む）→ 線 (n, 3)。部品がない並びがあれば None。v0 はねらいの速さの中央値（キー毎秒）。
        over は、折り返しのキーで、来た側・行く側と反対の向きに足す行き過ぎ（キー幅）。
        dwell は、重なる文字のキーの上にいる時間を何倍にするかの、対数の平均と標準偏差（None なら足さない）。
        xy は、ねらうキーの中心（KEYS の順。None なら学習の配置）。iPhone の配置を渡すと、部品をキーごとに平行移動してつなぐ。"""
        XY = globals()["XY"] if xy is None else xy
        seq, dbl = runs(keys)
        kid = [KID[c] for c in seq]
        m = len(kid)
        v0 = v0 or float(np.exp(rng.normal(np.log(27.0), 0.25)))
        shift = rng.normal(0, 0.08, 2)                                      # 1 本の線の中で共通のずれ（人・持ち方の違い）
        parts = []
        for j in range(m):
            got = self._pick(kid[j - 1] if j else EDGE, kid[j], kid[j + 1] if j + 1 < m else EDGE, int(dbl[j]), rng)
            if got is None:
                return None
            P, k = got
            P = P.copy()
            P[:, :2] += XY[kid[j]] + shift
            if dwell and dbl[j]:                                            # 重なる文字：キーの近く（0.6 キー以内、頂点から続く所）の時間を伸ばす
                f = float(np.clip(np.exp(rng.normal(*dwell)), 1.0, 10.0))
                near = np.linalg.norm(P[:, :2] - XY[kid[j]] - shift, axis=1) < 0.6
                a = b = k
                while a > 0 and near[a - 1]:
                    a -= 1
                while b < len(P) - 1 and near[b + 1]:
                    b += 1
                if b == a:
                    a, b = max(a - 1, 0), min(b + 1, len(P) - 1)
                dt = np.diff(P[:, 2])
                more = (f - 1) * float(dt[a:b].sum())
                if b > a and more > 0:
                    if rng.random() < 0.5:                                  # 半分は全体をゆっくりに、半分は頂点の 1 か所で止まる
                        dt[a:b] *= f
                    else:
                        dt[min(max(k, a), b - 1)] += more
                    P[:, 2] = np.concatenate([[P[0, 2]], P[0, 2] + np.cumsum(dt)])
            if over and 0 < j < m - 1:
                u, w = XY[kid[j - 1]] - XY[kid[j]], XY[kid[j + 1]] - XY[kid[j]]
                q = u / np.linalg.norm(u) + w / np.linalg.norm(w)
                r = float(np.linalg.norm(q))
                if r >= 0.8:                                                # 折り返し（曲がりが急な所）だけ。頂点で最大、部品の端で 0
                    n = len(P)
                    i = np.arange(n)
                    z = np.where(i <= k, (k - i) / max(k, 1), (i - k) / max(n - 1 - k, 1))
                    P[:, :2] += (over * (1 + 0.3 * rng.normal()) * 0.5 * (1 + np.cos(np.pi * z)))[:, None] * (-q / r)
            parts.append((P, k))
        out = []
        for j, (P, k) in enumerate(parts):
            if j:                                                           # 前の部品の終わりとの差の半分を、頂点から始まりに向かって増やしながら足す
                d = (parts[j - 1][0][-1, :2] - P[0, :2]) / 2
                r = np.clip((k - np.arange(len(P))) / max(k, 1), 0, 1)
                P[:, :2] += r[:, None] * d
            if j + 1 < m:
                d = (parts[j + 1][0][0, :2] - P[-1, :2]) / 2
                r = np.clip((np.arange(len(P)) - k) / max(len(P) - 1 - k, 1), 0, 1)
                P[:, :2] += r[:, None] * d
            out.append(P)
        # 上の 2 つの補正は、隣の部品を直す前の端で計算するので、端が一致するように、最後に残りの差を次の部品の始めで吸う
        T, t = [], 0.0
        for j, P in enumerate(out):
            Q = P.copy()
            Q[:, 2] = (Q[:, 2] - Q[0, 2]) / v0 + t
            if j:
                Q = Q[1:]
            T.append(Q)
            t = float(Q[-1, 2]) if len(Q) else t
        R = np.concatenate(T)
        keep = np.concatenate([[True], np.diff(R[:, 2]) > 1e-5])
        R = R[keep]
        return R if len(R) >= 3 and np.all(np.diff(R[:, 2]) > 0) else None


# ---------------------------------------------------------------- 合成器としての口（onestroke.synth_fns から使う）

OVER = (0.2, 0.17)                          # 行き過ぎの、線ごとの平均と標準偏差（P01 の単語モードの線と英語の線の差から。文章の線は見ていない）
_S = None


def _stitcher() -> Stitcher:
    global _S
    if _S is None:
        _S = Stitcher()
    return _S


def style_stitch(rng) -> dict:
    from synth2 import random_style
    return {"v1": random_style(rng), "over": 0.0}


def style_stitch_over(rng) -> dict:
    from synth2 import random_style
    return {"v1": random_style(rng), "over": max(0.0, float(rng.normal(*OVER)))}


DWELL = (0.35, 0.4)                        # 重なる文字の時間の倍率（対数の平均と標準偏差）。calib.py で、P01 の文の線に合わせて決める


def style_stitch_dwell(rng) -> dict:
    return {**style_stitch_over(rng), "hold": DWELL}


_POS_XY = {}


def _centers(pos) -> np.ndarray | None:
    """配置（文字 → 中心）を、KEYS の順の配列にする。学習の配置なら None（これまでと同じ道）。"""
    if pos is POS:
        return None
    k = id(pos)
    if k not in _POS_XY:
        _POS_XY[k] = (pos, np.array([pos[c] for c in KEYS], dtype=float))
    return _POS_XY[k][1]


def sentence_stitch(sent: dict, rng, dwell=None, style: dict | None = None, spelling: str | None = None) -> list[np.ndarray]:
    """1 文の文節ごとの線（swipe_llm.synth_sentence と同じ役目。線の作り方だけが違う）。"""
    style = style if style is not None else style_stitch_over(rng)
    sp = spelling or ("hepburn" if rng.random() < 0.5 else "kunrei")
    return [stroke_stitch(c[sp], POS, rng, dwell=dwell, **jitter_speed(style, rng)) for c in sent["chunks"]]


def sentence_style(style: dict, rng) -> dict:
    """1 文の中で共通の速さを決める（読み取り部の学習では 1 本ずつ引くので、style には入れていない）。"""
    return style if "v0" in style else dict(style, v0=float(np.exp(rng.normal(np.log(27.0), 0.25))))


def jitter_speed(style: dict, rng) -> dict:
    """1 本ごとに、速さを少し揺らす（synth_sentence と同じ幅）。合成 v1 で作る線のばらつきの設定にも、同じ倍率を掛ける。"""
    style = sentence_style(style, rng)
    f = float(np.exp(rng.normal(0, 0.1)))
    return dict(style, v0=style["v0"] * f, v1=dict(style["v1"], v0=style["v1"]["v0"] * f))


def stroke_stitch(keys, pos, rng, dwell=None, v1=None, over=0.0, hold=None, v0=None):
    """継ぎ合わせた 1 本。部品がない綴り（長音「-」を含むものなど）は、これまでの合成（v1）で作る。"""
    x = _stitcher().stroke(keys, rng, v0=v0, over=over, dwell=hold, xy=_centers(pos))
    if x is None:
        from synth2 import synth_stroke
        kw = {} if dwell is None else {"dwell": dwell}
        return synth_stroke(keys, pos, rng, **kw, **(v1 or {}))
    return x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "stats"])
    ap.add_argument("--max_traces", type=int, default=400_000)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    t = time.time()
    if a.cmd == "build":
        if UNITS.exists() and not a.overwrite:
            raise SystemExit(f"すでにある: {UNITS}（--overwrite で作り直す）")
        z = build(max_traces=a.max_traces)
        np.savez(UNITS, **z)
        print(f"書き出し: {UNITS}（部品 {len(z['apex'])}、点 {len(z['pts'])}、見た線 {z['used']}、使えなかった線 {z['bad']}、{time.time() - t:.0f} 秒）")
        return 0
    s = Stitcher()
    print("部品", len(s.apex), "（a, b, c, 重なり）の種類", len(s.by4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
