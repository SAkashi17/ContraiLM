"""本物の線に近づけた合成のなぞり（一筆入力の実験 0 のあとの見直し。2026-12-14）。

common/synth2.py（実験 1 までの合成）は変えない。ここに、時間の作り方を変えた別の合成器を置く。
道のり（キーの位置のばらつき、角の行き過ぎ、角の丸め）は synth2 と同じ作り方で、時間だけを作り直す。

P01 の本物の線（単語モード 217 本・文章モードの文節 133 本。一筆の 22 本は、ここでは確かめにだけ使う）と、
synth2 の合成を、読み取り部が見る形（featurize の 0.25 キーごとの格子）で比べて分かった違い（2026-12-14）:
  1. 本物は、ほとんどのキーで少し止まる。角だけでなく、まっすぐ通り過ぎるキーでも（本物 42〜72 ms、合成 20 ms）。
  2. 本物は、最後のキーで止まってから指を離す（本物 23〜48 ms、合成 8 ms）。
  3. 重なる文字（tt など）の止まりは、単語モードでは長い（角で 112 ms、角でないキーの 2 倍）が、文章モードと一筆では、
     角の重なりは他の角と変わらない。まっすぐの所の重なりだけ長い（119〜141 ms）。synth2 は角の重なりで 135 ms 止まる。
  4. キーの間の小さなためらいが多い（キー 100 個あたり 55〜63 か所、synth2 は 28 か所）。0.15 秒以上の長いためらいも多い（3〜4 か所、synth2 は 0.9）。
  5. 動いている時の速さは、P01 では毎秒 27〜31 キー幅。キーからのずれは、本物の方が小さい（中央値 0.10〜0.17 キー幅、synth2 は 0.18〜0.24）。

この合成器の作り方:
  ・道のり：synth2.synth_stroke の 0〜2 と同じ（キーの位置のばらつき、角の行き過ぎ、角の丸め）。ばらつきの幅は少し狭くした（random_style_real）。
  ・速さ：線ごとの基準の速さ v0（キー幅／秒）。曲がり具合で少し遅くする（synth2 より弱く）。始点・終点の加減速は短い。キーごとの減速はしない
    （代わりに、キーで止まりを入れる）。
  ・止まり：キーの種類（始点・終点・角・まっすぐ）ごとに、ある確率で、対数正規の長さだけ止まる。
    重なる文字は、線ごとの確率 p_dbl で、さらに上乗せして止まる（p_dbl は 0〜0.9 から引く。重なりを止まりで示す線と、示さない線を混ぜる）。
  ・ためらい：キーの間の、道のりの一様な位置に、キーの数に比例した数（ポアソン）の短い止まりと、まれに長い止まりを入れる。
  ・60 Hz で取り直し、ゆっくり揺れる雑音を加える（synth2 と同じ）。
数は RealConfig にまとめた。値は P01 の単語・文章モードに合わせた仮の値（1 人の値なので、線ごとのばらつきを広めにとる）。

返り値は synth2 と同じ (n, 3) の配列 [x, y, t]（座標はキー幅単位、t は秒）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from synth2 import DS, RATE, _smooth_noise, runs

KEY_TYPES = ("start", "end", "corner", "straight")


@dataclass(frozen=True)
class RealConfig:
    # 動いている時の速さ（キー幅／秒）：線ごとに対数正規
    v_median: float = 29.0
    v_sigma: float = 0.25
    curve_floor: float = 0.6          # 曲がり具合で遅くするときの下限の倍率（synth2 は 0.3）
    ramp: float = 0.25                # 始点・終点の加減速の道のり（キー幅。synth2 は 0.5）
    corner_deg: float = 45.0          # これより大きく曲がるキーを「角」とする
    # キーでの止まり：種類ごとに（止まる確率、長さの中央値（秒）、対数正規の広がり）
    start: tuple = (0.9, 0.065, 0.5)
    end: tuple = (0.85, 0.035, 0.7)
    corner: tuple = (0.8, 0.062, 0.7)
    straight: tuple = (0.75, 0.058, 0.8)
    # 重なる文字の上乗せ：線ごとの確率 p_dbl ~ 一様(dbl_p_lo, dbl_p_hi)、長さ（中央値、広がり）。まっすぐの所の重なりは長め
    dbl_p_lo: float = 0.0
    dbl_p_hi: float = 0.9
    dbl_corner: tuple = (0.05, 0.7)
    dbl_straight: tuple = (0.09, 0.5)
    # キーの間のためらい：キー 1 個あたりの数（ポアソンの平均）、長さ（中央値、広がり）
    hes_rate: float = 0.62
    hes: tuple = (0.035, 0.6)
    long_rate: float = 0.03
    long: tuple = (0.25, 0.5)


REAL = RealConfig()


def random_style_real(rng: np.random.Generator) -> dict:
    """1 文（1 人・1 回）ごとのばらつきの設定。synth2.random_style と同じ項目に、止まりの多さを足す。"""
    return dict(v0=float(REAL.v_median * np.exp(rng.normal(0, REAL.v_sigma))),
                target_sigma=rng.uniform(0.05, 0.25),
                shift_sigma=rng.uniform(0.0, 0.10),
                jitter=rng.uniform(0.005, 0.02),
                smooth_key=rng.uniform(0.08, 0.25),
                overshoot=rng.uniform(0.3, 1.0),
                p_dbl=float(rng.uniform(REAL.dbl_p_lo, REAL.dbl_p_hi)),
                key_scale=float(np.exp(rng.normal(0, 0.3))),        # その人・その回の、キーでの止まりの長さの倍率
                hes_scale=float(np.exp(rng.normal(0, 0.4))))        # ためらいの多さの倍率


def _lognormal(rng, med: float, sig: float) -> float:
    return float(np.exp(np.log(med) + rng.normal(0, sig)))


def synth_stroke_real(keys: str, pos: dict, rng: np.random.Generator, *,
                      v0: float = 27.0, target_sigma: float = 0.15, shift_sigma: float = 0.05,
                      jitter: float = 0.012, smooth_key: float = 0.15, overshoot: float = 0.6,
                      p_dbl: float = 0.45, key_scale: float = 1.0, hes_scale: float = 1.0,
                      dwell=None, cfg: RealConfig = REAL) -> np.ndarray:
    """綴り keys の 1 本の合成なぞり。dwell は synth2 と呼び方をそろえるための引数で、使わない。"""
    seq, dbl = runs(keys)
    centers = np.stack([pos[c] for c in seq])
    targets = centers + rng.normal(0, shift_sigma, 2) + rng.normal(0, target_sigma, centers.shape)

    if len(targets) == 1:                                   # 1 キーだけ：その場で短く触れる（重なりなら少し長く）
        dur = rng.uniform(0.08, 0.16)
        if dbl[0] and rng.random() < p_dbl:
            dur += _lognormal(rng, *cfg.dbl_straight)
        n = max(3, int(dur * RATE))
        xy = targets[0] + rng.normal(0, jitter, (n, 2))
        return np.column_stack([xy, np.arange(n) / RATE])

    # 0. 角での行き過ぎ（synth2 と同じ）。曲がる角度は、止まりの種類にも使う
    turn = np.zeros(len(targets))
    for i in range(1, len(targets) - 1):
        a, b = targets[i] - targets[i - 1], targets[i + 1] - targets[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            continue
        turn[i] = np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))
        targets[i] = targets[i] + a / na * rng.uniform(0, overshoot) * turn[i] / np.pi

    # 1. 細かい折れ線（キーの点の位置を覚えておく）
    pts, via = [targets[0]], [0]
    for a, b in zip(targets[:-1], targets[1:]):
        m = max(1, int(np.ceil(np.linalg.norm(b - a) / DS)))
        s = np.linspace(0, 1, m + 1)[1:]
        pts.extend(a + np.outer(s, b - a))
        via.append(len(pts) - 1)
    xy = np.asarray(pts)

    # 2. 角を丸める
    if smooth_key > 0:
        xy = gaussian_filter1d(xy, sigma=smooth_key / DS, axis=0, mode="nearest")
    seg = np.maximum(np.linalg.norm(np.diff(xy, axis=0), axis=1), 1e-6)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]

    # 3. 速さ：曲がり具合で少し遅く（synth2 より弱く）、始点と終点で短く加減速
    ang = np.unwrap(np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0])))
    kappa = np.abs(np.gradient(ang)) / seg
    kappa = gaussian_filter1d(np.concatenate([kappa, kappa[-1:]]), sigma=0.1 / DS, mode="nearest")
    v = v0 * np.clip((1.0 + kappa) ** (-1.0 / 3.0), cfg.curve_floor, 1.0)
    ramp = np.clip(s / cfg.ramp, 0, 1) ** 0.5 * np.clip((total - s) / cfg.ramp, 0, 1) ** 0.5
    v = v * (0.3 + 0.7 * ramp)

    # 4. キーでの止まり（種類ごと）と、重なる文字の上乗せ
    pauses: dict[int, float] = {}
    corner_rad = np.radians(cfg.corner_deg)
    for k in range(len(seq)):
        kind = "start" if k == 0 else "end" if k == len(seq) - 1 else ("corner" if turn[k] > corner_rad else "straight")
        p, med, sig = getattr(cfg, kind)
        d = _lognormal(rng, med * key_scale, sig) if rng.random() < p else 0.0
        if dbl[k] and rng.random() < p_dbl:
            d += _lognormal(rng, *(cfg.dbl_corner if kind == "corner" else cfg.dbl_straight))
        if d > 0:
            pauses[via[k]] = pauses.get(via[k], 0.0) + d

    # 5. キーの間のためらい（道のりの一様な位置。キーの点そのものは避ける）
    n_keys = len(seq)
    for rate, (med, sig) in ((cfg.hes_rate * hes_scale, cfg.hes), (cfg.long_rate * hes_scale, cfg.long)):
        for _ in range(int(rng.poisson(rate * n_keys))):
            i = int(np.searchsorted(s, rng.uniform(0.05, 0.95) * total))
            i = min(max(i, 1), len(xy) - 2)
            if i in via:
                continue
            pauses[i] = pauses.get(i, 0.0) + _lognormal(rng, med, sig)

    # 6. 時刻を積み上げ、止まりを挟む（synth2 と同じ）
    vm = 0.5 * (v[:-1] + v[1:])
    t = np.concatenate([[0.0], np.cumsum(seg / vm)])
    tx, xs = [], []
    shift = 0.0
    for i in range(len(xy)):
        tx.append(t[i] + shift); xs.append(xy[i])
        if i in pauses:
            shift += pauses[i]
            tx.append(t[i] + shift); xs.append(xy[i])
    tx, xs = np.asarray(tx), np.asarray(xs)

    # 7. 60 Hz で取り直し、揺れを加える（synth2 と同じ）
    grid = np.arange(0.0, tx[-1] + 1e-9, 1.0 / RATE)
    if grid[-1] < tx[-1]:
        grid = np.append(grid, tx[-1])
    out = np.stack([np.interp(grid, tx, xs[:, 0]), np.interp(grid, tx, xs[:, 1])], axis=1)
    return np.column_stack([out + _smooth_noise(rng, out.shape, jitter), grid])


def synth_sentence_real(sent: dict, rng, dwell=None, style: dict | None = None, spelling: str | None = None) -> list[np.ndarray]:
    """1 文の文節ごとの合成軌跡（swipe_llm.synth_sentence と同じ引き方。合成器だけが違う）。"""
    from encoder import POS
    style = style or random_style_real(rng)
    sp = spelling or ("hepburn" if rng.random() < 0.5 else "kunrei")
    out = []
    for c in sent["chunks"]:
        st = dict(style, v0=style["v0"] * float(np.exp(rng.normal(0, 0.1))))
        out.append(synth_stroke_real(c[sp], POS, rng, **st))
    return out
