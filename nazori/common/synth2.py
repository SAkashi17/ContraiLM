"""合成したなぞり軌跡の改良版（なぞり→文モデルの事前検証用。研究計画書 15.3）。

synth.py（区間ごとの最小躍度）との違い:
  1. 文節全体を1本の滑らかな軌跡にする。キーの中心（ばらつきつき）を結ぶ折れ線を、道のり方向に
     ガウス平滑して角を内側で丸める。区間ごとに止まらない。
  2. 速さは曲がり具合で決める（2/3 乗則に近い形。まっすぐな所は速く、角で遅い）。始点と終点は加減速する。
     基準の速さは P01 の実測（中央値 毎秒約15キー分、10〜90% で 9.6〜22）に合わせて対数正規分布から取る。
  3. 重なる文字（kitte の tt、oo、nn など）の所で、確率的に「止まる」「減速する」「何もしない」を選ぶ。
     止まらない場合も混ぜる（毎回止まる合成だと、モデルが止まりに頼りすぎるため）。
  4. 重なりのないキーでも、ときどき短いためらい（止まり）を入れる（止まり＝重なり、と覚えさせないため）。
     書き始めの押さえ、大きく折り返す所での一瞬の停止、角での行き過ぎ（実データの道のりは理想の約1.16倍）も入れる。
  5. P01 では、まっすぐ通過するキーでも角と同じくらい時間をかけていたので、キーごとに減速させる。
  6. 60 Hz（実データの記録間隔 約17 ms）で取り直し、ゆっくり揺れる雑音を加える。

割合の既定値（止まる 55%・減速 25%・何もしない 20%、止まりの長さの中央値 0.13 秒）は、
P01 の「重なるキーの近くで +133 ms、組内の止まりで AUC 0.88」から置いた仮の値。複数人の実測で置き換える。

P01（単語モード 217 回）との比較（2026-12-11、キーの種類ごとの所要時間の中央値。実測 / 合成）:
  角 214 / 229 ms、角の重なり 315 / 314、まっすぐ 215 / 172、まっすぐの重なり 293 / 266、
  始点 146 / 126、終点 99 / 67、終点の重なり 137 / 121。速さの中央値 15.0 / 14.2 キー/秒（10〜90%：9.6〜22 / 9.1〜21.7）。
  P01 は1人・丁寧になぞる条件なので、速い文章モードや他の人では違う可能性がある。

返り値は (n, 3) の配列 [x, y, t]（座標はキー幅単位、t は秒）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

RATE = 60.0
DS = 0.02            # 平滑化と速さの計算に使う細かい道のりの間隔（キー幅）


@dataclass
class DwellConfig:
    p_pause: float = 0.55        # 重なる文字で止まる確率
    p_slow: float = 0.25         # 重なる文字で減速する確率（残りは何もしない）
    pause_median: float = 0.13   # 止まりの長さの中央値（秒）
    pause_sigma: float = 0.5     # 対数正規の広がり
    slow_factor: float = 0.35    # 減速のときの速さの倍率
    p_hesitate: float = 0.2      # 1ストロークで、重なりのないキーに短いためらいを入れる確率
    hesitate_median: float = 0.06


NO_DWELL = DwellConfig(p_pause=0.0, p_slow=0.0, p_hesitate=0.0)
ALWAYS_PAUSE = DwellConfig(p_pause=1.0, p_slow=0.0, p_hesitate=0.0)


def runs(keys: str) -> tuple[str, list[bool]]:
    """キー列を同じキーの連続でまとめる。返り値: 縮めたキー列と、各キーが重なっていたか。"""
    seq, dbl = [], []
    for ch in keys:
        if seq and seq[-1] == ch:
            dbl[-1] = True
        else:
            seq.append(ch)
            dbl.append(False)
    return "".join(seq), dbl


def sample_speed(rng: np.random.Generator, median: float = 24.0, sigma: float = 0.3) -> float:
    """人・文ごとの基準の速さ（キー幅/秒）。"""
    return float(median * np.exp(rng.normal(0, sigma)))


def synth_stroke(keys: str, pos: dict, rng: np.random.Generator, *,
                 v0: float = 15.0, target_sigma: float = 0.25, shift_sigma: float = 0.10,
                 jitter: float = 0.015, smooth_key: float = 0.25, overshoot: float = 0.4,
                 dwell: DwellConfig = DwellConfig(),
                 aim: tuple[int, np.ndarray] | None = None, key_times: list[float] | None = None) -> np.ndarray:
    """aim は runs でまとめたキー列の途中 1 点の目標座標。key_times には各点の通過時刻を追記する。"""
    seq, dbl = runs(keys)
    centers = np.stack([pos[c] for c in seq])
    targets = centers + rng.normal(0, shift_sigma, 2) + rng.normal(0, target_sigma, centers.shape)
    if aim is not None:
        if not 0 < aim[0] < len(seq) - 1:
            raise ValueError("目標を指定するキーは始点と終点の間に置いてください")
        targets[aim[0]] = aim[1]

    if len(targets) == 1:                                   # 1キーだけ：その場で短く触れる
        dur = rng.uniform(0.08, 0.16)
        if dbl[0] and rng.random() < dwell.p_pause:
            dur += float(np.exp(np.log(dwell.pause_median) + rng.normal(0, dwell.pause_sigma)))
        n = max(3, int(dur * RATE))
        xy = targets[0] + rng.normal(0, jitter, (n, 2))
        if key_times is not None:
            key_times.append((n - 1) / (2 * RATE))
        return np.column_stack([xy, np.arange(n) / RATE])

    # 0. 角での行き過ぎ（実データの道のりは理想の折れ線の約 1.16 倍）と、折り返しでの一瞬の停止
    turn = np.zeros(len(targets))
    for i in range(1, len(targets) - 1):
        a, b = targets[i] - targets[i - 1], targets[i + 1] - targets[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            continue
        turn[i] = np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))       # 0 = まっすぐ、π = 折り返し
        distance = rng.uniform(0, overshoot)
        if aim is None or i != aim[0]:
            targets[i] = targets[i] + a / na * distance * turn[i] / np.pi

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
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    seg = np.maximum(seg, 1e-6)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]

    # 3. 速さ：曲がり具合（κ）が大きいほど遅い。始点と終点で加減速
    ang = np.unwrap(np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0])))
    kappa = np.abs(np.gradient(ang)) / seg
    kappa = gaussian_filter1d(np.concatenate([kappa, kappa[-1:]]), sigma=0.1 / DS, mode="nearest")
    v = v0 * np.clip((1.0 + kappa) ** (-1.0 / 3.0), 0.3, 1.0)
    ramp = np.clip(s / 0.5, 0, 1) ** 0.5 * np.clip((total - s) / 0.5, 0, 1) ** 0.5
    v = v * (0.2 + 0.8 * ramp)
    # P01 では、まっすぐ通過するキーでも角と同じくらい時間をかけていた（キーごとに減速する）
    key_slow = rng.uniform(0.3, 0.8)
    for k in range(1, len(seq) - 1):
        v *= 1.0 - key_slow * np.exp(-((s - s[via[k]]) ** 2) / (2 * 0.25 ** 2))

    # 4. 重なる文字での止まり・減速、ためらい
    pauses: dict[int, float] = {}
    if rng.random() < 0.7:                                  # 書き始めの押さえ
        pauses[0] = float(np.exp(np.log(0.05) + rng.normal(0, 0.6)))
    for k, is_dbl in enumerate(dbl):
        if not is_dbl:
            continue
        u = rng.random()
        if k == len(dbl) - 1:                               # 終点の重なりは、もともと減速しているので止まりは控えめ
            u = 0.5 + 0.5 * u
        if u < dwell.p_pause:
            pauses[via[k]] = float(np.exp(np.log(dwell.pause_median) + rng.normal(0, dwell.pause_sigma)))
        elif u < dwell.p_pause + dwell.p_slow:
            win = np.abs(s - s[via[k]]) < 0.3
            v[win] *= dwell.slow_factor
    singles = [k for k in range(1, len(dbl) - 1) if not dbl[k]]
    if singles and rng.random() < dwell.p_hesitate:
        k = singles[rng.integers(len(singles))]
        pauses[via[k]] = float(np.exp(np.log(dwell.hesitate_median) + rng.normal(0, 0.5)))
    for k in range(1, len(dbl) - 1):                       # 大きく折り返す所では一瞬止まる
        if turn[k] > 1.75 and via[k] not in pauses and rng.random() < 0.5:
            pauses[via[k]] = float(np.exp(np.log(0.04) + rng.normal(0, 0.5)))

    # 5. 時刻を積み上げ、止まりを挟む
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
    if key_times is not None:
        key_times.extend(float(t[i] + sum(v for j, v in pauses.items() if j < i) + pauses.get(i, 0.) / 2)
                         for i in via)

    # 6. 60 Hz で取り直し、揺れを加える
    grid = np.arange(0.0, tx[-1] + 1e-9, 1.0 / RATE)
    if grid[-1] < tx[-1]:
        grid = np.append(grid, tx[-1])
    out = np.stack([np.interp(grid, tx, xs[:, 0]), np.interp(grid, tx, xs[:, 1])], axis=1)
    return np.column_stack([out + _smooth_noise(rng, out.shape, jitter), grid])


def _smooth_noise(rng: np.random.Generator, shape, scale: float) -> np.ndarray:
    """ゆっくり揺れる雑音（白色雑音だと、止まっている間も毎回の点が動いてしまうため）。"""
    if scale <= 0 or shape[0] < 2:
        return np.zeros(shape)
    w = gaussian_filter1d(rng.normal(0, 1, shape), sigma=3.0, axis=0, mode="nearest")
    return w / (w.std() + 1e-9) * scale


def random_style(rng: np.random.Generator) -> dict:
    """1文（1人・1回）ごとのばらつきの設定。"""
    return dict(v0=sample_speed(rng),
                target_sigma=rng.uniform(0.10, 0.35),
                shift_sigma=rng.uniform(0.0, 0.15),
                jitter=rng.uniform(0.005, 0.02),
                smooth_key=rng.uniform(0.08, 0.25),
                overshoot=rng.uniform(0.3, 1.0))
