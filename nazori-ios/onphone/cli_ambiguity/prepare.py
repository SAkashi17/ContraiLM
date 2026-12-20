"""実測の位置列を保ったまま、重なりに相当するキーの前後だけ所要時間を変える。"""

import itertools
import json
from pathlib import Path
import sys

import jaconv
import numpy as np

phone = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(phone.parents[1] / "nazori/common"))
from kana_romaji import kana_to_romaji
from keyboard import key_positions
from synth2 import synth_stroke

pos = key_positions()
# 前後の文脈は候補の点を見る前に固定。各組とも、短い方・重なりのある方の順。
frames = {
    ("きて", "きって"): ("ここに_ください", "かみを_ください"),
    ("きて", "きいて"): ("すぐに_ください", "はなしを_ください"),
    ("きた", "きった"): ("ともだちが_", "やさいを_"),
    ("いて", "いって"): ("そばに_ほしい", "ほんとうのことを_ほしい"),
    ("いた", "いった"): ("ねこが_", "がっこうに_"),
    ("とり", "とおり"): ("そらをとぶ_", "いつもの_"),
    ("とる", "とおる"): ("しゃしんを_", "みちを_"),
    ("とく", "とおく"): ("なぞを_", "もっと_"),
}


def spell(word):
    return kana_to_romaji(word, "hepburn")


def groups(word):
    return [(c, len(list(items))) for c, items in itertools.groupby(spell(word))]


def locate(xy, path):
    """通過順を保ち、各キーの中心からの距離の二乗和を最小にする対応。"""
    cost = np.sum((np.array([pos[c] for c in path])[:, None] - xy) ** 2, axis=2)
    for i in range(1, len(path)):
        cost[i, 1:] += np.minimum.accumulate(cost[i - 1, :-1])
        cost[i, 0] = np.inf
    indices = []
    stop = len(xy)
    for row in cost[::-1]:
        stop = int(row[:stop].argmin())
        indices.append(stop)
    return indices[::-1]


def retime(stroke, index, multiplier):
    """道のりで前後 0.75 キーの時間間隔だけを伸縮。全体倍率でも同じ座標を使う。"""
    out = stroke.copy()
    dt = np.diff(stroke[:, 2])
    if index is None:
        out[:, 2] *= multiplier
    else:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(stroke[:, :2], axis=0), axis=1))]
        dt[np.abs((s[1:] + s[:-1]) / 2 - s[index]) <= 0.75] *= multiplier
        out[1:, 2] = out[0, 2] + np.cumsum(dt)
    assert np.array_equal(out[:, :2], stroke[:, :2]) and np.all(np.diff(out[:, 2]) > 0)
    return out


def main():
    data = json.loads((phone / "work/pairs.json").read_text())
    families = {}
    for x in data:
        key = "".join(c for c, _ in groups(x["reading"]))
        families.setdefault(key, set()).add(x["reading"])
    rows, checks, distances = [], set(), []
    rng = np.random.default_rng(815)

    def synth(text):
        if not text:
            return []
        return [synth_stroke(spell(text), pos, rng, target_sigma=0.1, shift_sigma=0.03).tolist()]

    for path, words in sorted(families.items()):
        short, *longer = sorted(words, key=lambda x: (len(spell(x)), x))
        for long in longer:
            pair = short, long
            checks.add(pair)
            (key,) = [i for i, (a, b) in enumerate(zip(groups(short), groups(long))) if a != b]
            group = "促音" if "っ" in long else ("ん" if path[key] == "n" else "母音")
            context = {"alone": "_"}
            if pair in frames:
                context.update(zip(("short", "long"), frames[pair]))
            fixed = {}
            for name, pattern in context.items():
                before, after = pattern.split("_")
                fixed[name] = (
                    synth(before),
                    synth(after),
                    [jaconv.hira2kata(pattern.replace("_", w)) for w in pair],
                )
            for trial, x in enumerate(data):
                if x["reading"] not in pair:
                    continue
                assert len(x["strokes"]) == 1
                stroke = np.asarray(x["strokes"][0], dtype=float)
                indices = locate(stroke[:, :2], path)
                center = indices[key]
                distances.append(np.linalg.norm(stroke[center, :2] - pos[path[key]]))
                # 対照は対象キーから道のりが最も離れた端のキー。
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(stroke[:, :2], axis=0), axis=1))]
                other = max(indices, key=lambda j: abs(arc[j] - arc[center]))
                variants = {
                    "original": stroke,
                    "fast": retime(stroke, center, 0.5),
                    "slow": retime(stroke, center, 2),
                    "global": retime(stroke, None, 2),
                    "otherFast": retime(stroke, other, 0.5),
                    "otherSlow": retime(stroke, other, 2),
                }
                assert variants["slow"][-1, 2] > variants["fast"][-1, 2]
                for name, (before, after, options) in fixed.items():
                    for speed, points in variants.items():
                        if name != "alone" and speed not in ("original", "fast", "slow"):
                            continue
                        rows.append(
                            dict(
                                strokes=before + [points.tolist()] + after,
                                options=options,
                                context=name,
                                speed=speed,
                                group=group,
                                pair=len(checks),
                                trial=trial,
                                repeated=x["reading"] == long,
                            )
                        )
    assert len(data) == 117 and len(checks) == 20 and frames.keys() <= checks
    assert len({x["trial"] for x in rows}) == len(data)
    out = phone / "work/ambiguity"
    out.mkdir(exist_ok=True, parents=True)
    (out / "probes.json").write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    print(
        "比較数",
        len(distances),
        "対象キーからの距離 中央値と最大値",
        np.median(distances),
        max(distances),
        "総条件数",
        len(rows),
    )


if __name__ == "__main__":
    main()
