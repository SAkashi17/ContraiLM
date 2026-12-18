"""iOS 標準のなぞり入力の仕組みを、外から探る線（機械の線と、本人の単語モードの最小対）。中身の解析はせず、入れたものと出てきたものだけを見る。

  python probes.py pairs|context|units|speed|real      線を iOS に入れて results/probe_<名前>.jsonl に書く（同じ線を 2 回。real は 1 回）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); import data  # noqa: E402

POS = {ch: np.array([c + o, r], float) for r, (row, o) in enumerate(zip(["qwertyuiop", "asdfghjkl-", "zxcvbnm"], [0, 0, 1.5])) for c, ch in enumerate(row)}
HZ, SPEED, DWELL = 60.0, 11.0, 0.05                  # 速さ（キー幅／秒）と、どのキーでも止まる時間（秒）
# （短い綴り, 長い綴り, 重なるキー, 比べるための重ならないキー）
PAIRS = [("kite", "kitte", "t", "i"), ("ite", "itte", "t", "e"), ("i", "ii", "i", None), ("koi", "kooi", "o", "i"), ("to", "too", "o", "t"), ("kate", "katte", "t", "a"),
         ("saka", "sakka", "k", "s"), ("kinen", "kinnen", "n", "i"), ("ie", "iie", "i", "e"), ("obasan", "obaasan", "a", "s")]


def line(keys: str, hold: dict[int, float] | None = None, shape: tuple[int, str, float] | None = None, speed: float = 1.0, shift=(0.0, 0.0), t0: float = 0.0) -> np.ndarray:
    """キーの中心を直線で結ぶ線（[x, y, t]、iPhone の配置）。同じキーが続く所は 1 つにまとめる（形は同じになる）。
    hold：まとめたあとの何番目のキーで、何秒余分に止まるか。shape：(何番目, "loop" か "shake", 大きさ)。speed：全体の速さの倍率。"""
    seq = [k for i, k in enumerate(keys) if i == 0 or keys[i - 1] != k]
    pts, t = [], 0.0
    def go(p, dt):
        nonlocal t
        t += dt; pts.append((*p, t))
    for i, k in enumerate(seq):
        p = POS[k]
        if i == 0: pts.append((*p, 0.0))
        else: go(p, max(0.05, float(np.hypot(p[0] - POS[seq[i - 1]][0], (p[1] - POS[seq[i - 1]][1]) * 1.29)) / SPEED))
        go(p, DWELL + (hold or {}).get(i, 0.0))
        if shape and shape[0] == i:
            _, kind, r = shape
            if kind == "loop":
                for a in np.linspace(0, 2 * np.pi, 17)[1:]: go(p + [r * np.sin(a), -r / 1.29 * (1 - np.cos(a))], 0.018 * r / 0.3)
            else:
                for dx in (r, -r, r, -r, 0): go(p + [dx, 0], 0.05 * r / 0.3)
    k = np.array(pts); g = np.append(np.arange(0, k[-1, 2], speed / HZ), k[-1, 2])
    return np.column_stack([np.interp(g, k[:, 2], k[:, 0]) + shift[0], np.interp(g, k[:, 2], k[:, 1]) + shift[1], g / speed + t0])


def screen(a: np.ndarray) -> list:
    return [[round(data.Q_CENTER[0] + data.PITCH[0] * x, 3), round(data.Q_CENTER[1] + data.PITCH[1] * y, 3), round(float(t), 6)] for x, y, t in a]


def at(keys: str, ch: str) -> int:
    seq = [k for i, k in enumerate(keys) if i == 0 or keys[i - 1] != k]
    return seq.index(ch) if keys != "kinnen" else 2


def pairs() -> list[dict]:
    out = []
    for short, long, d, other in PAIRS:
        i = at(long, d); name = f"{short}/{long}"
        out.append({"id": f"{name}|そのまま", "strokes": [screen(line(short))]})
        for s in (0.1, 0.2, 0.4, 0.8):
            out.append({"id": f"{name}|重なるキーで{s}秒", "strokes": [screen(line(short, {i: s}))]})
            if other: out.append({"id": f"{name}|別のキーで{s}秒", "strokes": [screen(line(short, {at(long, other): s}))]})
        for kind, r in (("loop", 0.3), ("loop", 0.6), ("shake", 0.3), ("shake", 0.6)):
            out.append({"id": f"{name}|重なるキーで{'輪' if kind == 'loop' else '往復'}{r}", "strokes": [screen(line(short, shape=(i, kind, r)))]})
            if other: out.append({"id": f"{name}|別のキーで{'輪' if kind == 'loop' else '往復'}{r}", "strokes": [screen(line(short, shape=(at(long, other), kind, r)))]})
    return out


CONTEXT = [("kite", ["", "郵便局で", "早くこっちに", "はさみで紙を", "昨日その話を", "寒いからコートを"]), ("saka", ["", "有名な", "急な", "この本の"]), ("kate", ["", "試合に", "スーパーで牛乳を", "今日は絶対に"]),
           ("ite", ["", "学校に", "ずっとここに", "昨日、母がそう"]), ("koi", ["", "池の", "初めての", "塩分が", "髭が"]), ("kinen", ["", "結婚", "地球の気温は", "この部屋は"]),
           ("hashi", ["", "川にかかる", "ご飯を食べる", "道の"]), ("kami", ["", "白い", "長い", "神社の"]), ("ame", ["", "昨日から", "甘い"]), ("kikai", ["", "工場の", "またとない"])]


def context() -> list[dict]:
    return [{"id": f"{w}|前：{p or '（なし）'}", "prefix": p, "strokes": [screen(line(w))]} for w, ps in CONTEXT for p in ps]


# （綴りを文節で区切ったもの, 正解の読み）。比べる文・学習の文とは別に、ここで作った
UNITS = {"単語": ["tegami", "densha", "tomodachi", "gakkou", "toukyou", "kaisha", "shinbun", "byouin"],
         "文節": ["tegamiwo", "denshade", "tomodachito", "gakkouni", "toukyoukara", "kaishano", "shinbunwa", "byouindeha"],
         "短い文": ["asa hayaku okita", "ame ga futte kita", "eki made aruku", "hon wo yomitai", "kazoku to hanasu", "gohan wo tabeta", "ashita ha yasumi", "kasa wo wasureta"],
         "長い文": ["kinouha tomodachito eigawo miteimashita", "densyaga okuretanode chikoku shimashita", "shuumatsuha kazokude umini ikimasu", "atarashii pasokonwo kaitaito omotteiru",
                 "toshokande karita honwo kaeshini iku", "ashitano kaigiha gogo sanjikara desu", "kyouha samuinode atatakai nabega tabetai", "natsuyasumini hokkaidouwo ryokou shita"]}


def units() -> list[dict]:
    out = []
    for kind, words in UNITS.items():
        for w in words:
            keys = w.replace(" ", ""); out.append({"id": f"{kind}|1 本|{w}", "strokes": [screen(line(keys))]})
            parts = w.split(" ")
            if len(parts) < 2: continue
            def lifts(ps):
                st, t = [], 0.0
                for p in ps: a = line(p, t0=t); st.append(screen(a)); t = float(a[-1, 2]) + 0.5
                return st
            full = lifts(parts)
            out += [{"id": f"{kind}|文節で離す {k}/{len(parts)}|{w}", "strokes": full[:k]} for k in range(1, len(parts) + 1)]
            cut = [keys[i:i + 5] for i in range(0, len(keys), 5)]                       # 文節と関係なく 5 キーごとに離す（語の途中で切れる）
            if len(cut) > 1 and len(cut[-1]) == 1: cut[-2] += cut.pop()
            out.append({"id": f"{kind}|5 キーごとに離す|{w}", "strokes": lifts(cut)})
    return out


def speed() -> list[dict]:
    out = []
    for w in UNITS["単語"][:5] + [x.replace(" ", "") for x in UNITS["短い文"][:5]]:
        for v in (0.5, 1.0, 2.0, 3.0): out.append({"id": f"{w}|速さ {v} 倍", "strokes": [screen(line(w, speed=v))]})
        for dx, dy in ((0.3, 0), (-0.3, 0), (0.5, 0), (-0.5, 0), (0, 0.3), (0, -0.3)): out.append({"id": f"{w}|ずれ {dx:+},{dy:+}", "strokes": [screen(line(w, shift=(dx, dy)))]})
    return out


def real() -> list[dict]:
    """本人が単語モードで実際になぞった最小対（pair_id のある行）。v1 の配置なので、iPhone の配置に直す。"""
    rows = [json.loads(l) for l in (data.WEB / "data/traces/P01.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r.get("task", "words") == "words" and r["phase"] == "trial" and r["status"] == "accepted" and r["pair_id"] is not None]
    out = []
    for n, r in enumerate(rows):
        p = np.array(r["points"], float); p[:, 2] -= p[0, 2]
        out.append({"id": f"{n:03d}|{r['pair_id']}|{r['pair_type']}|{r['reading']}|{r['surface']}|{r['rep']}", "strokes": data.for_ios({"layout": "qwerty-v1", "strokes": [p]})})
    return out


if __name__ == "__main__":
    import ios
    name = sys.argv[1]; items = {"pairs": pairs, "context": context, "units": units, "speed": speed, "real": real}[name]()
    for i in items: i["expand"] = True
    for rep in (1, 2) if name != "real" else (1,):
        good = ios.collect(items if rep == 1 else items[::-1], Path(__file__).resolve().parent / "results" / f"probe_{name}_{rep}.jsonl")
        print(name, rep, "有効", len(good), "/", len(items))
