"""比べる線を、記録から読む（nazori/ は読むだけ）。線の座標は、比べる処理の中だけで使い、画面にも結果にも出さない。

組：m1・m2（指を離して続ける、iPhone の配置）、c1（朝の一筆）、e0（実験 0 の一筆）、s40（文章モード、文節ごと）。
1 件：{"id", "set", "reading", "surface", "seen"（文が学習データにあるか）, "layout", "strokes": [(n,3) の配列 [x, y, t]。t は最初の線からの秒]}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

NAZORI = Path(__file__).resolve().parents[2] / "nazori"
WEB = NAZORI / "webapp"
PILOTS = {"m1": ["data_onestroke/nazori-pilot-d8421282384e7edb.json"], "m2": ["data_onestroke/nazori-pilot-7b242afffaaa158b.json"],
          "c1": ["data_onestroke/nazori-pilot-e1369f882cec7a83.json"],
          "e0": ["data_pilot/nazori-pilot-957c3fe9b973a327.json", "data_pilot/nazori-pilot-40a243a1a8a0f3ac.json"]}
SETS = ("m2", "c1", "e0", "s40", "m1")
GAP, GAP_MAX = 0.65, 2.0          # 線と線の間（秒）：間に消した線があるとき・記録がないとき・長すぎるときは GAP
Q_CENTER = (25.0, 683.5)          # iOS 27 標準のローマ字キーボード（iPhone 18 Pro Max）の、q のキーの見た目の中心（pt）
PITCH = (440 * 130 / 1320, 56.0)  # キーの横の間隔、段の間隔（pt）


def _w(y: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - np.abs(y - 1.0), 0.0, 1.0)


def v1_to_iphone(p: np.ndarray) -> np.ndarray:
    """学習の配置（2 段目が 0.5 右）→ iPhone の配置。onestroke.iphone_to_v1 の逆（y は変わらないので、ぴったり戻る）。"""
    q = np.array(p, float); q[:, 0] -= 0.5 * _w(q[:, 1]); return q


def iphone_to_v1(p: np.ndarray) -> np.ndarray:
    q = np.array(p, float); q[:, 0] += 0.5 * _w(q[:, 1]); return q


def _join(strokes, gaps) -> list[np.ndarray]:
    out, t = [], 0.0
    for i, s in enumerate(strokes):
        s = np.array(s, float); s[:, 2] -= s[0, 2]
        if i:
            t += gaps[i - 1] if gaps[i - 1] is not None and 0 < gaps[i - 1] <= GAP_MAX else GAP
        s[:, 2] += t; t = s[-1, 2]; out.append(s)
    return out


def _pilot(name: str) -> list[dict]:
    out = []
    for f in PILOTS[name]:
        d = json.loads((WEB / f).read_text(encoding="utf-8"))
        by: dict[str, list[dict]] = {}
        for row in d["attempts"]:
            if row["phase"] == "trial":
                by.setdefault(row["sentence_id"], []).append(row)
        for sid, rows in by.items():
            rows.sort(key=lambda r: r["start_s"])
            acc = [r for r in rows if r["status"] == "accepted" and r["points"]]
            gaps = []
            for a, b in zip(acc, acc[1:]):
                between = any(a["start_s"] < r["start_s"] < b["start_s"] for r in rows if r["status"] != "accepted")
                gaps.append(None if between else b["start_s"] - a["end_s"])
            out.append({"id": f"{name}:{sid}", "set": name, "reading": acc[0]["reading"], "surface": acc[0]["surface"],
                        "layout": d["layout"], "strokes": _join([r["points"] for r in acc], gaps)})
    return out


def _s40() -> list[dict]:
    """文章モードの共通の 40 文。選び方は eval_llm.load_sentence_trials と同じ（文節ごとに、最後に受理された線。全部の文節がそろった文だけ）。"""
    by_id = {s["id"]: s for s in json.loads((WEB / "sentences.json").read_text(encoding="utf-8"))["trials"]}
    groups: dict = {}
    for line in (WEB / "data/traces/P01.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("task") == "sentences" and r["phase"] == "trial" and r["status"] == "accepted" and r["sentence_id"] in by_id:
            groups.setdefault((r["session_id"], r["sentence_id"]), {})[r["chunk_index"]] = r
    out = []
    for (_, sid), ch in groups.items():
        s = by_id[sid]
        if len(ch) != len(s["chunks"]):
            continue
        rows = [ch[k] for k in range(len(ch))]
        gaps = [b["t_offset"] - (a["t_offset"] + a["points"][-1][2] - a["points"][0][2]) for a, b in zip(rows, rows[1:])]
        out.append({"id": f"s40:{sid}", "set": "s40", "reading": "".join(c["reading"] for c in s["chunks"]), "surface": s["surface"],
                    "layout": "qwerty-v1", "strokes": _join([r["points"] for r in rows], gaps), "gaps": gaps})
    return out


def load(names=SETS) -> list[dict]:
    seen = {json.loads(l)["surface"] for l in (NAZORI / "llm/data/sentences_train.jsonl").open(encoding="utf-8")}
    items = [it for n in names for it in (_s40() if n == "s40" else _pilot(n))]
    for it in items:
        it["seen"] = it["surface"] in seen
        if it["id"] == "m1:pool:1227":                              # 正解の読みの付け間違い（設計.md）
            it["reading"] = it["reading"].replace("おちちさん", "おとうさん")
    return items


def for_ours(it: dict) -> list[np.ndarray]:
    """一体型に入れる座標（学習の配置）。"""
    return [iphone_to_v1(s) if it["layout"] == "iphone-ja-v1" else s for s in it["strokes"]]


def for_ios(it: dict, shift=(0.0, 0.0)) -> list[list[list[float]]]:
    """iOS の画面に送る座標（pt）。"""
    ph = [s if it["layout"] == "iphone-ja-v1" else v1_to_iphone(s) for s in it["strokes"]]
    return [[[round(Q_CENTER[0] + PITCH[0] * x + shift[0], 3), round(Q_CENTER[1] + PITCH[1] * y + shift[1], 3), round(t, 6)] for x, y, t in s] for s in ph]


if __name__ == "__main__":
    its = load()
    for n in SETS:
        g = [i for i in its if i["set"] == n]
        d = [b - a for i in g for s in i["strokes"] for a, b in zip(s[:, 2], s[1:, 2])]
        print(n, "文", len(g), "学習で見た文", sum(i["seen"] for i in g), "線", sum(len(i["strokes"]) for i in g), "かな", sum(len(i["reading"]) for i in g),
              "16 ms より近い点", f"{np.mean(np.array(d) < .016):.1%}", "合計の秒", round(sum(i["strokes"][-1][-1, 2] for i in g)))
    from onestroke import iphone_to_v1 as ref
    p = np.random.default_rng(0).uniform([-1, -1, 0], [10, 3, 1], (1000, 3))
    print("変換：既存の関数と一致", np.allclose(ref(p), iphone_to_v1(p)), "往復で戻る", np.allclose(v1_to_iphone(iphone_to_v1(p)), p))
