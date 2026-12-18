"""RQ1: 日本語ローマ字と英語の、なぞり入力の曖昧さを同じ指標で比べる。

指標（先行研究まとめ 第1節・第7節の推奨に従う）:
  identical      理想軌跡（重複を縮めたキー中心の折れ線、直線上の中間点は除去）が
                 他の語と完全に同じになる語の割合（Smith ら 2015 の「同一ジェスチャ率」）
  dup_collision  重複文字を縮めたキー列が他の語と同じになる語の割合（促音・長音・撥音の影響）
  collinear      重複以外の理由（直線上の通過）で他の語と同じ軌跡になる語の割合
  clarity        最も近い別の語の理想軌跡までの平均点間距離（キー幅単位）を頻度で重み付け平均
                 （Smith ら 2015 の gesture clarity。英語 QWERTY の報告値 0.391）
  homophone      （日本語のみ）同じ読みに複数の表記がある割合（かな→漢字の層の曖昧さ）

使い方:  python ambiguity.py   → results/rq1_results.json, results/rq1_summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "common"))

import collections
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from keyboard import (PHONE_OFFSETS, PHYSICAL_OFFSETS, collapse, key_positions,
                      path_length, polyline, resample, signature, simplify)

HERE = Path(__file__).resolve().parent
VOCAB = HERE / "results" / "vocab"
OUT = HERE / "results"
K_POINTS = 50
N_CANDIDATES = 30


# ---------------------------------------------------------------- 語彙の読み込み
def load_en(name: str) -> list[dict]:
    with open(VOCAB / f"{name}.csv", encoding="utf-8") as f:
        return [{"label": r["word"], "keys": r["word"], "w": float(r["count"])} for r in csv.DictReader(f)]


def load_ja(name: str, style: str) -> list[dict]:
    col = "romaji_hepburn" if style == "hepburn" else "romaji_kunrei"
    rows = []
    with open(VOCAB / f"{name}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"label": r["reading"], "keys": r[col], "w": float(r["count"]),
                         "n_surfaces": int(r["n_surfaces"]), "top_share": float(r["top_surface_share"]),
                         "surfaces": r["surfaces"]})
    return rows


# ---------------------------------------------------------------- 指標の計算
def analyze(entries: list[dict], pos: dict) -> dict:
    n = len(entries)
    w = np.array([e["w"] for e in entries])
    wsum = w.sum()

    collapsed = [collapse(e["keys"]) for e in entries]
    polys = [simplify(polyline(c, pos)) for c in collapsed]
    sigs = [signature(p) for p in polys]

    # 同一軌跡のグループ
    by_sig = collections.defaultdict(list)
    for i, s in enumerate(sigs):
        by_sig[s].append(i)
    by_col = collections.defaultdict(set)
    for i, c in enumerate(collapsed):
        by_col[c].add(entries[i]["keys"])

    identical = np.array([len(by_sig[s]) > 1 for s in sigs])
    dup = np.array([len(by_col[c]) > 1 for c in collapsed])
    collinear = np.array([len({collapsed[j] for j in by_sig[s]}) > 1 for s in sigs])

    # gesture clarity：最も近い別の語までの平均点間距離
    V = np.stack([resample(p, K_POINTS) for p in polys]).astype(np.float32)   # (n, K, 2)
    flat = V.reshape(n, -1)
    k = min(N_CANDIDATES + 1, n)
    nn = NearestNeighbors(n_neighbors=k, algorithm="brute").fit(flat)
    _, idx = nn.kneighbors(flat)
    nn_dist = np.empty(n)
    for i in range(n):
        cand = idx[i][idx[i] != i]
        d = np.linalg.norm(V[cand] - V[i], axis=2).mean(axis=1)
        nn_dist[i] = d.min()

    raw_len = np.array([len(e["keys"]) for e in entries])
    col_len = np.array([len(c) for c in collapsed])
    plen = np.array([path_length(polyline(c, pos)) for c in collapsed])

    def rate(mask):
        return {"unweighted": float(mask.mean()), "weighted": float(w[mask].sum() / wsum)}

    res = {
        "n": n,
        "identical": rate(identical),
        "dup_collision": rate(dup),
        "collinear": rate(collinear),
        "clarity_weighted": float((nn_dist * w).sum() / wsum),
        "nn_mean": float(nn_dist.mean()),
        "nn_median": float(np.median(nn_dist)),
        "nn_lt_0.25": rate(nn_dist < 0.25),
        "nn_lt_0.5": rate(nn_dist < 0.5),
        "mean_keys": float(raw_len.mean()),
        "mean_collapsed_keys": float(col_len.mean()),
        "mean_path_len": float(plen.mean()),
        "frac_with_repeat": rate(raw_len != col_len),
    }

    # 例：頻度の高い同一軌跡のグループ
    groups = [g for g in by_sig.values() if len(g) > 1]
    groups.sort(key=lambda g: -w[g].sum())
    res["examples_identical"] = [[entries[i]["label"] + "(" + entries[i]["keys"] + ")" for i in sorted(g, key=lambda j: -w[j])][:5]
                                 for g in groups[:15]]
    return res


def homophone_stats(entries: list[dict]) -> dict:
    w = np.array([e["w"] for e in entries])
    multi = np.array([e["n_surfaces"] > 1 for e in entries])
    top = np.array([e["top_share"] for e in entries])
    return {
        "readings_with_multiple_surfaces": {"unweighted": float(multi.mean()), "weighted": float(w[multi].sum() / w.sum())},
        "unigram_top1_conversion_upper": float((w * top).sum() / w.sum()),
    }


def letter_correlation(en: list[dict], ja: list[dict]) -> dict:
    letters = "abcdefghijklmnopqrstuvwxyz"
    def uni(entries):
        c = collections.Counter()
        for e in entries:
            for ch in e["keys"]:
                if ch in letters:
                    c[ch] += e["w"]
        v = np.array([c[ch] for ch in letters]); return v / v.sum()
    def bi(entries):
        c = collections.Counter()
        for e in entries:
            s = [ch for ch in e["keys"] if ch in letters]
            for a, b in zip(s, s[1:]):
                c[a + b] += e["w"]
        v = np.array([c[a + b] for a in letters for b in letters], dtype=float); return v / v.sum()
    return {"unigram_pearson": float(np.corrcoef(uni(en), uni(ja))[0, 1]),
            "bigram_pearson": float(np.corrcoef(bi(en), bi(ja))[0, 1])}


def coverage(entries: list[dict], n: int) -> float:
    w = np.array([e["w"] for e in entries])
    return float(w[:n].sum() / w.sum())


# ---------------------------------------------------------------- 実行
def main() -> None:
    results = {"settings": {"k_points": K_POINTS, "n_candidates": N_CANDIDATES}}
    phone = key_positions(PHONE_OFFSETS, 1.0)

    en_wf = load_en("en_wf")
    en_ta = load_en("en_tanaka")
    ja_ta = {s: load_ja("ja_tanaka", s) for s in ("hepburn", "kunrei")}
    ja_wf = load_ja("ja_wf", "hepburn")

    main_runs = []
    # 照合用：英語 wordfreq 4万語（Smith ら 2015 と同規模）
    main_runs.append(("en_wf", 40000, en_wf))
    for N in (5000, 10000, 20000):
        main_runs.append(("en_tanaka", N, en_ta))
        main_runs.append(("ja_tanaka_hepburn", N, ja_ta["hepburn"]))
        main_runs.append(("ja_tanaka_kunrei", N, ja_ta["kunrei"]))
        main_runs.append(("en_wf", N, en_wf))
        main_runs.append(("ja_wf_hepburn", N, ja_wf))
    main_runs.append(("ja_wf_hepburn", 40000, ja_wf))

    results["main"] = {}
    for name, N, entries in main_runs:
        sub = entries[:N]
        key = f"{name}@{N}"
        print("analyzing", key, flush=True)
        r = analyze(sub, phone)
        r["coverage"] = coverage(entries, N)
        if name.startswith("ja"):
            r["homophone"] = homophone_stats(sub)
        results["main"][key] = r

    # 感度分析：キー配置（段のずれ・縦の間隔）を変える（1万語）
    results["sensitivity"] = {}
    geoms = {"phone_pitch1.0": (PHONE_OFFSETS, 1.0), "phone_pitch1.4": (PHONE_OFFSETS, 1.4),
             "physical_pitch1.0": (PHYSICAL_OFFSETS, 1.0)}
    for gname, (offs, pitch) in geoms.items():
        pos = key_positions(offs, pitch)
        for name, entries in (("en_tanaka", en_ta), ("ja_tanaka_hepburn", ja_ta["hepburn"])):
            key = f"{name}@10000/{gname}"
            print("analyzing", key, flush=True)
            r = analyze(entries[:10000], pos)
            r.pop("examples_identical")
            results["sensitivity"][key] = r

    results["letter_correlation_tanaka_en_vs_ja"] = letter_correlation(en_ta, ja_ta["hepburn"])

    OUT.mkdir(exist_ok=True)
    with open(OUT / "rq1_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("saved", OUT / "rq1_results.json")


if __name__ == "__main__":
    main()
