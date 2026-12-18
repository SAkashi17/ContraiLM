"""文章モードの実データ：なぞりが文節の途中で切れている文を見つける。

文章モードでは、指を離すたびに「次の文節」へ進む。文節の途中で指が離れると、
その文節は途中までのなぞりで受理され、残りは次の文節のなぞりとして記録される（以降が1つずつずれる）。
こういう文は、入力に必要な文字が入っていないので、どの方法でも当てられない。

判定（モデルは使わない。キーの位置と軌跡だけで決める）:
  文節ごとに、ヘボン式・訓令式の綴りのうち合う方で
    ・始点が最初のキーから END_TOL キー幅より遠い
    ・終点が最後のキーから END_TOL キー幅より遠い
    ・軌跡の長さが、キーの中心を結んだ長さの MIN_RATIO 倍より短い
  のどれかに当てはまれば「途中で切れている」とみなす。1つでもあれば、その文は不完全。

使い方:
    python check_real_sentences.py                 # 共通の 40 文。results/real_sentence_check.{json,md} を書く
    python check_real_sentences.py --which eval2   # 測るための追加の 100 文。results/real_sentence_check_eval2.{json,md}
    python check_real_sentences.py --which train   # 学習用の文。results/real_sentence_check_train.{json,md}
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.keyboard import key_positions  # noqa: E402
from eval_llm import kana_to_romaji, load_sentence_trials  # noqa: E402

END_TOL = 2.0     # キー幅。ふつうの文節は始点 1.1・終点 1.6 以内に収まっている
MIN_RATIO = 0.6   # 軌跡の長さ ÷ キーの中心を結んだ長さ。ふつうは 0.8 以上
KP = key_positions()


def chunk_check(reading: str, traj: np.ndarray) -> dict:
    path = float(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1).sum())
    best = None
    for style in ("hepburn", "kunrei"):
        rom = kana_to_romaji(reading, style)
        pts = np.array([KP[ch] for ch in rom])
        ideal = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        d0 = float(np.linalg.norm(traj[0, :2] - pts[0]))
        d1 = float(np.linalg.norm(traj[-1, :2] - pts[-1]))
        ratio = path / ideal if ideal > 1e-6 else 1.0   # 「いい」のように同じキーだけの文節は長さで判定しない
        cut = d0 > END_TOL or d1 > END_TOL or ratio < MIN_RATIO
        c = {"romaji": rom, "start_dist": d0, "end_dist": d1, "ratio": ratio, "cut": cut}
        if best is None or (c["cut"], c["start_dist"] + c["end_dist"]) < (best["cut"], best["start_dist"] + best["end_dist"]):
            best = c
    return {**best, "points": int(len(traj)), "seconds": float(traj[-1, 2] - traj[0, 2])}


def check_all(which: str = "common", traces: Path | None = None) -> list[dict]:
    """文ごとの判定。順番は load_sentence_trials()（＝ほかの評価の real_rows）と同じ。"""
    out = []
    for pid, s, trajs in load_sentence_trials(which, traces):
        chunks = [{"reading": c["reading"], **chunk_check(c["reading"], t)} for c, t in zip(s["chunks"], trajs)]
        out.append({"pid": pid, "id": s["id"], "surface": s["surface"], "complete": not any(c["cut"] for c in chunks), "chunks": chunks})
    return out


def complete_mask(which: str = "common") -> list[bool]:
    return [r["complete"] for r in check_all(which)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="common", help="文の組：common（既定）／eval2／train。+ でつなぐと合わせる")
    ap.add_argument("--traces", default="", help="なぞりの記録の場所を変える（動作の確認用。このときは画面に出すだけで、ファイルは書かない）")
    args = ap.parse_args()
    rows = check_all(args.which, Path(args.traces) if args.traces else None)
    if not rows:
        print(f"{args.which} の文のなぞりは、まだありません。")
        return
    stem = "real_sentence_check" + ("" if args.which == "common" else "_" + args.which.replace("+", "_"))
    n_bad = sum(not r["complete"] for r in rows)
    n_chunks = sum(len(r["chunks"]) for r in rows)
    n_cut = sum(c["cut"] for r in rows for c in r["chunks"])
    res = {"end_tol": END_TOL, "min_ratio": MIN_RATIO, "n": len(rows), "n_incomplete": n_bad, "n_chunks": n_chunks, "n_cut_chunks": n_cut, "rows": rows}
    if not args.traces:
        (HERE / "results" / f"{stem}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# 文章モードの実データ：なぞりが途中で切れている文", "",
          f"判定: 始点か終点が、文節の最初／最後のキーから {END_TOL} キー幅より遠い、または軌跡の長さがキーの中心を結んだ長さの {MIN_RATIO} 倍より短い。", "",
          f"- 文の組: {args.which}。参加者ごとの文の数: " + "、".join(f"{p} {n} 文" for p, n in sorted(collections.Counter(r["pid"] for r in rows).items())),
          f"- 文 {len(rows)} 文のうち、途中で切れている文節を含む文: **{n_bad} 文**（文節では {n_chunks} 個のうち {n_cut} 個）", "",
          "| 文 | 文節 | 綴り | 始点のずれ | 終点のずれ | 長さの比 | 時間 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        for j, c in enumerate(r["chunks"]):
            if c["cut"]:
                md.append(f"| {r['surface']} | {j + 1}/{len(r['chunks'])} {c['reading']} | {c['romaji']} | {c['start_dist']:.1f} | {c['end_dist']:.1f} | {c['ratio']:.2f} | {c['seconds']:.1f} 秒 |")
    ok = [c for r in rows for c in r["chunks"] if not c["cut"]]
    md += ["", f"切れていない文節 {len(ok)} 個の範囲: 始点のずれ 最大 {max(c['start_dist'] for c in ok):.2f}、終点のずれ 最大 {max(c['end_dist'] for c in ok):.2f}、"
               f"長さの比 最小 {min(c['ratio'] for c in ok):.2f}"]
    if not args.traces:
        (HERE / "results" / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
