"""推定に使う語彙（読みと頻度）と、ローマ字の綴りの候補。

日本語の各語（かな読み）には、ヘボン式と訓令式の2つの綴りを持たせる。
  - use_variants=False（補正なし）: ヘボン式だけ
  - use_variants=True （補正あり）: ヘボン式＋訓令式（綴りの揺れを同じかなとしてまとめる）
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

VOCAB_DIR = Path(__file__).resolve().parents[1] / "rq1" / "results" / "vocab"


@dataclass
class Entry:
    reading: str                    # 日本語はかな読み、英語は単語
    freq: float
    spellings: dict = field(default_factory=dict)   # 綴りの種類 → ローマ字
    category: str = "none"


def ja_category(reading: str, hepburn: str) -> str:
    """重複文字の原因で語を分類する（評価の種類別集計用）。"""
    if "っ" in reading:
        return "促音"
    if "nn" in hepburn:
        return "撥音(nn)"
    if "ー" in reading or any(v * 2 in hepburn for v in "aiueo"):
        return "長音・母音の連続"
    if any(c in reading for c in "ゃゅょ"):
        return "拗音"
    return "その他"


def load_ja(n: int, name: str = "ja_tanaka") -> list[Entry]:
    out = []
    with open(VOCAB_DIR / f"{name}.csv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i >= n:
                break
            sp = {"hepburn": r["romaji_hepburn"], "kunrei": r["romaji_kunrei"]}
            out.append(Entry(r["reading"], float(r["count"]), sp, ja_category(r["reading"], sp["hepburn"])))
    return out


def load_en(n: int, name: str = "en_tanaka") -> list[Entry]:
    out = []
    with open(VOCAB_DIR / f"{name}.csv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i >= n:
                break
            out.append(Entry(r["word"], float(r["count"]), {"en": r["word"]}, "英語"))
    return out
