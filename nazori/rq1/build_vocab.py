"""RQ1 用の語彙を作る。

出力（results/vocab/）:
  en_wf.csv      英語 wordfreq 上位（先行研究 Smith ら 2015 の 4 万語との照合用）
  en_tanaka.csv  英語 田中コーパス（対訳の英語側）
  ja_tanaka.csv  日本語 田中コーパス（対訳の日本語側。活用語尾つきの単語単位）
  ja_wf.csv      日本語 wordfreq（形態素単位。活用の断片を除いたもの）

日本語は「かな読み」単位で集約する（同じ読みの別表記＝同音異義語は1つにまとめ、表記の数を記録する）。
"""

from __future__ import annotations

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "common"))

import collections
import csv
import re
from pathlib import Path

import fugashi
import wordfreq

from kana_romaji import kana_to_romaji, to_hiragana

ROOT = Path(__file__).resolve().parents[2]              # 人工知能演習/
TANAKA = ROOT / "nlp rl" / "nlp" / "dataset" / "data_full.txt"
OUT = Path(__file__).resolve().parent / "results" / "vocab"

JP_RE = re.compile(r"^[ぁ-ゖァ-ヺー一-龯々〆ヵヶ]+$")
KANA_RE = re.compile(r"^[ぁ-ゖァ-ヺー]+$")
EN_RE = re.compile(r"^[a-z]+$")

# UniDic の読みが日常の入力とずれる高頻度語の補正（読みは IME で普通に打つもの）
READING_OVERRIDE = {"私": "わたし", "日本": "にほん", "何": "なに", "時": "とき"}

tagger = fugashi.Tagger()


def reading_of(token: str) -> str | None:
    """単語のかな読み（ひらがな）。読めない場合は None。"""
    if token in READING_OVERRIDE:
        return READING_OVERRIDE[token]
    kana = []
    for m in tagger(token):
        k = m.feature.kana
        if m.surface in READING_OVERRIDE:
            k = READING_OVERRIDE[m.surface]
        if not k or k == "*":
            if KANA_RE.match(m.surface):
                k = m.surface
            else:
                return None
        kana.append(k)
    return to_hiragana("".join(kana))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def aggregate_ja(counter: collections.Counter) -> tuple[list[dict], dict]:
    """表記ごとの頻度を、かな読みごとに集約する。"""
    by_reading: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    dropped = collections.Counter()
    for tok, c in counter.items():
        if not JP_RE.match(tok):
            dropped["non_japanese"] += c
            continue
        r = reading_of(tok)
        if r is None:
            dropped["no_reading"] += c
            continue
        by_reading[r][tok] += c
    rows = []
    for r, surf in by_reading.items():
        try:
            hep = kana_to_romaji(r, "hepburn")
            kun = kana_to_romaji(r, "kunrei")
        except ValueError:
            dropped["romaji_fail"] += sum(surf.values())
            continue
        total = sum(surf.values())
        top = surf.most_common()
        rows.append({
            "reading": r, "count": total,
            "romaji_hepburn": hep, "romaji_kunrei": kun,
            "n_surfaces": len(top), "top_surface_share": top[0][1] / total,
            "surfaces": " ".join(f"{s}:{c}" for s, c in top[:5]),
        })
    rows.sort(key=lambda d: -d["count"])
    return rows, dict(dropped)


def main() -> None:
    stats = {}

    # --- 英語 wordfreq（照合用） ---
    en_wf = []
    for w in wordfreq.top_n_list("en", 80000):
        if EN_RE.match(w):
            en_wf.append({"word": w, "count": wordfreq.word_frequency(w, "en")})
        if len(en_wf) >= 40000:
            break
    write_csv(OUT / "en_wf.csv", en_wf, ["word", "count"])
    stats["en_wf"] = len(en_wf)

    # --- 田中コーパス ---
    en_c, ja_c = collections.Counter(), collections.Counter()
    with open(TANAKA, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            en_c.update(w.lower() for w in parts[0].split())
            ja_c.update(parts[1].split())
    en_rows = [{"word": w, "count": c} for w, c in en_c.most_common() if EN_RE.match(w)]
    write_csv(OUT / "en_tanaka.csv", en_rows, ["word", "count"])
    stats["en_tanaka_types"] = len(en_rows)
    stats["en_tanaka_tokens_alpha"] = sum(r["count"] for r in en_rows)

    ja_rows, dropped = aggregate_ja(ja_c)
    fields = ["reading", "count", "romaji_hepburn", "romaji_kunrei", "n_surfaces", "top_surface_share", "surfaces"]
    write_csv(OUT / "ja_tanaka.csv", ja_rows, fields)
    stats["ja_tanaka_readings"] = len(ja_rows)
    stats["ja_tanaka_tokens_kept"] = sum(r["count"] for r in ja_rows)
    stats["ja_tanaka_dropped"] = dropped

    # --- 日本語 wordfreq（形態素単位、活用の断片を除く） ---
    ja_wf = collections.Counter()
    ja_freq = wordfreq.get_frequency_dict("ja")      # トークン化せずに頻度を引く（MeCab 不要）
    for w in wordfreq.top_n_list("ja", 200000):
        if not JP_RE.match(w):
            continue
        ms = list(tagger(w))
        if len(ms) != 1:
            continue
        f = ms[0].feature
        c_form = getattr(f, "cForm", "*") or "*"
        if c_form != "*" and not c_form.startswith("終止形"):
            continue                     # 「なっ」「まし」のような活用の断片を除く
        ja_wf[w] = ja_freq.get(w, 0.0)
    ja_wf_rows, dropped_wf = aggregate_ja(ja_wf)
    write_csv(OUT / "ja_wf.csv", ja_wf_rows[:40000], fields)
    stats["ja_wf_readings"] = min(len(ja_wf_rows), 40000)
    stats["ja_wf_dropped"] = dropped_wf

    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    main()
