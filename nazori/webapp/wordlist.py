"""収集で出題する単語の選び方。

  練習 : 5語（全員共通、保存はするが練習として印を付ける）
  本番 : 通常の100語 ＋ 最小対（設定 PAIR_MODE で量を切り替える）
         通常 = 全員共通 50語 ＋ 人ごと 50語。どちらも 促音・撥音(nn)・長音・母音の連続・拗音・その他 を均等に
         共通は上位5千語から、人ごとは上位1万語から（共通と重ならないように）選ぶ

最小対（重なる文字の有無だけが違う語の組。きて／きって など）:
  なぞりの軌跡では区別できない語の組。人が重なる文字で自然に指を止めるか（や、ほかの手がかり）を
  調べるために出題する。目的は画面に出さず、通常の語に混ぜて並べる（わざと止まるのを避けるため）。
  PAIR_MODE:
    "extra"   … 20組の語を各3回、通常の100語に追加する（約120回追加。分類器の学習に足りる量）
    "replace" … 10組（20語）を、共通50語のうち20語と置き換える（1人の負担は変わらない）
    "none"    … 最小対を出さない
並び: 参加者 ID を種にして並べ替える。同じ語・同じ組の語が続かないように並べ直す。
"""

from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from keyboard import collapse  # noqa: E402
from lexicon import VOCAB_DIR, load_ja  # noqa: E402

CATEGORIES = ["促音", "撥音(nn)", "長音・母音の連続", "拗音", "その他"]
PER_CATEGORY = 10
PRACTICE = ["わたし", "がっこう", "ともだち", "きょう", "ありがとう"]
_BAD_START = re.compile(r"^[っんーゃゅょぁぃぅぇぉ]")

PAIR_MODE = "extra"
PAIR_REPS = 3

# 最小対（短い語, 長い語, 種類）。見せる表記は意味が分かるものを手で決める（"" はかなだけ）。
# 先頭の10組（促音5・長音5）が "replace" で使う組。
PAIRS = [
    ("きて", "きって", "促音"), ("いて", "いって", "促音"), ("おと", "おっと", "促音"),
    ("さか", "さっか", "促音"), ("いた", "いった", "促音"),
    ("おばさん", "おばあさん", "長音・母音の連続"), ("おじさん", "おじいさん", "長音・母音の連続"),
    ("ゆき", "ゆうき", "長音・母音の連続"), ("とる", "とおる", "長音・母音の連続"), ("とり", "とおり", "長音・母音の連続"),
    # ここから "extra" で追加する10組
    ("きた", "きった", "促音"), ("もと", "もっと", "促音"), ("じけん", "じっけん", "促音"),
    ("また", "まった", "促音"), ("している", "しっている", "促音"),
    ("おく", "おおく", "長音・母音の連続"), ("とく", "とおく", "長音・母音の連続"),
    ("きて", "きいて", "長音・母音の連続"), ("いえ", "いいえ", "長音・母音の連続"),
    ("みな", "みんな", "撥音(nn)"),
]
PAIR_SURFACE = {
    "きて": "来て", "きって": "切手", "いて": "", "いって": "行って", "おと": "音", "おっと": "夫",
    "さか": "坂", "さっか": "作家", "いた": "", "いった": "行った",
    "おばさん": "叔母さん", "おばあさん": "", "おじさん": "", "おじいさん": "",
    "ゆき": "雪", "ゆうき": "勇気", "とる": "取る", "とおる": "通る", "とり": "鳥", "とおり": "通り",
    "きた": "来た", "きった": "切った", "もと": "元", "もっと": "", "じけん": "事件", "じっけん": "実験",
    "また": "", "まった": "待った", "している": "", "しっている": "知っている",
    "おく": "置く", "おおく": "多く", "とく": "解く", "とおく": "遠く", "きいて": "聞いて",
    "いえ": "家", "いいえ": "", "みな": "皆", "みんな": "",
}


def _surfaces() -> dict[str, list[str]]:
    """読み → 表記の候補（頻度順）。"""
    out = {}
    with open(VOCAB_DIR / "ja_tanaka.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["reading"]] = [s.rsplit(":", 1)[0] for s in r["surfaces"].split()]
    return out


ENTRIES = load_ja(10000)
SURFACES = _surfaces()
_INDEX = {e.reading: i for i, e in enumerate(ENTRIES)}


def _usable(i: int) -> bool:
    e = ENTRIES[i]
    r = e.reading
    return len(r) >= 2 and not _BAD_START.match(r) and "x" not in e.spellings["hepburn"]


def item(i: int) -> dict:
    e = ENTRIES[i]
    if e.reading in PAIR_SURFACE:
        surf = PAIR_SURFACE[e.reading]
    else:
        cands = SURFACES.get(e.reading, [])
        top = cands[0] if cands else ""
        surf = "" if top in ("", e.reading) else top      # 最も多い表記がかなのときは漢字を出さない
    return {"id": i, "reading": e.reading, "surface": surf, "category": e.category}


def _check_pairs() -> None:
    """最小対がすべて語彙にあり、重なりを縮めると同じキー列になることを確かめる。"""
    for a, b, _ in PAIRS:
        for r in (a, b):
            if r not in _INDEX:
                raise ValueError(f"最小対の語が語彙にありません: {r}")
        ka, kb = (collapse(ENTRIES[_INDEX[r]].spellings["hepburn"]) for r in (a, b))
        if ka != kb:
            raise ValueError(f"最小対のキー列が一致しません: {a} {ka} / {b} {kb}")


_check_pairs()
PAIR_WORDS = {r for a, b, _ in PAIRS for r in (a, b)}


def _pick(pool: list[int], rng: np.random.Generator, per: int = PER_CATEGORY) -> list[int]:
    chosen = []
    for c in CATEGORIES:
        cand = [i for i in pool if ENTRIES[i].category == c]
        chosen += rng.choice(cand, size=per, replace=False).tolist()
    return chosen


_POOL_COMMON = [i for i in range(5000) if _usable(i) and ENTRIES[i].reading not in PAIR_WORDS]
_COMMON = _pick(_POOL_COMMON, np.random.default_rng(2026))


def _pair_items(mode: str) -> list[dict]:
    """最小対の出題。語ごとに pair_id（組の番号。複数の組に入る語は最初の組）・種類・何回目かを付ける。"""
    pairs = PAIRS[:10] if mode == "replace" else PAIRS
    reps = 1 if mode == "replace" else PAIR_REPS
    seen, out = set(), []
    for pid, (a, b, kind) in enumerate(pairs):
        for r in (a, b):
            if r in seen:
                continue
            seen.add(r)
            for k in range(reps):
                out.append(dict(item(_INDEX[r]), set="pair", pair_id=pid, pair_type=kind, rep=k + 1))
    return out


def _spread(items: list[dict], rng: np.random.Generator) -> list[dict]:
    """並べ替えたうえで、同じ語・同じ組の語が隣り合わないように入れ替える。"""
    order = [items[k] for k in rng.permutation(len(items))]

    def clash(a, b):
        if a["reading"] == b["reading"]:
            return True
        return a.get("set") == "pair" and b.get("set") == "pair" and a.get("pair_id") == b.get("pair_id")

    for i in range(1, len(order)):
        if clash(order[i - 1], order[i]):
            for j in range(i + 1, len(order)):
                ok_here = not clash(order[i - 1], order[j]) and (i + 1 >= len(order) or not clash(order[j], order[i + 1]))
                ok_there = not clash(order[j - 1], order[i]) and (j + 1 >= len(order) or not clash(order[i], order[j + 1]))
                if ok_here and ok_there:
                    order[i], order[j] = order[j], order[i]
                    break
    return order


def session_words(pid: str, mode: str = None) -> dict:
    mode = mode or PAIR_MODE
    seed = int(hashlib.sha256(pid.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    common = _COMMON
    if mode == "replace":                      # 共通50語のうち各種類4語ずつ（計20語）を最小対と置き換える
        keep = []
        for c in CATEGORIES:
            keep += [i for i in common if ENTRIES[i].category == c][: PER_CATEGORY - 4]
        common = keep
    pool = [i for i in range(len(ENTRIES)) if _usable(i) and i not in set(_COMMON)
            and ENTRIES[i].reading not in PAIR_WORDS]
    personal = _pick(pool, rng)
    trials = [dict(item(i), set="common") for i in common] + [dict(item(i), set="personal") for i in personal]
    if mode in ("extra", "replace"):
        trials += _pair_items(mode)
    readings = [e.reading for e in ENTRIES]
    practice = [dict(item(readings.index(r)), set="practice") for r in PRACTICE if r in readings]
    order = _spread(trials, rng)
    seen: dict[str, int] = {}
    for w in order:                            # 最小対の「何回目か」を出題順に振り直す
        if w.get("set") == "pair":
            seen[w["reading"]] = seen.get(w["reading"], 0) + 1
            w["rep"] = seen[w["reading"]]
    return {"practice": practice, "trials": order, "pair_mode": mode}
