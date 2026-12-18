"""評価用・開発用の合成データ。SHARK2 の評価（eval_shark2.py）と同じ乱数の手順で作り、保存して使い回す。

  test : 乱数の種 2。ばらつき low/mid/high × 語の選び方 freq/uniform、各 N_TEST 個（SHARK2 と同一）
  dev  : 乱数の種 1。ばらつき mid の freq/uniform 各 N_DEV 個（SHARK2 の調整に使ったものと同一）
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from keyboard import key_positions  # noqa: E402
from lexicon import load_en, load_ja  # noqa: E402
from eval_shark2 import N_DEV, N_TEST, VOCAB_N, make_set  # noqa: E402

CACHE = HERE / "results" / "testsets"


def entries_for(lang: str):
    return load_ja(VOCAB_N) if lang == "ja" else load_en(VOCAB_N)


def get(lang: str, kind: str) -> dict:
    """kind: 'test' または 'dev'。{条件名: items} を返す。"""
    path = CACHE / f"{lang}_{kind}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    pos = key_positions()
    entries = entries_for(lang)
    sets = {}
    if kind == "dev":
        rng = np.random.default_rng(1)
        sets["mid/freq"] = make_set(entries, N_DEV, "freq", rng, lang, "mid", pos)
        sets["mid/uniform"] = make_set(entries, N_DEV, "uniform", rng, lang, "mid", pos)
    else:
        rng = np.random.default_rng(2)
        for preset in ("low", "mid", "high"):
            for how in ("freq", "uniform"):
                sets[f"{preset}/{how}"] = make_set(entries, N_TEST, how, rng, lang, preset, pos)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(sets))
    return sets
