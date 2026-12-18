"""なぞり→文モデルの学習・評価用の文を、田中コーパスから作る（1回だけ実行する）。

出力（llm/data/）:
  sentences_train.jsonl  学習用の文
  sentences_test.jsonl   評価用の文（学習に使わない）。最小対の語を含む文と、一般の文
  words.jsonl            単語だけの入力（語彙の上位1万語。表記は最も多いもの）

文の条件: 日本語の文字だけ、文節 1〜6 個、かな 30 文字以下、1文節 12 かな以下、すべての文節をローマ字にできる。
文節の区切りは、Web アプリの文章モード（webapp/build_sentences.py）と同じ規則。
文章モードで出題する文（webapp/sentences.json）は、学習からも評価からも除く（実データの評価用に取っておく）。

  source ~/venvs/nazori/bin/activate
  cd nazori/llm && python corpus.py
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "rq1"))
sys.path.insert(0, str(HERE.parent / "webapp"))
from build_vocab import JP_RE, TANAKA, reading_of  # noqa: E402
from build_sentences import chunk  # noqa: E402
from kana_romaji import kana_to_romaji  # noqa: E402
from lexicon import VOCAB_DIR  # noqa: E402
from wordlist import PAIR_WORDS  # noqa: E402

OUT = HERE / "data"
N_TEST_PAIR, N_TEST_GENERAL = 400, 400


def sentences():
    held = json.loads((HERE.parent / "webapp" / "sentences.json").read_text(encoding="utf-8"))
    held_lines = {s["line"] for k in ("practice", "trials") for s in held[k]}
    seen = set()
    for ln, line in enumerate(TANAKA.read_text(encoding="utf-8").splitlines()):
        if ln in held_lines:
            continue
        p = line.split("\t")
        if len(p) != 2:
            continue
        toks = [t for t in p[1].split() if t not in ("。", "、")]
        if not toks or not all(JP_RE.match(t) for t in toks):
            continue
        surface = "".join(toks)
        if surface in seen:
            continue
        rs = [reading_of(t) for t in toks]
        if any(not r for r in rs):
            continue
        ch = chunk(toks, rs)
        kana = sum(len(c["reading"]) for c in ch)
        if not (1 <= len(ch) <= 6 and kana <= 30) or max(len(c["reading"]) for c in ch) > 12:
            continue
        try:
            for c in ch:
                c["hepburn"] = kana_to_romaji(c["reading"])
                c["kunrei"] = kana_to_romaji(c["reading"], "kunrei")
        except ValueError:
            continue
        seen.add(surface)
        words = {w for c in ch for w in c["words"]}
        yield {"line": ln, "surface": surface,
               "chunks": [{k: c[k] for k in ("surface", "reading", "hepburn", "kunrei")} for c in ch],
               "pair_words": sorted(words & PAIR_WORDS)}


def words():
    out = []
    with open(VOCAB_DIR / "ja_tanaka.csv", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i >= 10000:
                break
            top = r["surfaces"].split()[0].rsplit(":", 1)[0] if r["surfaces"] else r["reading"]
            out.append({"surface": top, "count": float(r["count"]),
                        "chunks": [{"surface": top, "reading": r["reading"],
                                    "hepburn": r["romaji_hepburn"], "kunrei": r["romaji_kunrei"]}]})
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pool = list(sentences())
    rng = random.Random(0)
    rng.shuffle(pool)
    pair = [s for s in pool if s["pair_words"]]
    general = [s for s in pool if not s["pair_words"]]
    test = pair[:N_TEST_PAIR] + general[:N_TEST_GENERAL]
    train = pair[N_TEST_PAIR:] + general[N_TEST_GENERAL:]
    rng.shuffle(train)
    for name, lst in (("sentences_train", train), ("sentences_test", test), ("words", words())):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for s in lst:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(name, len(lst))
    print("最小対の語を含む文:", len(pair), "（評価に", min(N_TEST_PAIR, len(pair)), "）")
    print("例:", " / ".join(c["surface"] for c in train[0]["chunks"]), "｜", " / ".join(c["hepburn"] for c in train[0]["chunks"]))


if __name__ == "__main__":
    main()
