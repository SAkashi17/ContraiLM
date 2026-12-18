"""文章モードで、学習用に追加で出す文の候補（プール）を作る（1回だけ実行する）。

  共通の 40 文（sentences.json）は、全員が同じ文をなぞる「測るための文」。同じ文で学習すると文を覚えてしまうので、学習には使えない。
  学習用には、人ごとに違う文を追加でなぞってもらう。その候補をここで作る（server.py --extra_sentences N で、1人あたり N 文を出す）。

選び方:
  - llm/data/sentences_train.jsonl（なぞり→文モデルの学習用の文）から選ぶ。共通の 40 文と、合成の評価用の 800 文は入っていない
  - 共通の 40 文と同じ長さ（かなで 14〜24 文字、文節 3〜5 個、1文節は 10 かな以下）
  - よく出る文節だけでできた文（どの文節も、学習用の文に 5 回以上出てくる）
  - id は 1000 から（共通の 40 文の id と重ならない。評価のコードは sentences.json にある id だけを使うので、追加の文は評価に混ざらない）

  source ~/venvs/nazori/bin/activate
  cd nazori/webapp && python build_sentence_pool.py     → sentences_pool.json
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "llm" / "data" / "sentences_train.jsonl"
N_POOL, MIN_COUNT, FIRST_ID = 400, 5, 1000


def main():
    sents = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines()]
    cnt = collections.Counter(c["reading"] for s in sents for c in s["chunks"])
    held = json.loads((HERE / "sentences.json").read_text(encoding="utf-8"))
    used = {s["surface"] for k in ("practice", "trials") for s in held[k]}
    ok = []
    for s in sents:
        ch = s["chunks"]
        kana = sum(len(c["reading"]) for c in ch)
        if not (14 <= kana <= 24 and 3 <= len(ch) <= 5) or max(len(c["reading"]) for c in ch) > 10:
            continue
        if s["surface"] in used or min(cnt[c["reading"]] for c in ch) < MIN_COUNT:
            continue
        ok.append(s)
    rng = np.random.default_rng(20261211)
    pick = [ok[int(i)] for i in rng.choice(len(ok), N_POOL, replace=False)]
    pool = [{"id": FIRST_ID + k, "line": s["line"], "surface": s["surface"], "pair_words": s.get("pair_words", []),
             "chunks": [{"surface": c["surface"], "reading": c["reading"], "words": [c["reading"]]} for c in s["chunks"]]}
            for k, s in enumerate(pick)]
    (HERE / "sentences_pool.json").write_text(json.dumps({"pool": pool}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"条件に合う文 {len(ok)} のうち {len(pool)} 文を書き出した: sentences_pool.json")
    for s in pool[:8]:
        print("  ", s["surface"], "｜", " ".join(c["reading"] for c in s["chunks"]))


if __name__ == "__main__":
    main()
