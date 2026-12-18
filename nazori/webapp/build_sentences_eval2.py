"""文章モードの「測るための文」を増やす：2 つ目の共通の文（評価セット 2）を作る（1回だけ実行する）。

  共通の 40 文（sentences.json）だけでは、1 文が 2.5 ポイントにあたり、5 ポイントほどの改良を見分けられない。
  全員が同じ文をなぞる「測るための文」を、もう 100 文用意する（server.py --sets eval2 で出す）。

選び方:
  - llm/data/sentences_test.jsonl（なぞり→文モデルの学習に使っていない 800 文）から選ぶ。
    学習用の文（sentences_train.jsonl、追加の文の候補 sentences_pool.json）とは重ならない。
  - そのうち最後の 100 文は、復号の設定（CTC の重み α、大きい LLM の重み u）を決めるのに使ったので除く。
    （残りの 700 文は、合成のなぞりで測るのに使ってきた。重みの学習と、設定を決めるのには使っていない。
      ただし、合成だけで学習した読み取り部は、この 800 文の文節の合成のなぞりで保存する時点を選んでいる。主のモデルの読み取り部は最後の時点を使うので関係しない）
  - 条件は共通の 40 文と同じ（build_sentences.py の candidates）:
    単語がすべて語彙（上位1万語）にある、かな 14〜24 文字、文節 3〜5 個、1文節は 10 かな以下。
  - 半分は最小対の語（いった・きて など）を含む文、半分は一般の文。よく使う語の文を優先し、同じ内容語ばかりにならないように選ぶ
    （同じ内容語は 100 文のうち 6 回まで、同じ最小対の語は 3 回まで）。
  - 並びは「最小対の語を含む文・一般の文」を交互にする。前から N 文（--sets eval2:N）を取っても半々になる。
  - id は 2000 から（共通の 40 文は 0〜41、学習用の追加の文は 1000 から）。
  - test_index は sentences_test.jsonl の何行目か（0 から）。合成のなぞりで測った結果と、同じ文で比べられる。

  source ~/venvs/nazori/bin/activate
  cd nazori/webapp && python build_sentences_eval2.py     → sentences_eval2.json
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import build_sentences as bs

HERE = Path(__file__).resolve().parent
TEST = HERE.parent / "llm" / "data" / "sentences_test.jsonl"
OUT = HERE / "sentences_eval2.json"
N_PAIR, N_GENERAL, FIRST_ID = 50, 50, 2000
N_TUNE = 100          # sentences_test.jsonl の最後の 100 文は、設定を決めるのに使った（eval_decode.py の n_dev）

# 選んだ文を目で確かめて外したもの（自動で付けた読みや区切りが違う文と、出題に向かない内容の文）
EXCLUDE = {
    "千人もの人がそこにいた": "読み（千人 → せん／ひと）",
    "先週の金曜日からずっといい天気です": "読み（金曜日 → きんようひ）",
    "学生達はバスを待ちながら立っていた": "読み（達 → とおる）",
    "彼らは次の日日本を去る事になっていた": "区切り（日／日本を が 1 つの文節）",
    "机の上にペンが一本もありません": "読み（一本 → いちぽん）",
    "賢治君はテニスの選手です": "読み（君 → きみ）",
    "労働者達はストライキ中です": "読み（達 → とおる、中 → なか）",
    "あなたのおじさんは何歳ですか": "読み（何歳 → なにさい）",
    "トムの望みは一等賞を取ることだった": "読み（一等賞 → いちとうしょう）",
    "ここがその作家が自殺した部屋です": "内容",
    "彼は病気の間すごい勇気を示した": "読みと区切り（間すごい → ますごい）",
    "私はその間ずっとここにいた": "読み（その間 → そのま）",
    "その列車はいつも時刻通りだ": "読み（時刻通り は じこくどおり。区切ると とおり になる）",
}


def pick(pool: list[dict], n: int, used: collections.Counter) -> list[dict]:
    """build_sentences.pick と同じ選び方（よく使う語の文から順に、内容語と最小対の語の重なりを避ける）。上限だけが違う。"""
    out, pair_used = [], collections.Counter()
    for s in sorted(pool, key=lambda s: s["rank"]):
        content = {w for c in s["chunks"] for w in c["words"] if len(w) >= 2 and w not in bs.ATTACH}
        if any(used[w] >= MAX_REUSE for w in content) or any(pair_used[w] >= PAIR_CAP for w in s["pair_words"]):
            continue
        out.append(s)
        used.update(content)
        pair_used.update(s["pair_words"])
        if len(out) == n:
            break
    return out


def main() -> None:
    test = [json.loads(line) for line in TEST.read_text(encoding="utf-8").splitlines()]
    usable = {s["line"]: i for i, s in enumerate(test[: len(test) - N_TUNE])}
    held = json.loads((HERE / "sentences.json").read_text(encoding="utf-8"))
    held_surfaces = {s["surface"] for k in ("practice", "trials") for s in held[k]}
    pool = []
    for s in bs.candidates():
        i = usable.get(s["line"])
        if i is None or s["surface"] in held_surfaces or s["surface"] in EXCLUDE:
            continue
        t = test[i]                                   # 文節の区切りと読みが、評価用の文と同じであることを確かめる
        if s["surface"] != t["surface"] or [c["reading"] for c in s["chunks"]] != [c["reading"] for c in t["chunks"]]:
            continue
        pool.append({**s, "test_index": i})
    print("候補の文:", len(pool), "（うち最小対の語を含む", sum(bool(s["pair_words"]) for s in pool), "）")

    used = collections.Counter()
    pair = pick([s for s in pool if s["pair_words"]], N_PAIR, used)
    general = pick([s for s in pool if not s["pair_words"]], N_GENERAL, used)
    if len(pair) < N_PAIR or len(general) < N_GENERAL:
        raise SystemExit(f"文が足りない（最小対 {len(pair)}、一般 {len(general)}）。MAX_REUSE か PAIR_CAP を増やす")
    trials = [s for ab in zip(pair, general) for s in ab]
    for k, s in enumerate(trials):
        s["id"] = FIRST_ID + k
    OUT.write_text(json.dumps({"trials": trials}, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in trials:
        print(f"  {s['id']} {s['test_index']:3d} {' / '.join(c['surface'] for c in s['chunks'])}  ｜ "
              f"{' / '.join(c['reading'] for c in s['chunks'])}  {s['pair_words'] or ''}")
    n_synth = sum(s["test_index"] < 200 for s in trials)
    print(f"書き出し: {OUT}（{len(trials)} 文。うち合成のなぞりの評価（最初の 200 文）にも入っている文 {n_synth}）")


MAX_REUSE = 6         # 同じ内容語を使ってよい回数（100 文のうち 6 回まで。共通の 40 文の「40 文のうち 2 回まで」とほぼ同じ割合）
PAIR_CAP = 3          # 同じ最小対の語を使ってよい回数（共通の 40 文は 2。候補が少ないので 1 つ緩める）

if __name__ == "__main__":
    main()
