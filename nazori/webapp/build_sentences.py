"""文章モードの出題文を田中コーパスから選び、sentences.json に書き出す（1回だけ実行する）。

選び方:
  - 文の単語がすべて語彙（上位1万語の読み）にある、日本語だけの文（数字・括弧・英字を含まない）
  - かなで 14〜24 文字、文節 3〜5 個、1文節は 10 かな以下
  - 文節 = 自立語の単語 ＋ 後ろに続く助詞・助動詞（田中コーパスの単語区切りをもとに、助詞・助動詞を前に付ける）
  - 半分は最小対の語（きて／きった など。wordlist.PAIRS）を含む文。速くなぞったときも重なる文字で止まるかを見るため
    （目的は画面に出さない）
  - よく使う語の文を優先し、同じ内容語ばかりにならないように選ぶ
出力の line は田中コーパスの行番号。文脈の言語モデルを作るときは、この行を学習から除く。

  source ~/venvs/nazori/bin/activate
  cd nazori/webapp && python build_sentences.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "rq1"))
from build_vocab import JP_RE, TANAKA, reading_of, tagger  # noqa: E402
from kana_romaji import kana_to_romaji  # noqa: E402
from wordlist import _INDEX, PAIRS  # noqa: E402

OUT = HERE / "sentences.json"
N_PAIR, N_GENERAL, N_PRACTICE = 20, 20, 2

# 前の単語に付ける短い語（品詞の判定が単独だと揺れるので、よく出るものは手で決める）
ATTACH = set("""は が を に で と も の へ や か ね よ な わ さ ぞ から まで より には では とは にも でも へは
からは までに だけ しか ばかり など って ても けど けれど ので のに だ です でした だった だろう でしょう
ます ました ません ない なかった たい たかった ている ています じゃ""".split())
FUNC_POS = {"助詞", "助動詞"}
ATTACH_START = ("なければ", "なさい", "ん", "について", "になる", "にな", "でしょう", "ではない")
SURU = {"した", "しない", "する", "して", "します", "しました"}
PREFIX = {"お", "ご"}
PAIR_WORDS = {w for a, b, _ in PAIRS for w in (a, b)}


def is_func(tok: str) -> bool:
    if tok in ATTACH:
        return True
    ms = list(tagger(tok))
    return bool(ms) and all(m.feature.pos1 in FUNC_POS for m in ms)


def chunk(toks: list[str], rs: list[str]) -> list[dict]:
    out: list[dict] = []
    prefix: tuple[str, str] | None = None            # 「お」「ご」は次の語に付ける
    for t, r in zip(toks, rs):
        if prefix:
            t, r, words = prefix[0] + t, prefix[1] + r, [prefix[1], r]
            prefix = None
        else:
            words = [r]
        if t in PREFIX:
            prefix = (t, r)
            continue
        light_verb = t in SURU and out and len(out[-1]["words"]) == 1      # 「失敗 した」→「失敗した」
        if out and (is_func(t) or t.startswith(ATTACH_START) or light_verb):
            out[-1]["surface"] += t
            out[-1]["reading"] += r
            out[-1]["words"] += words
        else:
            out.append({"surface": t, "reading": r, "words": words})
    # 1かなだけの文節（「し」「ね」など）は次の文節に付ける
    i = 0
    while i < len(out):
        if len(out[i]["reading"]) <= 1 and len(out) > 1:
            j = i + 1 if i + 1 < len(out) else i - 1
            a, b = (out[i], out[j]) if j > i else (out[j], out[i])
            merged = {"surface": a["surface"] + b["surface"], "reading": a["reading"] + b["reading"],
                      "words": a["words"] + b["words"]}
            out[min(i, j)] = merged
            del out[max(i, j)]
            i = 0
            continue
        i += 1
    return out


def candidates():
    seen = set()
    for ln, line in enumerate(TANAKA.read_text(encoding="utf-8").splitlines()):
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
        if any(r is None or r not in _INDEX for r in rs):
            continue
        ch = chunk(toks, rs)
        kana = sum(len(c["reading"]) for c in ch)
        if not (14 <= kana <= 24 and 3 <= len(ch) <= 5) or max(len(c["reading"]) for c in ch) > 10:
            continue
        try:
            for c in ch:
                kana_to_romaji(c["reading"])
        except ValueError:
            continue
        seen.add(surface)
        ranks = sorted(_INDEX[r] for r in rs)
        yield {"line": ln, "surface": surface, "en": p[0], "chunks": ch,
               "rank": ranks[-1], "pair_words": sorted(set(rs) & PAIR_WORDS)}


def pick(pool: list[dict], n: int, used: collections.Counter, need_pair: bool, max_reuse: int = 2) -> list[dict]:
    """よく使う語の文から順に、内容語の重なりと最小対の語の重なりを避けて選ぶ。"""
    out, pair_used = [], collections.Counter()
    for s in sorted(pool, key=lambda s: s["rank"]):
        content = {w for c in s["chunks"] for w in c["words"] if len(w) >= 2 and w not in ATTACH}
        if any(used[w] >= max_reuse for w in content):
            continue
        if need_pair and any(pair_used[w] >= 2 for w in s["pair_words"]):
            continue
        out.append(s)
        used.update(content)
        pair_used.update(s["pair_words"])
        if len(out) == n:
            break
    return out


def main() -> None:
    pool = list(candidates())
    print("候補の文:", len(pool), "（うち最小対の語を含む", sum(bool(s["pair_words"]) for s in pool), "）")
    used = collections.Counter()
    practice = pick([s for s in pool if not s["pair_words"]], N_PRACTICE, used, False, max_reuse=1)
    pair = pick([s for s in pool if s["pair_words"]], N_PAIR, used, True)
    general = pick([s for s in pool if not s["pair_words"] and s not in practice], N_GENERAL, used, False)
    for i, s in enumerate(practice + pair + general):
        s["id"] = i
    data = {"practice": practice, "trials": pair + general}
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, lst in (("練習", practice), ("最小対の語を含む", pair), ("一般", general)):
        print(f"--- {name} {len(lst)}文")
        for s in lst:
            print(f"  {s['line']:6d} {' / '.join(c['surface'] for c in s['chunks'])}  ｜ "
                  f"{' / '.join(c['reading'] for c in s['chunks'])}  {s['pair_words'] or ''}")
    print("書き出し:", OUT)


if __name__ == "__main__":
    main()
