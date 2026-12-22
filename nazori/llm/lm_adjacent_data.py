"""学習用の文から、同じ接頭辞で正解と隣接 1 文字の点数を比べる位置を選ぶ。"""
from collections import defaultdict
from dataclasses import dataclass

import jaconv
import numpy as np

from onestroke import load_corpus, synth_form
from feats import featurize
from kana_romaji import kana_to_romaji
from swipe_llm import SEP_OUT, target_ids
from synth_adjacent import pair_pool
from train_adjacent import NEIGHBORS


def difference(a, b):
    if len(a) != len(b):
        return None
    positions = [i for i in range(len(a)) if a[i] != b[i]]
    return positions[0] if len(positions) == 1 else None


@dataclass(frozen=True)
class Target:
    index: int
    positive: int
    negative: int
    direction: str


def contrast_token(tok, ids, gold, other, direction, spelling):
    """誤りはローマ字・かな・トークンの全てで 1 置換。負例を表記部分に入れない。"""
    j = difference(gold, other)
    if j is None or direction[1] not in NEIGHBORS[direction[0]]:
        return None
    a, b = [kana_to_romaji(r, spelling) for r in (gold, other)]
    k = difference(a, b)
    if k is None or a[k]+b[k] != direction:
        return None
    def tokens(text):
        return tok(text, add_special_tokens=False).input_ids
    pos, neg = tokens(gold + SEP_OUT), tokens(other + SEP_OUT)
    i = difference(pos, neg)
    if i is None or ids[:len(pos)] != pos or tok.decode(pos[:i]) != gold[:j]:
        return None
    if tok.decode([pos[i]]) != gold[j] or tok.decode([neg[i]]) != other[j]:
        return None
    return Target(i, pos[i], neg[i], direction)


class Examples:
    def __init__(self, tok):
        self.tok = tok
        self.data = load_corpus("train", "c50e")
        # 文節の両方が学習コーパスに実在するものに限定。負例の文全体を正解にはしない。
        lookup = defaultdict(list)
        for pair, entries in pair_pool(self.data).items():
            for _, a, left, b, right in entries:
                i = difference(left, right)
                if i is None:
                    continue
                for style in ("hepburn", "kunrei"):
                    if kana_to_romaji(left, style) == a and kana_to_romaji(right, style) == b:
                        lookup[left].append((pair, style, i, right[i]))
                        lookup[right].append((pair[::-1], style, i, left[i]))
                        break
        self.pool = defaultdict(list)
        for n, sent in enumerate(self.data.sents):
            offset = 0
            for c in sent["chunks"]:
                for d, style, i, alt in lookup.get(c["reading"], ()):
                    self.pool[d].append((n, style, offset+i, alt))
                offset += len(c["reading"])

    def draw(self, rng, kind):
        for _ in range(200):
            word = kind == "word"
            tag = None
            if kind in ("word", "sentence"):
                rows = self.data.words if word else self.data.sents
                sent = rows[rng.integers(len(rows))]
                style = "hepburn" if rng.random() < .5 else "kunrei"
                ids = target_ids(self.tok, sent)
            else:
                pool = self.pool[kind]
                n, style, j, alt = pool[rng.integers(len(pool))]
                sent = self.data.sents[n]
                gold = jaconv.hira2kata("".join(c["reading"] for c in sent["chunks"]))
                other = gold[:j] + jaconv.hira2kata(alt) + gold[j+1:]
                ids = target_ids(self.tok, sent)
                tag = contrast_token(self.tok, ids, gold, other, kind, style)
                if tag is None:
                    continue
            form = "chunk" if word else rng.choice(["merge", "one", "chunk"], p=[.6, .2, .2])
            layout = "iphone" if rng.random() < .5 else "v1"
            paths, meta = synth_form(sent, rng, form, spelling=style, synth="stitcho", layout=layout)
            if tag and "".join(meta["target_keys"]) != kana_to_romaji(gold, style):
                continue
            feats = [featurize(p) for p in paths]
            if sum(map(len, feats)) <= 512 and len(ids) <= 80:
                return (feats, ids), tag
        raise RuntimeError(f"学習例の抽選に失敗 {kind}")

    def batches(self, seed, steps):
        rng = np.random.default_rng([seed, 801])
        for step in range(steps):
            pair = ("io", "ui", "nm", "mk")[step % 4]
            kinds = ("hg", "gh", pair, pair[::-1], "sentence", "sentence", "word", "word")
            batch, tags = zip(*(self.draw(rng, kind) for kind in kinds))
            yield list(batch), list(tags)
