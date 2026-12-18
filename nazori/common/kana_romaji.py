"""かな → ローマ字（IME で打つ綴り）の変換。

style:
  "hepburn" … shi, chi, tsu, fu, ji, sha, cha, ja（ヘボン式に近い一般的な打ち方）
  "kunrei"  … si, ti, tu, hu, zi, sya, tya, zya（短い打ち方）

方針（研究計画 6.1 / 先行研究まとめの指摘に従う）:
  - 公的なローマ字表記ではなく、IME に打ち込む綴りに合わせる（おう = ou、ー = "-"）。
  - 促音「っ」は次の子音字を重ねる（っか = kka、っち = cchi / tti）。
  - 撥音「ん」は、次が母音・y・n・語末のとき "nn"、それ以外は "n"。
  - 長音記号「ー」は "-" キー（日本語ローマ字キーボードでは L の右にある前提）。
"""

from __future__ import annotations

import jaconv

_BASE = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "を": "wo", "ゐ": "wi", "ゑ": "we",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "di", "づ": "du", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ゔ": "vu",
    # 単独で現れた小書き文字
    "ぁ": "xa", "ぃ": "xi", "ぅ": "xu", "ぇ": "xe", "ぉ": "xo",
    "ゃ": "xya", "ゅ": "xyu", "ょ": "xyo", "ゎ": "xwa",
    "ゕ": "xka", "ゖ": "xke",
}

# 訓令式寄りの短い綴りで置き換えるもの
_KUNREI_OVERRIDE = {
    "し": "si", "ち": "ti", "つ": "tu", "ふ": "hu", "じ": "zi",
}

# 拗音（イ段＋ゃゅょ）
_YOON_ROWS = {
    "き": "ky", "ぎ": "gy", "に": "ny", "ひ": "hy", "び": "by",
    "ぴ": "py", "み": "my", "り": "ry", "ぢ": "dy",
}
_YOON_HEP = {"し": "sh", "ち": "ch", "じ": "j"}
_YOON_KUN = {"し": "sy", "ち": "ty", "じ": "zy"}
_SMALL_Y = {"ゃ": "a", "ゅ": "u", "ょ": "o"}

# 小書き母音との組み合わせ（外来語など）
_SMALL_VOWEL_COMBOS = {
    "しぇ": "she", "じぇ": "je", "ちぇ": "che",
    "てぃ": "thi", "でぃ": "dhi", "でゅ": "dhu", "とぅ": "twu", "どぅ": "dwu",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo", "ふゅ": "fyu",
    "うぃ": "wi", "うぇ": "we", "うぉ": "who",
    "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo",
    "つぁ": "tsa", "つぃ": "tsi", "つぇ": "tse", "つぉ": "tso",
    "いぇ": "ye", "くぁ": "kwa", "ぐぁ": "gwa",
}
_SMALL_VOWEL_COMBOS_KUN = {"しぇ": "sye", "じぇ": "zye", "ちぇ": "tye"}

_VOWELS = set("aiueo")


def to_hiragana(text: str) -> str:
    """カタカナをひらがなに（ー はそのまま）。"""
    return jaconv.kata2hira(text).replace("ヵ", "か").replace("ヶ", "け")


def _syllables(hira: str, style: str) -> list[str]:
    """ひらがな列を、っ と ん を記号のまま残した音節ローマ字のリストにする。"""
    out: list[str] = []
    i = 0
    while i < len(hira):
        c = hira[i]
        nxt = hira[i + 1] if i + 1 < len(hira) else ""
        pair = c + nxt
        if c in ("っ", "ん", "ー"):
            out.append(c)
            i += 1
            continue
        if style == "kunrei" and pair in _SMALL_VOWEL_COMBOS_KUN:
            out.append(_SMALL_VOWEL_COMBOS_KUN[pair]); i += 2; continue
        if pair in _SMALL_VOWEL_COMBOS:
            out.append(_SMALL_VOWEL_COMBOS[pair]); i += 2; continue
        if nxt in _SMALL_Y:
            if c in _YOON_ROWS:
                out.append(_YOON_ROWS[c] + _SMALL_Y[nxt]); i += 2; continue
            table = _YOON_KUN if style == "kunrei" else _YOON_HEP
            if c in table:
                out.append(table[c] + _SMALL_Y[nxt]); i += 2; continue
        if style == "kunrei" and c in _KUNREI_OVERRIDE:
            out.append(_KUNREI_OVERRIDE[c]); i += 1; continue
        if c in _BASE:
            out.append(_BASE[c]); i += 1; continue
        raise ValueError(f"未対応の文字: {c!r} in {hira!r}")
    return out


def kana_to_romaji(kana: str, style: str = "hepburn") -> str:
    """かな（ひらがな・カタカナ）を、IME に打ち込むローマ字列に変換する。"""
    hira = to_hiragana(kana)
    syl = _syllables(hira, style)
    res: list[str] = []
    for j, s in enumerate(syl):
        nxt = syl[j + 1] if j + 1 < len(syl) else ""
        if s == "ー":
            res.append("-")
        elif s == "っ":
            if nxt and nxt not in ("っ", "ん", "ー") and nxt[0] not in _VOWELS:
                res.append(nxt[0])          # 次の子音字を重ねる（cchi / tti など）
            else:
                res.append("xtu")           # 単独の っ
        elif s == "ん":
            if (not nxt) or nxt in ("ん", "っ", "ー") or nxt[0] in _VOWELS or nxt[0] in ("y", "n"):
                res.append("nn")
            else:
                res.append("n")
        else:
            res.append(s)
    return "".join(res)


if __name__ == "__main__":
    tests = ["がっこう", "きって", "きて", "しんぶん", "こーひー", "ティッシュ", "ちゃんと",
             "かんい", "かに", "ヴァイオリン", "おばあさん", "おばさん", "ふじさん"]
    for t in tests:
        print(t, kana_to_romaji(t), kana_to_romaji(t, "kunrei"))
