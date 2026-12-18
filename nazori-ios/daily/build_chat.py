"""会話文（RealPersonaChat、CC BY-SA 4.0）から、学習用の文を作る。形は nazori/llm/data/sentences_train_r2.jsonl と同じ。
  ~/venvs/nazori/bin/python -I -B build_chat.py      → chat.jsonl（全部）、chat_stats.json
文の条件は nazori/llm/corpus.py と同じ：日本語の文字だけ、文節 1〜6、かな 30 以下、1 文節 12 かな以下、ローマ字にできる。違う所：
  - 読みは、単語を 1 つずつではなく、文全体を見て付ける（UniDic）。読みの直しは FIX と fix_readings.fix_chunk。
  - かな 8 未満の短い返事（「はい」など）と、同じ文の 2 回目以降は入れない。伏せ字（＊＊、<BB>）のある文は入らない。
  - 評価に使う文（取り置き・これまでの収集・新しい 100 文）と同じ文は入れない。nazori/ は読むだけ。"""
import glob, json, re, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; N = ROOT / "nazori"
sys.path[:0] = [str(N / "llm"), str(N / "common")]
import fugashi, unidic_lite
from fix_readings import fix_chunk
from kana_romaji import kana_to_romaji
tagger = fugashi.Tagger(f"-d {unidic_lite.DICDIR} -r /dev/null")
JP = re.compile(r"^[ぁ-ゖァ-ヺー一-龯々〆ヵヶ]+$"); KANA = re.compile(r"^[ぁ-ゖァ-ヺー]+$")
hira = lambda s: "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)
# 表記 → 読み（単語ひとつ分）。話し言葉で普通の読みにそろえる
FIX = {"私": "わたし", "日本": "にほん", "明日": "あした", "昨日": "きのう", "今日": "きょう", "他": "ほか", "家": "いえ", "良い": "いい", "今年": "ことし", "昨年": "さくねん", "一昨日": "おととい"}
# (表記, 辞書が付けた読み) → 正しい読み。よく出る語の読みの一覧（tokstat.py）を目で見て決めた
FIX2 = {("何時", "いつ"): "なんじ", ("何時", "なんどき"): "なんじ", ("何時頃", "いつごろ"): "なんじごろ", ("何時ごろ", "いつごろ"): "なんじごろ", ("弾け", "はじけ"): "ひけ", ("時々", "じじ"): "ときどき", ("来る", "きたる"): "くる", ("階", "きざはし"): "かい", ("来れ", "くれ"): "これ", ("叔母", "しゅくぼ"): "おば", ("正しく", "まさしく"): "ただしく", ("漁り", "すなどり"): "あさり",
        ("蛙", "かわず"): "かえる", ("瞬い", "しばたたい"): "またたい", ("愛", "まな"): "あい", ("抱い", "いだい"): "だい", ("恋っ", "こっ"): "こいっ", ("上手", "うま"): "じょうず", ("出せ", "いだせ"): "だせ", ("下手", "げしゅ"): "へた", ("一日", "ついたち"): "いちにち", ("餃子", "ぎょーざ"): "ぎょうざ", ("鶏肉", "けいにく"): "とりにく", ("柴犬", "しばけん"): "しばいぬ",
        ("上手", "かみて"): "じょうず", ("下手", "しもて"): "へた", ("沢山", "さわやま"): "たくさん", ("一生", "かずおき"): "いっしょう", ("堪能", "かんのう"): "たんのう", ("喘息", "ずだ"): "ぜんそく", ("真逆", "まさか"): "まぎゃく",
        ("丸い", "まりい"): "まるい", ("割る", "われる"): "わる", ("分厚い", "ぶあちい"): "ぶあつい", ("白玉", "はくぎょく"): "しらたま", ("従兄弟", "じゅうけいてい"): "いとこ", ("生魚", "なまうお"): "なまざかな", ("生魚", "せいぎょ"): "なまざかな",
        ("空く", "むなしく"): "あく", ("飲茶", "いんさ"): "やむちゃ", ("白髪", "はくはつ"): "しらが", ("剥い", "はい"): "むい", ("地味", "ちみ"): "じみ", ("万", "よろず"): "まん", ("南国", "なんこく"): "なんごく", ("黄色", "おうしょく"): "きいろ",
        ("難し", "がたし"): "むずかし", ("見し", "みなし"): "みし", ("多", "さわ"): "おお", ("梅", "ばい"): "うめ", ("城", "じょう"): "しろ", ("石", "こく"): "せき", ("卵", "らん"): "たまご", ("重", "え"): "じゅう", ("日間", "かかん"): "にちかん",
        ("高原", "たかはら"): "こうげん", ("激し", "げきし"): "はげし", ("東野", "とうの"): "ひがしの", ("様様", "さまさま"): "さまざま", ("上品", "じょうぼん"): "じょうひん", ("古", "いにしえ"): "ふる", ("正義", "まさよし"): "せいぎ"}
# 読みを決められない語・まちがえやすい語のある文は、文ごと外す
DROP = re.compile("辛|止め|紅(?!葉|茶|しょうが|白)|大分|鶏(?!肉)|何時[もかの]|何気|他人事|身体[的能検]|米米|一昨|[ぁ-ゖ]ー|東野|甘味|真逆|旨味|市場|生物|[一二三四五六七八九十百千万](?!番|度|人|回|日|年|緒|つ|瞬|生|応|気|時期|切|部|般|致|体|定|種|旦|時間|時的|週間|口|歩|本|匹|杯|個|件|軒|通り|品|見|食|枚|泊|押|息|安心|苦労|方|目|番目|夜|覧|言|発|階|月|択|択|旗|線|転|新|面|足先|直線|石|員|丁|所懸命|生懸命|連の|家|流|級|等|位|周|国|重|角|季|葉|十|百|千|万|円)")
HOJO = set("居る 有る 置く 来る 行く 仕舞う 見る 貰う 呉れる 下さる 頂く 欲しい 上げる 遣る ちゃう 無い 良い 為さる 致す 御座る 参る".split())   # 「て」のあとに付く語


def words(s):
    """[(表記, 読み, 品詞1, 品詞2, 語彙素)]。読めない語があれば None。"""
    out = []
    for m in tagger(s):
        f = m.feature; k = (FIX.get(m.surface) if f.pos1 in ("名詞", "代名詞", "形容詞") else None) or (hira(m.surface) if KANA.match(m.surface) else (hira(f.kana) if f.kana and f.kana != "*" else None))
        if not k or not KANA.match(k): return None
        k = FIX2.get((m.surface, k), k)
        out.append((m.surface, k, f.pos1, f.pos2 or "", (f.lemma or m.surface).split("-")[0]))
    for i, w in enumerate(out):                                               # 前後で読みが変わる語
        a = out[i - 1][0] if i else ""; z = out[i + 1][0] if i + 1 < len(out) else ""; k = w[1]
        if w[0] == "何": k = "なに" if z in ("を", "が", "も", "か", "に", "より", "は", "から", "色", "味", "系", "しろ", "せ", "やっ", "し", "食べ", "見", "飲み", "作り", "買い") or (not z) or z.startswith("か") else "なん"
        elif a == "何": k = {"分": "ぷん", "本": "ぼん", "杯": "ばい", "匹": "びき", "泊": "ぱく", "歩": "ぽ", "千": "ぜん", "百": "びゃく", "品": "ぴん", "時": "じ", "歳": "さい", "日": "にち", "月": "がつ"}.get(w[0], k)
        elif w[0] == "分" and a in ("数", "十"): k = "ぷん" if a == "十" else "ふん"
        elif w[0] == "行っ": k = "おこなっ" if a == "を" and k == "おこなっ" else "いっ"
        elif w[0] == "身体": k = "からだ"
        elif w[0] == "本" and a in tuple("一二三四五六七八九十数") and w[2] != "動詞": k = "ぼん" if a == "三" else "ぽん" if a in ("一", "六", "八", "十") else "ほん"
        elif w[0] == "中" and a == "世界": k = "じゅう"
        elif w[0] == "世" and z in ("に", "の", "を", "が", "は"): k = "よ"
        elif w[0] == "米" and z in ("を", "が", "は", "の", "も") and not re.match("[一-龯ァ-ヺ]", a[-1:]): k = "こめ"
        elif w[0] == "油" and z in ("を", "が", "は", "の", "で"): k = "あぶら"
        elif w[0] == "頭数": k = "あたまかず"
        elif w[0] == "家" and a == "お" and k == "いえ": k = "うち"
        elif w[0] == "日" and (a == "誕生" or a.endswith("曜")): k = "び"
        elif w[0].startswith("深") and k.startswith("ふか") and a and w[2] == "形容詞" and out[i - 1][2] == "名詞": k = "ぶか" + k[2:]
        elif w[0] in ("空か", "空く") and k.startswith("あ") and any(q[0] in ("お腹", "腹", "小腹", "おなか") for q in out[:i]): k = "す" + k[1:]
        elif w[0] in ("空い", "空く", "空き") and (a in ("お腹", "腹", "小腹", "おなか") or (i > 1 and out[i - 2][0] in ("お腹", "腹", "小腹", "おなか"))): k = "す" + k[1:]
        elif w[0] == "話" and k == "はなし" and a in ("一", "二", "三", "数"): k = "わ"
        elif w[0] == "日" and a == "四": k = "か"; out[i - 1] = (a, "よっ") + out[i - 1][2:]
        elif w[0] in ("袋", "皿", "切れ", "束", "粒") and a == "一": out[i - 1] = (a, "ひと") + out[i - 1][2:]
        elif w[0] == "羽" and k == "わ" and a in ("一", "二"): out[i - 1] = (a, {"一": "いち", "二": "に"}[a]) + out[i - 1][2:]
        elif w[0] == "つ" and a == "八": out[i - 1] = (a, "やっ") + out[i - 1][2:]
        elif w[0] == "時" and a == "一" and k == "じき": out[i - 1] = (a, "いち") + out[i - 1][2:]
        if k != w[1]: out[i] = (w[0], k) + w[2:]
    return out


def chunks(ws):
    """文節に分ける：自立語で始まり、助詞・助動詞・接尾辞・「て」のあとの補助の動詞・「する」を前に付ける。名詞どうしも 1 つにする（12 かなまで）。"""
    out = []
    for i, (t, k, p1, p2, lem) in enumerate(ws):
        pr = ws[i - 1] if i else None
        att = False
        if pr:
            if p1 in ("助詞", "助動詞", "接尾辞") or (p1 == "形状詞" and p2 == "助動詞語幹"): att = True
            elif pr[2] == "接頭辞": att = True
            elif p1 in ("動詞", "形容詞") and lem in HOJO and (pr[0] in ("て", "で", "ちゃっ", "じゃ", "く", "に") and pr[2] in ("助詞", "助動詞") and pr[0] != "に" or pr[2] == "助動詞" and pr[0] in ("なく", "で")): att = True
            elif lem == "為る" and pr[2] == "名詞" and p1 == "動詞": att = True
            elif p1 == "名詞" and pr[2] == "名詞" and p2 == "普通名詞" and pr[3] in ("普通名詞", "数詞", "固有名詞") and len(out[-1]["reading"]) + len(k) <= 8 and lem not in ("事", "物", "時", "所", "為", "方", "訳", "筈", "頃"): att = True
            elif p1 == "名詞" and pr[2] == "名詞" and p2 == "数詞" and pr[3] == "数詞": att = True
        if att: out[-1]["surface"] += t; out[-1]["reading"] += k
        else: out.append({"surface": t, "reading": k})
    i = 0                                                                     # 1 かなだけの文節は隣に付ける（build_sentences.chunk と同じ）
    while i < len(out) and len(out) > 1:
        if len(out[i]["reading"]) <= 1:
            j = i + 1 if i + 1 < len(out) else i - 1; a, b = sorted((i, j))
            out[a] = {q: out[a][q] + out[b][q] for q in ("surface", "reading")}; del out[b]; i = 0
        else: i += 1
    return out


def split(u):
    u = re.sub(r"[（(][^）)]{0,12}[）)]", "", u); u = u.replace("､", "、").replace("　", " ")
    for s in re.split(r"[。｡．！？!?\n…‥♪☆★〜～・:： ]+", u):
        s = re.sub(r"(笑+|[wｗ]+|爆)$", "", s.strip("、,， 　")).replace("、", "").replace(",", "")
        if s: yield s


def main():
    web = N / "webapp"; J = lambda p: json.loads(p.read_text(encoding="utf-8")); held = {s["surface"] for s in J(ROOT / "nazori-ios/compare/new_sentences.json")["trials"]}
    for p in web.glob("sentences*.json"):
        for v in J(p).values():
            if isinstance(v, list): held |= {s["surface"] for s in v if isinstance(s, dict) and "surface" in s}
    held |= {json.loads(l)["surface"] for l in (N / "llm/data/sentences_test.jsonl").open(encoding="utf-8")}
    c = Counter(); seen = set(); why = Counter(); n = 0; dropped = []
    with open(HERE / "chat.jsonl", "w", encoding="utf-8") as f:
        for path in sorted(glob.glob(str(HERE / "raw/real-persona-chat/real_persona_chat/dialogues/*.json"))):
            for u in J(Path(path))["utterances"]:
                for s in split(u["text"]):
                    c["文"] += 1
                    if s in seen: c["同じ文"] += 1; continue
                    seen.add(s)
                    if not JP.match(s): c["日本語の文字だけでない"] += 1; continue
                    if len(s) > 40: c["長い"] += 1; continue
                    if DROP.search(s): c["読みを決められない語"] += 1; dropped.append(s); continue
                    if s in held: c["評価の文と同じ"] += 1; continue
                    ws = words(s)
                    if not ws: c["読めない語"] += 1; continue
                    ch = chunks(ws); prev = ""
                    for x in ch:
                        x["reading"], w = fix_chunk(x["surface"], x["reading"], prev, s)[:2]; prev += x["surface"]
                        for q in w: why[q] += 1
                    kana = sum(len(x["reading"]) for x in ch)
                    if kana < 8: c["短い"] += 1; continue
                    if len(ch) > 6 or kana > 30 or max(len(x["reading"]) for x in ch) > 12: c["長い"] += 1; continue
                    try:
                        for x in ch: x["hepburn"], x["kunrei"] = kana_to_romaji(x["reading"]), kana_to_romaji(x["reading"], "kunrei")
                    except ValueError: c["ローマ字にできない"] += 1; continue
                    f.write(json.dumps({"line": -10_000_000 - n, "src": "rpc", "surface": s, "chunks": ch, "pair_words": []}, ensure_ascii=False) + "\n"); n += 1
    c["使える文"] = n; print(dict(c)); print(why.most_common(25))
    (HERE / "chat_dropped.txt").write_text("\n".join(dropped), encoding="utf-8")
    (HERE / "chat_stats.json").write_text(json.dumps({"counts": c, "fix": dict(why.most_common())}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__": main()
