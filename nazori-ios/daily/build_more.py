"""Tatoeba と zenz の学習データの先頭 500 MB から、頼みごと・誘い・連絡・予定などの、ふだんの文を選ぶ。形と条件は build_chat.py と同じ。
  ~/venvs/nazori/bin/python -I -B build_more.py      → tatoeba.jsonl、zenz.jsonl（kind＝ask 頼みごと・誘い・たずねる／talk くだけた終わり方／plan 時や予定の言葉）、more_stats.json
  - zenz は文の切れ端が多いので、前も後ろも「。！？」で区切られた文と、「」の中の文だけ。元の読み（input）と、こちらの読みが同じ文だけを残す。
  - 選び方は、終わり方と時の言葉だけ（新しい 100 文の中身は使わない）。専門の語が多い文を避けるため、中身の語が全部、会話文か今の学習の文に 5 回以上出る文に限る。"""
import json, re, sys, unicodedata
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import build_chat as b
from build_chat import DROP, JP, N, ROOT, chunks, fix_chunk, hira, kana_to_romaji, words
ASK = re.compile(r"((て|で)(ね|よ|くれ|くれる|くれない|くれますか|くれませんか|くださいね?|下さいね?|くださいますか|もらえる|もらえますか|もらえませんか|いただけますか|いただけませんか|ほしい|ほしいな|ほしいんだけど|おいて|おいてね|ちょうだい|みて|みてね|みない|きて|きてね|いって|て)|(っ|い|し|け|べ|え|せ|れ|め|ね|き|り|み|び)て|お願い(します|いたします|できますか|ね)|ませんか|ましょう(か|ね|よ)?|(よ|こ|と|ろ|も|そ|お|ぼ)う(か|ね|よ|ぜ)?|てもいい(ですか|かな)?|ますか|でしたっけ|だっけ)$")
TALK = re.compile(r"(だよ|だね|よね|るよ|るね|たよ|たね|いよ|いね|かな|かも|けど|だって|じゃん|んだ|のに|ちゃった|てる|てた|ない(の)?|ですよ|ですね|ますね|ますよ|ましたよ|ました|です|ます)$")
PLAN = re.compile(r"明日|あした|昨日|きのう|今日|今夜|今晩|今朝|今週|来週|先週|週末|来月|さっき|あとで|後で|帰り|途中|までに|[一二三四五六七八九十]時|曜日|もうすぐ|そろそろ|間に合|待ち合わせ|約束|予定|買い物|夕飯|晩ご飯|お昼")
FORMAL = re.compile(r"である|おり(ます)?$|致し|弊社|当社|当店|当サイト|御社|株式|下記|上記|商品|ブログ|記事|サイト|ページ|クリック|お客様|掲載|詳細|情報|提供|実施|対象|において|により|における|に関|について|これら|及び|または|さらに|なお|という")


def held():
    H = {s["surface"] for s in json.loads((ROOT / "nazori-ios/compare/new_sentences.json").read_text(encoding="utf-8"))["trials"]}
    for p in (N / "webapp").glob("sentences*.json"):
        for v in json.loads(p.read_text(encoding="utf-8")).values():
            if isinstance(v, list): H |= {s["surface"] for s in v if isinstance(s, dict) and "surface" in s}
    return H | {json.loads(l)["surface"] for l in (N / "llm/data/sentences_test.jsonl").open(encoding="utf-8")}


def make(s, c, vocab=None, want=None):
    """表記 s から学習の 1 文を作る。使えなければ理由を数えて None。want は元から付いている読み（ひらがな）。"""
    if not JP.match(s): c["日本語の文字だけでない"] += 1; return None
    if not 5 <= len(s) <= 30: c["長さ"] += 1; return None
    if DROP.search(s): c["読みを決められない語"] += 1; return None
    ws = words(s)
    if not ws: c["読めない語"] += 1; return None
    if vocab is not None and any(w[4] not in vocab for w in ws if w[2] not in ("助詞", "助動詞")): c["めずらしい語"] += 1; return None
    if want is not None:                                                      # 元の読みと、こちらの読み（規則を当てる前と後のどちらか）が同じか
        if norm("".join(w[1] for w in ws)) != norm(want): c["読みが元と違う"] += 1; return None
    ch = chunks(ws); prev = ""
    for x in ch: x["reading"] = fix_chunk(x["surface"], x["reading"], prev, s)[0]; prev += x["surface"]
    k = sum(len(x["reading"]) for x in ch)
    if k < 8 or k > 30 or len(ch) > 6 or max(len(x["reading"]) for x in ch) > 12: c["長さ"] += 1; return None
    try:
        for x in ch: x["hepburn"], x["kunrei"] = kana_to_romaji(x["reading"]), kana_to_romaji(x["reading"], "kunrei")
    except ValueError: c["ローマ字にできない"] += 1; return None
    return ch


norm = lambda r: re.sub("[、。！？!?「」『』 　]", "", hira(unicodedata.normalize("NFKC", r))).replace("づ", "ず").replace("ぢ", "じ")
kind = lambda s: "ask" if ASK.search(s) else "plan" if PLAN.search(s) else "talk" if TALK.search(s) else ""


def main():
    H = held(); T = {json.loads(l)["surface"] for l in (N / "llm/data/sentences_train_r2.jsonl").open(encoding="utf-8")}; CH = {json.loads(l)["surface"] for l in (HERE / "chat.jsonl").open(encoding="utf-8")}
    V = Counter()
    for s in list(T) + list(CH): V.update(w[4] for w in (words(s) or []))
    V = {w for w, n in V.items() if n >= 5}; st = {"語の種類": len(V)}; seen = set(T | CH)
    def put(f, s, ch, src, k, n): f.write(json.dumps({"line": n, "src": src, "kind": k, "surface": s, "chunks": ch, "pair_words": []}, ensure_ascii=False) + "\n")
    c = Counter(); n = 0
    with open(HERE / "tatoeba.jsonl", "w", encoding="utf-8") as f:
        for l in open(HERE / "raw/tatoeba/jpn_sentences.tsv", encoding="utf-8"):
            P = [x for x in re.split(r"[。．！？!?…「」『』\n]+", l.rstrip("\n").split("\t")[2]) if x.strip()]
            c["文"] += 1
            if len(P) != 1: c["2 文以上"] += 1; continue
            s = P[0].replace("、", "").replace(" ", "").strip()
            if s in seen: c["今の学習か会話にある"] += 1; continue
            seen.add(s)
            if s in H: c["評価の文と同じ"] += 1; continue
            ch = make(s, c)
            if ch: put(f, s, ch, "tatoeba", kind(s), -20_000_000 - n); n += 1; c["使える文"] += 1; c["種類 " + (kind(s) or "その他")] += 1
    st["tatoeba"] = dict(c); print("tatoeba", dict(c), flush=True)
    c = Counter(); n = 0; Q = re.compile("「([^「」]{6,32})」")
    with open(HERE / "zenz.jsonl", "w", encoding="utf-8") as f:
        for l in open(HERE / "raw/zenz/first500MB.jsonl", encoding="utf-8", errors="ignore"):
            try: r = json.loads(l)
            except ValueError: continue
            c["件"] += 1; a, b_ = r["output"], r["input"]; A, B = re.split("([。！？!?])", a), re.split("([。！？!?])", unicodedata.normalize("NFKC", b_).replace("｡", "。"))
            if len(A) != len(re.split("([。！？!?])", unicodedata.normalize("NFKC", a))) or len(A) != len(B): c["区切りが合わない"] += 1; A = B = []
            X = [(A[i].strip(), B[i]) for i in range(2, len(A) - 1, 2)]       # 最初（前が切れている）と最後（後ろが切れている）は使わない
            qa, qb = Q.findall(a), Q.findall(b_)
            if len(qa) == len(qb): X += list(zip(qa, qb))
            for s, rd in X:
                s = s.rstrip("。！？!?").replace("、", "").replace("　", "").replace(" ", "")
                if not s or len(s) > 30: continue
                c["前後のそろった文"] += 1; k = kind(s)
                if not k: c["種類に合わない"] += 1; continue
                if FORMAL.search(s): c["かたい・宣伝の言い方"] += 1; continue
                if s in seen: c["同じ文"] += 1; continue
                seen.add(s)
                if s in H: c["評価の文と同じ"] += 1; continue
                ch = make(s, c, V, rd)
                if ch: put(f, s, ch, "zenz", k, -30_000_000 - n); n += 1; c["使える文"] += 1; c["種類 " + k] += 1
    st["zenz"] = dict(c); print("zenz", dict(c)); (HERE / "more_stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__": main()
