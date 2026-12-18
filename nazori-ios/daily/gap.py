"""学習の文を替えたとき、日常の文・文集の文がどれだけ予測しやすくなるか（文字 4-gram、1 文字の驚き bit。小さいほど近い）。モデルの学習はしない。
  ~/venvs/nazori/bin/python -I -B gap.py [足す文の jsonl …]"""
import json, math, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent; R = H.parents[1]
load = lambda p: [json.loads(l)["surface"] for l in open(p, encoding="utf-8")]


class LM:
    def __init__(s, L, n=4):
        s.n, s.C, s.H, s.T = n, [Counter() for _ in range(n + 1)], [Counter() for _ in range(n + 1)], [Counter() for _ in range(n + 1)]
        for x in L:
            x = "^" * (n - 1) + x + "$"
            for i in range(n - 1, len(x)):
                for k in range(1, n + 1):
                    h = x[i - k + 1:i]; g = h + x[i]
                    if g not in s.C[k]: s.H[k][h] += 1
                    s.C[k][g] += 1; s.T[k][h] += 1

    def p(s, h, c, k=None):
        k = s.n if k is None else k
        if k == 0: return 1 / 6000
        hh = h[len(h) - k + 1:] if k > 1 else ""; t = s.T[k][hh]
        if not t: return s.p(h, c, k - 1)
        return max(s.C[k][hh + c] - .75, 0) / t + .75 * s.H[k][hh] / t * s.p(h, c, k - 1)

    def bits(s, x):
        y = "^" * (s.n - 1) + x + "$"; return [-math.log2(s.p(y[:i], y[i])) for i in range(s.n - 1, len(y))]


def main():
    T = load(R / "nazori/llm/data/sentences_train_r2.jsonl"); C = load(H / "chat.jsonl"); rng = random.Random(0); rng.shuffle(T); rng.shuffle(C)
    N = json.load(open(R / "nazori-ios/compare/new_sentences.json", encoding="utf-8"))["trials"]
    S = {k: [s["surface"] for s in N if s["set"] == k] for k in ("cor", "day")}
    h = 56000; conds = {"今の学習の文 11.2 万": T[:2 * h], "会話だけ 11.2 万": C[:2 * h], "半分ずつ 合わせて 11.2 万": T[:h] + C[:h], "今の文 11.2 万＋会話 11.2 万": T + C[:len(T)], "今の文 11.2 万＋会話 全部": T + C}
    for a in sys.argv[1:]:
        E = load(a); rng.shuffle(E); q = len(T) // 2; conds[f"今の文 11.2 万＋会話 {q}＋{Path(a).stem} {min(q, len(E))}"] = T + C[:q] + E[:q]; conds[f"{Path(a).stem} だけ 11.2 万"] = E[:2 * h]
    base = None
    for n, L in conds.items():
        m = LM(L); b = {k: [m.bits(x) for x in v] for k, v in S.items()}; r = {k: sum(map(sum, v)) / sum(map(len, v)) for k, v in b.items()}
        d = [sum(x) / len(x) for x in b["day"]]; base = base or d
        print(f"{n}｜文集 {r['cor']:.2f}｜日常 {r['day']:.2f}｜日常で近くなった文 {sum(x < y for x, y in zip(d, base))}/50", flush=True)
    P = {"彼・彼女・私・あなたを含む": "彼|彼女|私|あなた", "よ・ね・けど・かな・かも などで終わる": "(よ|ね|かな|けど|から|って|っけ|かも|の|な)$", "です・ます・ません・ください で終わる": "(です|ます|ました|でした|ください|ません|ますか|ですか|ませんか|でしょうか)$",
         "〜て・てね・ておいて・てほしい で終わる（頼み）": "(て|てね|てよ|ておいて|てきて|てほしい|ちょうだい|てください|お願いします|もらえますか|もらえませんか)$", "仕事・連絡・予定の語": "確認|資料|会議|予約|連絡|送|バイト|電車|スマホ|アプリ|駅|明日|今夜|昨日|週末|来週|写真|充電"}
    for k, p in P.items(): print(f"{k}: 今の学習 {sum(bool(re.search(p, x)) for x in T) / len(T):.1%}／会話 {sum(bool(re.search(p, x)) for x in C) / len(C):.1%}／日常 50 文 {sum(bool(re.search(p, x)) for x in S['day']) / 50:.0%}")


if __name__ == "__main__": main()
