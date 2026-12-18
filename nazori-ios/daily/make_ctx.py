"""前の文つきの学習の文を作る（決め方は nazori/llm/results/ctx/決め方.md）。2026-12-18
  ~/venvs/nazori/bin/python -I -B make_ctx.py      → out/sentences_train_k50.jsonl・_kx.jsonl、words_k50・kx（c50 と同じ）、ctx_dev.json
前の文（"ctx"）は、入力欄でカーソルの前にあるはずのもの 30 文字まで：
  rpc  会話の、同じ人の同じ発言の中の、前の部分（相手の発言は、キーボードからは見えないので使わない）
  zenz 公開の学習データ（zenz-v2.5-dataset の先頭 500 MB）の、同じ文章の前の文
  cut  1 つの文を文節で 2 つに分けた前半（前半を決めてから、続きをなぞる形）。どの文からも作る
k50 = r2 の文 112,501 ＋ kx 112,501。kx = 日常の文（Tatoeba）と、rpc・zenz を 3 分の 1 ずつ。前の文があっても 3 割は消す（なくても読めるように）"""
import glob, json, random, re, shutil, sys, unicodedata
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]; N = ROOT / "nazori"; O = H / "out"
sys.path[:0] = [str(H), str(N / "llm"), str(N / "common")]
from build_chat import split
from build_more import FORMAL, make, words
from mixgap import BAD, J
import make_conv as M                                                         # 似た文を除く near など（読み込むと c50 も作り直すが、種が同じなので同じもの）
r = random.Random(1218); dump = lambda x: json.dumps(x, ensure_ascii=False); last = lambda t: re.sub(r"\s+", "", t)[-30:]
dev400 = {s["surface"] for s in M.dev}; test = {json.loads(l)["surface"] for l in (N / "llm/data/sentences_test.jsonl").open(encoding="utf-8")}
chat = {s["surface"]: s for s in J(H / "chat.jsonl")}; c = Counter(); RPC = {}; ZEN = {}
for p in sorted(glob.glob(str(H / "raw/real-persona-chat/real_persona_chat/dialogues/*.json"))):
    for u in json.loads(Path(p).read_text(encoding="utf-8"))["utterances"]:
        t, at = u["text"], 0
        for s in split(t):
            before = t[: t.find(s[:4], at)] if t.find(s[:4], at) >= 0 else ""; at = max(at, t.find(s[:4], at))
            if s in chat and len(last(before)) >= 4 and s not in RPC: RPC[s] = last(before)
V = Counter()
for l in M.R2: V.update(w[4] for w in (words(json.loads(l)["surface"]) or []))
V = {w for w, n in V.items() if n >= 3}
for n, l in enumerate(open(H / "raw/zenz/first500MB.jsonl", encoding="utf-8", errors="ignore")):
    try: x = json.loads(l)
    except ValueError: continue
    a, b = x["output"], unicodedata.normalize("NFKC", x["input"]).replace("｡", "。"); A, B = re.split("([。！？!?])", a), re.split("([。！？!?])", b)
    if len(A) < 5 or len(A) != len(B): continue
    for i in range(2, len(A) - 1, 2):
        s = A[i].strip().replace("、", "").replace("　", "").replace(" ", ""); before = (x.get("left_context") or "") + "".join(A[:i])
        if not 5 <= len(s) <= 30 or s in ZEN or s in test or s in chat or FORMAL.search(s) or BAD.search(s) or len(last(before)) < 6: continue
        ch = make(s, c, V, B[i])
        if ch: ZEN[s] = {"line": -40_000_000 - len(ZEN), "surface": s, "chunks": ch, "pair_words": [], "ctx": last(before)}
    if len(ZEN) >= 60000: break
print("会話", len(RPC), "zenz", len(ZEN), "（", n + 1, "行）", dict(c))
R = [{**{k: chat[s][k] for k in M.KEEP}, "ctx": t} for s, t in RPC.items() if s not in dev400 and not BAD.search(s) and not M.near(s)]; Z = [z for s, z in ZEN.items() if not M.near(s)]; r.shuffle(R); r.shuffle(Z)


def cut(s):
    """文節で 2 つに分けて、後ろだけをなぞる文にする。"""
    k = r.randrange(1, len(s["chunks"])); ch = s["chunks"][k:]; head = "".join(x["surface"] for x in s["chunks"][:k])
    return {"line": s["line"], "surface": "".join(x["surface"] for x in ch), "chunks": ch, "pair_words": [], "ctx": last(s.get("ctx", "") + ("。" if s.get("ctx") and s["ctx"][-1] not in "。！？!?、" else "") + head)}


kana = lambda ch: sum(len(x["reading"]) for x in ch); ok = lambda s: len(s["chunks"]) >= 3
T = [{k: s[k] for k in M.KEEP} for s in M.tat]; r.shuffle(T); hold = [("会話", s) for s in R[:200]] + [("文章", s) for s in Z[:200]] + [("文の続き", cut(s)) for s in [s for s in T if ok(s)][:200]]
used = {s["surface"] for _, s in hold} | {s["ctx"] + s["surface"] for k, s in hold if k == "文の続き"}; (O / "ctx_dev.json").write_text(json.dumps([{**s, "kind": k} for k, s in hold], ensure_ascii=False), encoding="utf-8")
T, R, Z = ([s for s in L if s["surface"] not in used] for L in (T, R[200:], Z[200:])); n = len(M.R2); third = n // 3; pick = lambda L, m: L[:m] if len(L) >= m else L + r.choices(L, k=m - len(L))
def mixctx(s, p_cut):
    if ok(s) and r.random() < p_cut: s = cut(s)
    if s.get("ctx") and r.random() < .3: s = {**s, "ctx": ""}
    return s
KX = [mixctx(s, .3) for s in pick(T, n - 2 * third) + pick(R, third) + pick(Z, third)]; r.shuffle(KX); K = [mixctx(json.loads(l), .2) for l in M.R2] + KX; r.shuffle(K)
for t, L in (("kx", KX), ("k50", K)): (O / f"sentences_train_{t}.jsonl").write_text("\n".join(map(dump, L)) + "\n", encoding="utf-8"); shutil.copyfile(O / "words_c50.jsonl", O / f"words_{t}.jsonl")
share = lambda L: sum(bool(s.get("ctx")) for s in L) / len(L); print("Tatoeba", len(T), "会話", len(R), "文章", len(Z), f"｜前の文がある割合 kx {share(KX):.0%}、k50 {share(K):.0%}", "評価用", len(hold))
for k, s in r.sample(hold, 8): print("  ", k, "前：", s["ctx"], "→", s["surface"])
