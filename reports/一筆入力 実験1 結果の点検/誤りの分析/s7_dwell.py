"""7. 合成のなぞりの「重なる文字での止まり」の有無と、重なりの読み落としの関係。

評価用の軌跡を、同じ乱数で作り直す（CPU だけ。学習も復号もしない）。合成器 synth_stroke の写しに「どの重なりで止まった／減速した／何もしなかったか」
を記録する行を足したものを、この処理の中だけで差し替える（プロジェクトのファイルは変えない。乱数の引き方は変えない）。
作り直した軌跡の指紋（fp）が、結果の rows の fp と同じことを確かめてから使う。
"""
import inspect
import os
import sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.dont_write_bytecode = True

import jaconv
import numpy as np

from common import PROJ, align, kana_to_romaji, load_all, load_sents, pct, table

sys.path.insert(0, str(PROJ))
import onestroke as osk  # noqa: E402
import swipe_llm  # noqa: E402
import synth2  # noqa: E402

REC = []
src = inspect.getsource(synth2.synth_stroke)
a = "    pauses: dict[int, float] = {}\n"
b = "            v[win] *= dwell.slow_factor\n"
c = "    # 5. 時刻を積み上げ、止まりを挟む\n"
assert src.count(a) == 1 and src.count(b) == 1 and src.count(c) == 1, "合成器の形が、想定と違う"
src = src.replace(a, a + "    _slow = []\n")
src = src.replace(b, b + "            _slow.append(k)\n")
src = src.replace(c, "    _REC.append({'keys': keys, 'seq': ''.join(seq), 'dbl': list(dbl), 'pause': {k: float(pauses[via[k]]) for k in range(len(dbl)) if dbl[k] and via[k] in pauses},"
                     " 'slow': list(_slow), 'all_pauses': len(pauses)})\n" + c)
src = src.replace("def synth_stroke(", "def synth_stroke_rec(")
ns = dict(synth2.__dict__)
ns["_REC"] = REC
exec(compile(src, "synth_stroke_rec", "exec"), ns)
_inner = ns["synth_stroke_rec"]


def patched(keys, pos, rng, **kw):
    n = len(REC)
    out = _inner(keys, pos, rng, **kw)
    if len(REC) == n:                                   # 1 キーだけのなぞり（途中で return する）
        REC.append({"keys": keys, "seq": keys[:1], "dbl": [len(keys) > 1], "pause": {}, "slow": [], "all_pauses": 0, "single": True})
    return out


osk.synth_stroke = patched
swipe_llm.synth_stroke = patched

D, META = load_all()
sents = load_sents()
idxs = list(range(0, 200)) + list(range(400, 600))
items = osk.make_eval_items(idxs, ["chunk", "one"])
n_chunk_strokes = sum(len(s["chunks"]) for s in sents)
assert len(REC) == n_chunk_strokes + len(idxs), (len(REC), n_chunk_strokes, len(idxs))

# 記録を、文と条件に割り当てる
rec_chunk, rec_one = {}, {}
k = 0
for i, s in enumerate(sents):
    rec_chunk[i] = REC[k:k + len(s["chunks"])]
    k += len(s["chunks"])
for j, i in enumerate(idxs):
    rec_one[i] = REC[n_chunk_strokes + j]

# 指紋の照合
bad = 0
for cond in ("chunk", "one"):
    for it in items[cond]:
        s = "m1" if it["idx"] < 200 else "m2"
        if D["Bboth"][(s, cond)][it["idx"]]["fp"] != it["fp"]:
            bad += 1
print(f"## 軌跡の作り直し：指紋（fp）が結果の rows と違う項目 {bad}／{len(items['chunk']) + len(items['one'])}（0 なら、同じ軌跡）")
for it in items["one"]:
    assert rec_one[it["idx"]]["keys"] == "".join(it["meta"]["target_keys"]), "one の記録の綴りが合わない"
for it in items["chunk"]:
    assert [r["keys"] for r in rec_chunk[it["idx"]]] == it["meta"]["keys"], "chunk の記録の綴りが合わない"


def bounds_keys(i, sp):
    whole = kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"]), sp)
    n = len(sents[i]["chunks"])
    return whole, [len(whole) - len(kana_to_romaji("".join(c["reading"] for c in sents[i]["chunks"][j:]), sp)) for j in range(1, n)]


def run_signals(rec):
    """記録 1 本（なぞり 1 本）→ 綴りの中の「同じキーが続く所」ごとに (綴りの中の位置 j（2 つ目のキーの位置）, 合図の種類, 止まりの長さ, 終点か)。
    同じキーが 3 つ続く所（nnn）は、2 か所として数えるが、合図は 1 つ（縮めたキー 1 つに 1 回）なので、同じ合図を 2 回数える。"""
    keys = rec["keys"]
    out = []
    kidx = 0                                           # 縮めたキーの番号
    for j in range(1, len(keys)):
        if keys[j] == keys[j - 1]:
            kind = "止まる" if kidx in rec["pause"] else "減速" if kidx in rec["slow"] else "何もしない"
            out.append((j, kind, rec["pause"].get(kidx, 0.0), kidx == len(rec["seq"]) - 1))
        else:
            kidx += 1
    return out


def pred_keys(pred_r, sp):
    try:
        return kana_to_romaji(jaconv.kata2hira(pred_r), sp)
    except Exception:
        return None


print("\n## 合成のなぞりの中の、重なる文字（同じキーの連続）での合図の内訳")
rows = []
for s, rng in (("m1", range(0, 200)), ("m2", range(400, 600))):
    c1 = Counter()
    for i in rng:
        for j, kind, d, last in run_signals(rec_one[i]):
            c1[kind] += 1
    c2 = Counter()
    for i in rng:
        for r in rec_chunk[i]:
            for j, kind, d, last in run_signals(r):
                c2[kind + ("（なぞりの終点）" if last else "")] += 1
    rows.append([s, "one", sum(c1.values()), dict(c1)])
    rows.append([s, "chunk", sum(c2.values()), dict(c2)])
print(table(["組", "入力", "連続の数", "内訳"], rows))

KINDS = ["止まる", "減速", "何もしない"]
print("\n## one：合図の種類ごとに、同じキーの連続が保たれた割合（読み取り部の greedy／一体型の予測）")
rows = []
for m in ("A", "B0", "Bllm", "ctlnew", "Bboth"):
    for s in ("m1", "m2"):
        tab = defaultdict(lambda: [0, 0, 0])
        for i, r in D[m][(s, "one")].items():
            whole, bk = bounds_keys(i, r["sp"])
            sig = {j: (kind, d) for j, kind, d, last in run_signals(rec_one[i])}
            st_e = {gi: op for op, gi, pi in align(whole, r["enc"]["greedy"][0]) if op != "I"}
            pk = pred_keys(r["pred_r"], r["sp"])
            st_p = {gi: op for op, gi, pi in align(whole, pk) if op != "I"} if pk is not None else {}
            for j in range(1, len(whole)):
                if whole[j] == whole[j - 1]:
                    kind = sig[j][0]
                    where = "境目をまたぐ" if j in bk else "文節の中"
                    t = tab[(where, kind)]
                    t[0] += 1
                    t[1] += st_e.get(j) == "=" and st_e.get(j - 1) == "="
                    t[2] += st_p.get(j) == "=" and st_p.get(j - 1) == "="
        for where in ("文節の中", "境目をまたぐ"):
            for kind in KINDS:
                t = tab[(where, kind)]
                rows.append([m, s, where, kind, t[0], pct(t[1], t[0]), pct(t[2], t[0])])
print(table(["モデル", "組", "連続の場所", "合図", "連続の数", "読み取り部（greedy）が読めた", "一体型の予測で保たれた"], rows))

print("\n## chunk：合図の種類ごとに、同じキーの連続が保たれた割合（Bboth と A）")
rows = []
for m in ("A", "Bboth"):
    for s in ("m1", "m2"):
        tab = defaultdict(lambda: [0, 0, 0])
        for i, r in D[m][(s, "chunk")].items():
            sp = r["sp"]
            targets = [c[sp] for c in sents[i]["chunks"]]
            whole_joined = "".join(targets)
            pk = pred_keys(r["pred_r"], sp)
            whole, bk = bounds_keys(i, sp)
            st_p = {gi: op for op, gi, pi in align(whole, pk) if op != "I"} if pk is not None else {}
            off = 0
            mism = whole != whole_joined                 # 綴りが食い違う文（文節の終わりの「ん」など）は、一体型の側の位置が合わないので外す
            for t_, g, rec in zip(targets, r["enc"]["greedy"], rec_chunk[i]):
                st_e = {gi: op for op, gi, pi in align(t_, g) if op != "I"}
                for j, kind, d, last in run_signals(rec):
                    key = kind + ("（終点）" if last else "")
                    tt = tab[key]
                    tt[0] += 1
                    tt[1] += st_e.get(j) == "=" and st_e.get(j - 1) == "="
                    if not mism:
                        tab[key + "#p"][0] += 1
                        tab[key + "#p"][2] += st_p.get(off + j) == "=" and st_p.get(off + j - 1) == "="
                off += len(t_)
        for key in ("止まる", "減速", "何もしない", "止まる（終点）", "減速（終点）", "何もしない（終点）"):
            t, tp = tab[key], tab[key + "#p"]
            rows.append([m, s, key, t[0], pct(t[1], t[0]), pct(tp[2], tp[0])])
print(table(["モデル", "組", "合図", "連続の数", "読み取り部（greedy）が読めた", "一体型の予測で保たれた（綴りが食い違う文を除く）"], rows))

# 止まりの長さごと（one、Bboth）
print("\n## one：止まりの長さごとに、連続が保たれた割合（Bboth、m1＋m2、文節の中＋境目）")
tab = defaultdict(lambda: [0, 0, 0])
for s in ("m1", "m2"):
    for i, r in D["Bboth"][(s, "one")].items():
        whole, bk = bounds_keys(i, r["sp"])
        st_e = {gi: op for op, gi, pi in align(whole, r["enc"]["greedy"][0]) if op != "I"}
        pk = pred_keys(r["pred_r"], r["sp"])
        st_p = {gi: op for op, gi, pi in align(whole, pk) if op != "I"} if pk is not None else {}
        for j, kind, d, last in run_signals(rec_one[i]):
            if kind != "止まる":
                continue
            b = "〜0.08 秒" if d <= 0.08 else "0.08〜0.13 秒" if d <= 0.13 else "0.13〜0.2 秒" if d <= 0.2 else "0.2 秒〜"
            t = tab[b]
            t[0] += 1
            t[1] += st_e.get(j) == "=" and st_e.get(j - 1) == "="
            t[2] += st_p.get(j) == "=" and st_p.get(j - 1) == "="
rows = [[b, tab[b][0], pct(tab[b][1], tab[b][0]), pct(tab[b][2], tab[b][0])] for b in ("〜0.08 秒", "0.08〜0.13 秒", "0.13〜0.2 秒", "0.2 秒〜")]
print(table(["止まりの長さ", "連続の数", "読み取り部（greedy）が読めた", "一体型の予測で保たれた"], rows))

# 文ごと：重なりの合図が全部「止まる」の文／合図のない重なりがある文
print("\n## 文ごと：重なりの合図と、one の読みの一致（Bboth）")
rows = []
for s in ("m1", "m2"):
    g = defaultdict(list)
    for i, r in D["Bboth"][(s, "one")].items():
        sig = run_signals(rec_one[i])
        if not sig:
            cls = "重なりがない文"
        elif all(k == "止まる" for _, k, _, _ in sig):
            cls = "重なりが全部「止まる」"
        elif any(k == "何もしない" for _, k, _, _ in sig):
            cls = "合図のない重なりがある"
        else:
            cls = "「減速」の重なりがある（合図なしはない）"
        g[cls].append(i)
    for cls in ("重なりがない文", "重なりが全部「止まる」", "「減速」の重なりがある（合図なしはない）", "合図のない重なりがある"):
        idx = g[cls]
        rows.append([s, cls, len(idx), pct(sum(D["Bboth"][(s, "one")][i]["read"] for i in idx), len(idx)), pct(sum(D["Bboth"][(s, "chunk")][i]["read"] for i in idx), len(idx)),
                     pct(sum(D["A"][(s, "one")][i]["read"] for i in idx), len(idx))])
print(table(["組", "one のなぞりの中の重なり", "文", "Bboth one", "Bboth chunk（同じ文。chunk の合図は別に引かれている）", "A one"], rows))
