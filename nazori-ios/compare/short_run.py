"""短い言葉での比較（決め方は 設計_短い言葉.md）。線は 1 本ずつ、前の文なしで読ませる。
  python short_run.py list｜ios｜judge      ios は DEVICE・LINESEND が要る。線の座標は一時フォルダにだけ置き、終わったら消す。"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "nazori/llm"), str(HERE.parents[1] / "nazori/common")]
import data
R = HERE / "results"; LIMIT = 12


def load() -> list[dict]:
    out = []
    kana = {(r["set"], r["id"], int(r["line"])): r["kana"] for r in csv.DictReader(open(data.NAZORI / "llm/results/collect/check_2026-12-15/lines.csv", encoding="utf-8"))}
    for s, name in (("m1", "pool"), ("m2", "eval2")):                       # 続けてなぞった文の、線 1 本ずつ（iPhone の配置で集めた線）
        for it in data.load([s]):
            sid = it["id"].split(":")[-1]
            for k, x in enumerate(x for x in it["strokes"] if len(x) > 2):
                g = kana.get((name, sid, k + 1)) or kana.get((name, f"{name}:{sid}", k + 1))
                if g: out.append({"id": f"{s}:{sid}:{k + 1}", "set": "line", "reading": g, "surface": "", "layout": it["layout"], "strokes": data._join([x], [])})
    from eval_encoder import load_sentence_chunks
    for k, r in enumerate(load_sentence_chunks()): out.append({"id": f"chunk:{k}", "set": "chunk", "reading": r["reading"], "surface": r.get("surface", ""), "layout": "qwerty-v1", "strokes": data._join([r["points"]], [])})
    return [i for i in out if len(i["reading"]) <= LIMIT]


if __name__ == "__main__":
    L = load(); w = sys.argv[1]
    if w == "list":
        for s in ("line", "chunk"): g = [i for i in L if i["set"] == s]; print(s, len(g), "かな", sorted(len(i["reading"]) for i in g)[len(g) // 2], [(i["reading"], i["surface"]) for i in g[:8]])
    elif w == "ios":
        import random, ios
        random.Random(0).shuffle(L); good = ios.collect([{"id": i["id"], "strokes": data.for_ios(i), "expand": True} for i in L], R / "short_ios.jsonl"); print("有効", len(good), "/", len(L))
    elif w == "ours":
        (HERE.parent / "onphone/work/short_all.json").write_text(json.dumps([{"id": i["id"], "reading": i["reading"], "strokes": [s.tolist() for s in data.for_ours(i)], "frames": [0], "feat_sum": [], "feat0": [], "lp0": [], "prefix_len": 0, "prefix": [], "cands": [["", "", 0, 0]]} for i in L], ensure_ascii=False))
    elif w == "judge":
        import score
        ios_, ours = score.load(R / "short_ios.jsonl"), {r["id"]: r for r in json.load(open(R / "short_ours.json"))}; rs = []
        def read(text, g): k = score.kata(text); return k == g or score.mixed_ok(text, g)
        for i in L:
            if i["id"] not in ios_: continue
            a, b, g = ios_[i["id"]], ours[i["id"]]["cands"], score.kata(i["reading"]); ac = list(dict.fromkeys(a["more"] or a["cands"]))[:3]; s = score.norm(i["surface"]) if i["surface"] else None
            ok, our = read(a["text"], g), bool(b) and score.kata(b[0][0]) == g
            rs.append({"id": i["id"], "set": i["set"], "n": len(g), "gold": g, "ios_text": a["text"], "ios_cands": ac, "ours_cands": b[:3], "ios_read": ok, "ours_read": our, "ios_edit": 0 if ok else score.edit(score.kata(a["text"]), g), "ours_edit": score.edit(score.kata(b[0][0]) if b else "", g),
                       "ios_top3": ok or any(read(x, g) for x in ac), "ours_top3": any(score.kata(x[0]) == g for x in b[:3]), "ios_s1": s is not None and bool(ac) and score.norm(ac[0]) == s, "ours_s1": s is not None and bool(b) and score.norm(b[0][1]) == s})
        def show(n, g):
            if not g: return None
            def two(k): p, q = sum(r["ours_" + k] and not r["ios_" + k] for r in g), sum(r["ios_" + k] and not r["ours_" + k] for r in g); return f"iOS {sum(r['ios_' + k] for r in g)}・自作 {sum(r['ours_' + k] for r in g)}（+{p}／−{q}、p={score.mcnemar(p, q):.4f}）"
            N = sum(r["n"] for r in g); print(f"{n}（{len(g)}）｜読み {two('read')}｜3 位まで {two('top3')}｜文字の誤り iOS {sum(r['ios_edit'] for r in g) / N:.1%}・自作 {sum(r['ours_edit'] for r in g) / N:.1%}" + (f"｜表記まで {two('s1')}" if g[0]["set"] == "chunk" and len({r['set'] for r in g}) == 1 else "")); return sum(r["ours_read"] for r in g) - sum(r["ios_read"] for r in g)
        d = show("全部", rs); x, y = (show(s, [r for r in rs if r["set"] == s]) for s in ("line", "chunk")); p, q = sum(r["ours_read"] and not r["ios_read"] for r in rs), sum(r["ios_read"] and not r["ours_read"] for r in rs)
        for a, b in ((1, 3), (4, 5), (6, 12)): show(f"かな {a}〜{b}", [r for r in rs if a <= r["n"] <= b])
        v = "この数では分からない" if score.mcnemar(p, q) >= .05 or x * y <= 0 else "自作が上" if d > 0 else "iOS が上"; print("判定：", v)
        (R / "short_score.json").write_text(json.dumps({"verdict": v, "rows": rs}, ensure_ascii=False, indent=1))
