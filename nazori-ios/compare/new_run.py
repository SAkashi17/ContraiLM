"""新しい 100 文での確かめ直し（設計_新しい文.md）。
  python new_run.py status                                  集まった数（読みは見ない）
  python new_run.py ours <出力> [--encoder 読み取り部.pt]    一体型（α 0.5、ビーム 8）
  python new_run.py ios <出力> [--reverse]                   iOS 標準（DEVICE・LINESEND が要る）
  python new_run.py judge                                   判定
環境変数 NEW_DIR で記録の場所を変えられる（道具の確かめ用）。"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402

R = HERE / "results"
S = {f"new:{s['id']}": s for s in json.loads((HERE / "new_sentences.json").read_text(encoding="utf-8"))["trials"]}


def load() -> list[dict]:
    """確定した文だけ。線の並べ方は data._pilot と同じ（間は記録どおり、消した線をはさむとき・2 秒を超えるときは 0.65 秒）。"""
    out: dict = {}
    for p in sorted(Path(os.environ.get("NEW_DIR", HERE / "new_data")).glob("nazori-pilot-*.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d["layout"] != "iphone-ja-v1": continue
        by: dict = {}
        for r in d["attempts"]:
            if r["phase"] == "trial": by.setdefault(r["sentence_id"], []).append(r)
        for sid, rs in by.items():
            rs.sort(key=lambda r: r["start_s"])
            acc = [r for r in rs if r["status"] == "accepted" and r["points"]]
            if not acc or sid in out: continue
            gaps = [None if any(a["start_s"] < r["start_s"] < b["start_s"] for r in rs if r["status"] != "accepted") else b["start_s"] - a["end_s"]
                    for a, b in zip(acc, acc[1:])]
            out[sid] = {"id": sid, "set": S[sid]["set"] if sid in S else "check", "reading": acc[0]["reading"], "surface": acc[0]["surface"],
                        "layout": d["layout"], "strokes": data._join([r["points"] for r in acc], gaps)}
    return list(out.values())


def ours(path, enc=None):
    import ours as o
    import torch
    torch.set_num_threads(2)                                       # Mac を重くしすぎないように
    model, tok = o.eval_llm.load(o.CKPT, "cpu", encoder=Path(enc) if enc else None)
    with open(path, "w", encoding="utf-8") as f:
        for it in load():
            t = time.perf_counter()
            c = o.decode.beam_decode(model, tok, [o.featurize(s) for s in data.for_ours(it)], "cpu", beams=8, alpha=0.5, nbest=3)
            f.write(json.dumps({"id": it["id"], "set": it["set"], "alpha": 0.5, "cands": [[x["reading"], x["surface"]] for x in c],
                                "sec": round(time.perf_counter() - t, 2)}, ensure_ascii=False) + "\n"); f.flush()


def ios(path, reverse=False):
    import ios as m
    L = load()
    L = L[::-1] if reverse else L
    good = m.collect([{"id": i["id"], "strokes": data.for_ios(i), "expand": True} for i in L], Path(path))
    print("有効", len(good), "/", len(L), "有効にならなかった", [i["id"] for i in L if i["id"] not in good])


def rows(a, b):
    sys.path.insert(0, str(data.NAZORI / "common"))
    import score
    from kana_romaji import kana_to_romaji
    L = load()
    for it in L:
        k = kana_to_romaji(it["reading"], "hepburn")
        score.FLAGS[it["id"]] = {"dup": any(x == y for x, y in zip(k, k[1:]))}
    return score, score.rows(L, score.load(a), score.load(b))


def judge():
    score, rs = rows(R / "new_ios.jsonl", R / "new_ours.jsonl")
    _, r0 = rows(R / "new_ios.jsonl", R / "new_ours_noP01.jsonl")
    g = lambda L, s: [r for r in L if r["set"] == s]               # noqa: E731
    for n, L in (("一体型", rs), ("本人に合わせる前", r0)):
        for k, v in (("全部", L), ("文集 cor", g(L, "cor")), ("日常 day", g(L, "day")),
                     ("同じキーが続く所あり", [r for r in L if r["dup"]]), ("同じキーが続く所なし", [r for r in L if not r["dup"]])):
            score.line(f"{n} {k}", v)
    t, c, d, z = score.summ(rs), score.summ(g(rs, "cor")), score.summ(g(rs, "day")), score.summ(r0)
    v = "この文の数では分からない"
    if t["p"] < .05 and c["ours"] > c["ios"] and d["ours"] > d["ios"] and z["ours"] > z["ios"]: v = "一体型が上"
    if t["p"] < .05 and c["ios"] > c["ours"] and d["ios"] > d["ours"]: v = "iOS が上"
    print("判定：", v)
    (R / "new_score.json").write_text(json.dumps({"verdict": v, "all": t, "cor": c, "day": d, "noP01": z, "rows": rs, "rows_noP01": r0}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "status":
        L = load()
        print("確定した文", len(L), "線", sum(len(i["strokes"]) for i in L), {s: sum(i["set"] == s for i in L) for s in ("cor", "day", "check")})
    elif a[0] == "ours": ours(a[1], a[a.index("--encoder") + 1] if "--encoder" in a else None)
    elif a[0] == "ios": ios(a[1], "--reverse" in a)
    elif a[0] == "judge": judge()
