"""最後の確かめ（新しい 100 文＋短い言葉 50。決め方は nazori/llm/results/final100/決め方.md）。2026-12-18
  python final_run.py status                 集まった数（読みは見ない）
  python final_run.py ours <名前> <モデルのフォルダ>   iPhone と同じ読み方（onphone/work/check）。X・S・参考
  WIDTH=32 MARGIN=1000 python final_run.py ours X_wide ../onphone/work/models/Mall_EC1   参考：広げた探索（12-19 に書き足し）
  python final_run.py ios                    iOS 標準（DEVICE・LINESEND が要る）
  python final_run.py judge                  判定（主な比較 3 つ、Holm）
  python final_run.py ablation_input <出力>  参考のアブレーション用に線を書き出す（judge の後だけ。nazori/llm/run_final_ablation.sh から。12-20 に書き足し）"""
import json, os, subprocess, sys
from math import comb
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import data  # noqa: E402
R = HERE / "results"; F = HERE.parents[1] / "nazori/llm/results/final100"; W = HERE.parent / "onphone"
SET = {f"f{t['id']}": t["set"] for t in json.load(open(F / "文.json"))["trials"]} | {f"w{t['id']}": "短い：" + t["set"] for t in json.load(open(F / "短い言葉.json"))["trials"]}
kata = lambda s: "".join(chr(ord(c) + 96) if "ぁ" <= c <= "ゖ" else c for c in s)


def load() -> list[dict]:
    """確定したものだけ。線の並べ方は new_run.load と同じ。"""
    out: dict = {}
    for p in sorted(Path(os.environ.get("FINAL_DIR", HERE / "final_data")).glob("nazori-pilot-*.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d["layout"] != "iphone-ja-v1": continue
        by: dict = {}
        for r in d["attempts"]:
            if r["phase"] == "trial": by.setdefault(r["sentence_id"], []).append(r)
        for sid, rs in by.items():
            rs.sort(key=lambda r: r["start_s"]); acc = [r for r in rs if r["status"] == "accepted" and r["points"]]
            sid0 = sid.split(":", 1)[-1]
            if not acc or sid0 in out or sid0 not in SET: continue
            gaps = [None if any(a["start_s"] < r["start_s"] < b["start_s"] for r in rs if r["status"] != "accepted") else b["start_s"] - a["end_s"] for a, b in zip(acc, acc[1:])]
            out[sid0] = {"id": sid0, "set": SET[sid0], "reading": acc[0]["reading"], "surface": acc[0]["surface"], "layout": d["layout"], "strokes": data._join([r["points"] for r in acc], gaps)}
    return list(out.values())


def write_strokes(L, src):
    """onphone/work/check と eval_ablation.py が読む形（golden_*.json と同じ並び）。"""
    src.write_text(json.dumps([{"id": i["id"], "reading": i["reading"], "strokes": [s.tolist() for s in data.for_ours(i)], "frames": [0], "feat_sum": [], "feat0": [], "lp0": [], "prefix_len": 0, "prefix": [], "cands": [["", "", 0, 0]]} for i in L]))


def ours(name, model):
    L = load(); src = W / "work/final_strokes.json"                # 線の座標。Mac の中だけに置く
    write_strokes(L, src)
    out = R / f"final_{name}.json"; assert not out.exists(), f"もう読ませてある：{out.name}"
    width = [os.environ["WIDTH"]] if "WIDTH" in os.environ else []        # 参考の「広げた探索」だけ：WIDTH=32 MARGIN=1000（2026-12-19 に書き足し）
    subprocess.run([str(W / "work/check"), str(Path(model).resolve()), "model", str(src)] + width, env={**os.environ, "GPU": "16", "OUT": str(out)}, cwd=W, check=True, stdout=subprocess.DEVNULL)
    print("読ませた", name, len(L))


def ios():
    import ios as m
    out = R / "final_ios.jsonl"; assert not out.exists(), "もう読ませてある"
    L = load(); good = m.collect([{"id": i["id"], "strokes": data.for_ios(i), "expand": True} for i in L], out)
    print("有効", len(good), "/", len(L))


def ablation_input(out):
    """参考のアブレーション（決め方の 12-20 の書き足し）。主な比較の判定（judge）が済んでからだけ書き出す。"""
    assert (R / "final_score.json").exists(), "先に judge（主な比較）を済ませる"
    assert (R / "final_X.json").exists(), "X の答え（final_X.json）がない"
    L = load(); out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); write_strokes(L, out)
    print("書き出した", len(L), "（100 文", sum(i["id"].startswith("f") for i in L), "・短い言葉", sum(i["id"].startswith("w") for i in L), "）")


def mc(a, b):
    p, m = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b)); n = p + m
    return p, m, (min(1, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n) if n else 1.0)


def judge():
    sys.path.insert(0, str(data.NAZORI / "common")); import score
    L = {i["id"]: i for i in load()}; ios_ = score.load(R / "final_ios.jsonl")
    got = {"iOS": {k: (lambda t, g: score.kata(t) == g or score.mixed_ok(t, g))(ios_[k]["text"], kata(L[k]["reading"])) for k in L if k in ios_}}
    for p in sorted(R.glob("final_*.json")):
        if p.stem == "final_score": continue
        got[p.stem[6:]] = {x["id"]: bool(x["cands"]) and x["cands"][0][0] == kata(L[x["id"]]["reading"]) for x in json.load(open(p)) if x["id"] in L}
    ids = [k for k in L if all(k in v for v in got.values())]; S = lambda pre: [k for k in ids if k.startswith(pre)]
    print("そろった数：100 文", len(S("f")), "短い言葉", len(S("w")), "｜", "、".join(f"{n}" for n in got))
    for grp, K in (("100 文", S("f")), ("　日常", [k for k in S("f") if L[k]["set"].startswith("day")]), ("　文集", [k for k in S("f") if L[k]["set"].startswith("cor")]),
                   ("短い言葉 50", S("w")), ("　決まり文句", [k for k in S("w") if "決まり" in L[k]["set"]]), ("　ふだんの言葉", [k for k in S("w") if "ふだん" in L[k]["set"]])):
        print(grp, len(K), "｜", "、".join(f"{n} {sum(v[k] for k in K)}" for n, v in got.items()))
    main = [("100 文 X 対 S", S("f"), "X", "S"), ("100 文 X 対 iOS", S("f"), "X", "iOS"), ("短い言葉 X 対 iOS", S("w"), "X", "iOS")]
    res = [(t, *mc([got[a][k] for k in K], [got[b][k] for k in K])) for t, K, a, b in main]
    order = sorted(range(3), key=lambda i: res[i][3]); ok = [False] * 3
    for r, i in enumerate(order):
        if res[i][3] < .05 / (3 - r): ok[i] = True
        else: break
    for (t, p, m, pv), o in zip(res, ok): print(f"主な比較：{t}　片方だけ +{p}／−{m}、p={pv:.3g} → {'有意（Holm）' if o else '有意でない'}")
    (R / "final_score.json").write_text(json.dumps({"got": got, "main": res, "holm": ok}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "status": L = load(); print("確定", len(L), {s: sum(i["set"] == s for i in L) for s in sorted({i["set"] for i in L})})
    elif a[0] == "ours": ours(a[1], a[2])
    elif a[0] == "ios": ios()
    elif a[0] == "judge": judge()
    elif a[0] == "ablation_input": ablation_input(a[1])
