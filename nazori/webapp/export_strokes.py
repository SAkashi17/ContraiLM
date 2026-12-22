"""集めたなぞりの記録から、公開用のデータ datasets/japanese-swipe-p01/strokes.jsonl を作る。2026-12-22

記録には、線のほかに、受信した日時・ブラウザの名前（端末と OS）・画面の大きさ・セッションの番号・アンケートの答えが入っている。
ここでは残す項目を KEEP で決め、それ以外は書き出さない（消す項目を並べるのではなく、残す項目だけを写す）。セッションは組ごとの通し番号に直す。

  python export_strokes.py            # 書き出す（元の記録がある Mac でだけ動く）
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "datasets/japanese-swipe-p01/strokes.jsonl"
KEEP = ("set", "session", "order", "participant", "item", "surface", "reading", "phase", "piece", "attempt", "status", "reason", "tap",
        "layout", "key_aspect", "finger", "points")
PILOTS = (("onestroke_first", "nazori/webapp/data_pilot"), ("onestroke", "nazori/webapp/data_onestroke"), ("new100", "nazori-ios/compare/new_data"),
          ("practice300", "nazori-ios/compare/personal_data"), ("final", "nazori-ios/compare/final_data"))
WRONG = {"おちちさん": "おとうさん"}          # 出題の読みの付け間違い（nazori-ios/compare/data.py と同じ直し方）


def fix(reading: str) -> str:
    for a, b in WRONG.items():
        reading = reading.replace(a, b)
    return reading


def web_rows() -> list[dict]:
    """単語モードと文章モード（server.py の記録）。"""
    rows, finger = [], {}
    sessions = [json.loads(l) for l in (HERE / "data/sessions.jsonl").open(encoding="utf-8")]
    for s in sessions:
        finger["sentence" if s.get("task") == "sentences" else "word"] = s["finger"]
    for line in (HERE / "data/traces/P01.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        kind = "sentence" if r.get("task") == "sentences" else "word"
        item = f"s{r['sentence_id']}" if kind == "sentence" else f"w{r['word_id']}"
        rows.append({"set": kind, "sid": r["session_id"], "item": item, "surface": r["surface"], "reading": r["reading"], "phase": r["phase"],
                     "piece": r["chunk_index"] + 1 if kind == "sentence" else 1, "attempt": r["attempt"], "status": r["status"], "reason": "", "tap": False,
                     "layout": r["layout"], "key_aspect": r["canvas"]["keyH"] / r["canvas"]["keyW"], "finger": finger[kind], "points": r["points"]})
    return rows


def pilot_rows(name: str, folder: str) -> list[dict]:
    """文を続けてなぞった記録（1 セッション 1 ファイル）。"""
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / folder).glob("nazori-pilot-*.json")]
    order = {}
    for line in (ROOT / folder / "received.jsonl").open(encoding="utf-8") if (ROOT / folder / "received.jsonl").exists() else ():
        r = json.loads(line)
        order.setdefault(r["session_id"], r["received_at"])                    # 並べる順番にだけ使い、書き出さない
    docs.sort(key=lambda d: (order.get(d["session_id"], ""), d["session_id"]))
    return [{"set": name, "sid": d["session_id"], "item": a["sentence_id"], "surface": a["surface"], "reading": a["reading"], "phase": a["phase"],
             "piece": a.get("piece", 1), "attempt": a["attempt"], "status": a["status"], "reason": a.get("reason", ""), "tap": bool(a.get("tap")),
             "layout": d["layout"], "key_aspect": a["canvas"]["keyH"] / a["canvas"]["keyW"], "finger": d["note"]["finger"], "points": a["points"]}
            for d in docs for a in d["attempts"]]


def main() -> None:
    rows = web_rows() + [r for name, folder in PILOTS for r in pilot_rows(name, folder)]
    number: dict = {}
    count = collections.Counter()
    out = []
    for r in rows:
        key = (r["set"], r.pop("sid"))
        if key not in number:
            number[key] = 1 + sum(k[0] == key[0] for k in number)
        count[key] += 1
        r.update(session=number[key], order=count[key], participant="P01", reading=fix(r["reading"]), key_aspect=round(r["key_aspect"], 3))
        out.append({k: r[k] for k in KEEP})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"{OUT.relative_to(ROOT)}：{len(out)} 本、{OUT.stat().st_size / 1e6:.1f} MB")
    for name in dict.fromkeys(r["set"] for r in out):
        g = [r for r in out if r["set"] == name]
        print(name, "セッション", len({r["session"] for r in g}), "線", len(g), "受理", sum(r["status"] == "accepted" for r in g), "出題", len({r["item"] for r in g if r["phase"] == "trial"}))


if __name__ == "__main__":
    main()
