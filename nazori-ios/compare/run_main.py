"""本番：本物の線と、変換の損を見る合成の線を iOS に入れる。 python run_main.py run1|m1|run2|shift|loss（run1 は主な比較の 104 文だけ。m1 は参考）"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import data, ios

R = Path(__file__).resolve().parent / "results"
what = sys.argv[1]
if what in ("run1", "m1", "run2"):
    L = data.load({"run1": ("m2", "c1", "e0", "s40"), "m1": ("m1",), "run2": data.SETS}[what])
    if what == "run2": L = L[::-1]
    items = [{"id": i["id"], "strokes": data.for_ios(i), "expand": True} for i in L]
elif what == "shift":
    items = [{"id": f"{i['id']}@{dy:+d}", "strokes": data.for_ios(i, (0.0, float(dy))), "expand": True} for dy in (-5, 5) for i in data.load(["m2"])]
elif what == "loss":
    import loss_lines
    items = [{"id": i["id"], "strokes": i["strokes"], "expand": True} for i in loss_lines.items()]
good = ios.collect(items, R / f"ios_{what}.jsonl")
print(what, "有効", len(good), "/", len(items), "有効にならなかった", [i["id"] for i in items if i["id"] not in good])
