"""本人に合わせる仕上げ（決め方は results/personal/決め方.md）：finetune_real.py の --train words に、12-18 に集めた練習用の線を足す。2026-12-18
  python finetune_personal.py <finetune_real.py の引数>      線 1 本の言葉だけを使う。iPhone の配置の線は、学習の配置に直す。"""
import glob, json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
import finetune_real as F
from eval_pilot import spellings
D = Path(__file__).resolve().parents[2] / "nazori-ios/compare"; sys.path.insert(0, str(D))
from data import iphone_to_v1
orig = F.items_of


def items_of(kind):
    out = orig(kind)
    if kind != "words": return out
    by, n0 = {}, len(out)
    for f in sorted(glob.glob(str(D / "personal_data/*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8")); assert d["layout"] == "iphone-ja-v1"
        for r in d["attempts"]:
            if r["phase"] == "trial": by.setdefault(r["sentence_id"], []).append(r)
    for sid, rows in sorted(by.items()):
        acc = [r for r in rows if r["status"] == "accepted" and r["points"]]
        if len(acc) != 1: continue
        r = acc[0]; traj = iphone_to_v1(np.asarray(r["points"], float)); reading = r["reading"]
        out.append({"traj": traj, "reading": reading, "golds": spellings(reading), "row": {"pid": "P01", "reading": reading, "pair_id": None, "sentence_id": sid}, "group": ("P01", "練習:" + reading)})
    print(f"本人の線：今までの単語 {n0} ＋ 練習用 {len(out) - n0}", flush=True); return out


F.items_of = items_of
if __name__ == "__main__": F.main()
