import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common")]
import distill as D
R = D.load_items(N / "llm/results/distill", "dev.pkl"); (H / "work/dev.json").write_text(json.dumps([{"reading": r["gold"][0], "feats": [np.asarray(f, float).round(6).ravel().tolist() for f in r["feats"]]} for r in R], ensure_ascii=False)); print(len(R), R[0]["gold"][:2])
