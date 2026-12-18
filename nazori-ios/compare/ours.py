"""一体型に、比べる線を読ませる（ビーム 8、候補 3 つ。α は合成の文で決めた値：文節ごと 0.2、ほかは 0.5。--alpha で全部同じ値にする）。

  python ours.py <出力の jsonl> [--encoder 読み取り部.pt] [--alpha 0.5]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

sys.path[:0] = [str(data.NAZORI / "llm"), str(data.NAZORI / "common")]
import torch  # noqa: E402
import decode, eval_llm  # noqa: E402,E401
from feats import featurize  # noqa: E402

CKPT = data.NAZORI / "llm/results/projfix/llm_s3_small_os1encrw_leadctx_mac.pt"

if __name__ == "__main__":
    torch.set_num_threads(4)
    enc = Path(sys.argv[sys.argv.index("--encoder") + 1]) if "--encoder" in sys.argv else None
    fixed = float(sys.argv[sys.argv.index("--alpha") + 1]) if "--alpha" in sys.argv else None
    model, tok = eval_llm.load(CKPT, "cpu", encoder=enc)
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        for it in data.load():
            t = time.perf_counter()
            alpha = fixed if fixed is not None else 0.2 if it["set"] == "s40" else 0.5
            c = decode.beam_decode(model, tok, [featurize(s) for s in data.for_ours(it)], "cpu", beams=8, alpha=alpha, nbest=3)
            f.write(json.dumps({"id": it["id"], "set": it["set"], "alpha": alpha, "cands": [[x["reading"], x["surface"]] for x in c], "sec": round(time.perf_counter() - t, 2)}, ensure_ascii=False) + "\n"); f.flush()
