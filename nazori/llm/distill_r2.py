"""選び直しを覚えさせる学習の 2 周目。distill.py をそのまま使い、出発点・置き場所・u だけを替える。決め方は results/distill2/決め方.md。2026-12-16
  python distill_r2.py --base results/distill/S_T.pt --dir results/distill2 [--u 0.5] -- <distill.py の引数>
  python distill_r2.py --base … --dir results/distill2 -- choose_u        # 10,000 文の候補で、1 位の読みがいちばん多く合う u を選ぶ（u.txt）"""
import json, sys
from pathlib import Path
import numpy as np
import distill as D


def main():
    k = sys.argv.index("--"); o = dict(zip(sys.argv[1:k:2], sys.argv[2:k:2])); rest = sys.argv[k + 1:]
    D.S_CKPT = (D.HERE / o["--base"]); D.OUT = (D.HERE / o["--dir"]); D.U = float(o.get("--u", 1.0)); D.OUT.mkdir(parents=True, exist_ok=True)
    D.CAND_SEED = int(o.get("--seed0", D.CAND_SEED))
    if rest[0] == "choose_u":
        R = D.load_items(D.OUT); big = json.loads((D.OUT / "big.json").read_text(encoding="utf-8")); out = {}
        for u in (0.0, 0.25, 0.5, 1.0):
            out[u] = sum(r["cands"][int(np.argmax((r["s0"] + D.ALPHA * r["ctc"] + u * np.array([big[s] for _, s in r["cands"]]))[: r["n_beam"]]))][0] == r["gold"][0] for r in R) / len(R)
        best = max((u for u in out if u > 0), key=lambda u: (round(out[u], 6), -u)); print("u ごとの 1 位の正解", {u: f"{v:.1%}" for u, v in out.items()}, "→", best); (D.OUT / "u.txt").write_text(f"{best}\n"); sys.exit(0)
    sys.argv = ["distill.py", *rest]; D.main()


if __name__ == "__main__":          # Mac では、データを作る子プロセスがこのファイルを読み直すため
    main()
