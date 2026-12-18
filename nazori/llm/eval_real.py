"""一体型のモデルを、iPhone で集めた本物の線（続けて・評価文 20、一筆・評価文 20）で読み、並べて比べる（文章モードの 40 文は eval_decode.py）。2026-12-15

  python eval_real.py --out results/merge/本物_merge_chunk merge=results/merge/llm_s3_small_r2merge_leadctx.pt chunk=results/merge/llm_s3_small_r2chunk_leadctx.pt
  「名前=重み」または「名前=重み,読み取り部」（読み取り部を差し替える）。α は --alpha（既定 0.5。前もって決めた値）。最初の名前を基準に差を出す。
本物の線（data_onestroke）は、この Mac の外に出さない。
"""
from __future__ import annotations
import argparse, gc, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp"), str(HERE.parent / "decoder")]
import eval_onestroke as ev
import onestroke as osk
from compare_encoders import mcnemar
from eval_decode import run as decode_run
OS = HERE.parent / "webapp" / "data_onestroke"
SETS = (("続けて", "nazori-pilot-7b242afffaaa158b.json"), ("一筆", "nazori-pilot-e1369f882cec7a83.json"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+"); ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--beams", type=int, default=8)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="")
    a = ap.parse_args(); dev = a.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"); R = {}
    for spec in a.models:
        n, p = spec.split("=", 1); ck, _, enc = p.partition(",")
        model, tok, rec = ev.load_model(argparse.Namespace(ckpt=ck, encoder=enc or str(HERE / "results" / Path(torch.load(ck, map_location="cpu", weights_only=False)["args"]["encoder"]).name)), dev)
        rows = {}
        for s, f in SETS:
            for r in ev.run_pilot(osk, model, tok, dev, [OS / f], a.alpha, a.beams, decode_run)["rows"]:
                if r["confirmed"]:
                    rows[f"{s}|{r['id']}"] = {k: r[k] for k in ("gold_r", "gold_s", "pred_r", "pred_s", "read", "surf", "read3", "edit", "n_gold")}
        R[n] = {"ckpt": ck, "encoder": rec["encoder"]["path"], "rows": rows}; print(n, "読んだ", len(rows), flush=True)
        del model, tok; gc.collect(); torch.mps.empty_cache() if dev == "mps" else None
    ref = next(iter(R)); rng = np.random.default_rng(0); out = []
    for s in ("全部", "続けて", "一筆"):
        for n, m in R.items():
            K = [k for k in m["rows"] if s == "全部" or k.startswith(s)]; g = lambda q, m=m: np.array([m["rows"][k][q] for k in K], float)  # noqa: E731,B023
            t = f"{s} {n}: 読み {int(g('read').sum())}/{len(K)}、文 {int(g('surf').sum())}、上位 3 件に読み {int(g('read3').sum())}、文字の誤り {g('edit').sum() / g('n_gold').sum():.1%}"
            if n != ref:
                b = R[ref]["rows"]; e0 = np.array([b[k]["edit"] for k in K], float); ng = g("n_gold"); w = rng.integers(0, len(K), (10000, len(K))); d = (g("edit") - e0)[w].sum(1) / ng[w].sum(1)
                mc = mcnemar([bool(b[k]["read"]) for k in K], [bool(m["rows"][k]["read"]) for k in K]); t += f"｜{ref} との差 読み {mc}、文字の誤り {(g('edit') - e0).sum() / ng.sum():+.1%}（95% {np.percentile(d, 2.5):+.1%}〜{np.percentile(d, 97.5):+.1%}）"
            print(t); out.append(t)
    Path(a.out + ".json").write_text(json.dumps({"alpha": a.alpha, "models": R, "summary": out}, ensure_ascii=False, indent=1), encoding="utf-8"); Path(a.out + ".md").write_text("# 本物の線での比較（α " + str(a.alpha) + "）\n\n" + "\n".join("- " + x for x in out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
