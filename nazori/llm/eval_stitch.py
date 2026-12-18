"""継ぎ合わせの試しの物差し：本物の文の線を、読み取り部だけで読んだときの文字誤り率（決め方は results/stitch/決め方.md）。

  python eval_stitch.py A=results/st_enc_v1_rw.pt C=results/st_enc_stitcho_rw.pt     # 最初の名前を基準に差を出す
線の組：文章（文章モードの文節）、続けて・練習文（pool）、続けて・評価文（eval2）、一筆（eval2）。綴りは、許す書き方のうち、いちばん近いものと比べる。
差の 95% 区間は、文を単位にしたブートストラップ（1 万回）。
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp")]
import onestroke as osk
from encoder import greedy, load_encoder, pad_len
from eval_encoder import load_sentence_chunks
from eval_pilot import spellings
import feats
from feats import FEAT_DIM, featurize
OS = HERE.parent / "webapp" / "data_onestroke"


def lines() -> list[tuple[str, str, str, np.ndarray]]:
    """(組, 文の id, 読み, 点) のリスト。"""
    out = [("文章", r["sentence_id"], r["reading"], np.array(r["points"], float)) for r in load_sentence_chunks()]
    kana = {(r["set"], r["id"], int(r["line"])): r["kana"] for r in csv.DictReader(open(HERE / "results/collect/check_2026-12-15/lines.csv", encoding="utf-8"))}
    for sid, name in (("d8421282384e7edb", "pool"), ("7b242afffaaa158b", "eval2")):
        for it in osk.load_pilot([OS / f"nazori-pilot-{sid}.json"]):
            got = [(kana.get((name, it["id"], i + 1)), np.asarray(P, float)) for i, P in enumerate(q for q in it["strokes"] if len(q) > 2)]     # 2 点以下は、触れただけの線
            assert all(k for k, _ in got), it["id"]
            out += [("続けて・" + ("練習文" if name == "pool" else "評価文"), it["id"], k, P) for k, P in got]
    for it in osk.load_pilot([OS / "nazori-pilot-e1369f882cec7a83.json"]):
        out += [("一筆", it["id"], it["reading"], np.asarray(P, float)) for P in it["strokes"]]
    return out


def ops(p: str, g: str) -> tuple[int, int, int]:
    """(編集の数, 落とした重なる文字の数, 余分に重ねた文字の数)"""
    D = np.zeros((len(p) + 1, len(g) + 1), int); D[:, 0] = range(len(p) + 1); D[0] = range(len(g) + 1)
    for i in range(1, len(p) + 1):
        for j in range(1, len(g) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (p[i - 1] != g[j - 1]))
    i, j, miss, extra = len(p), len(g), 0, 0
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (p[i - 1] != g[j - 1]): i, j = i - 1, j - 1
        elif j and D[i, j] == D[i, j - 1] + 1:
            j -= 1; miss += (j > 0 and g[j] == g[j - 1]) or (j + 1 < len(g) and g[j] == g[j + 1])
        else:
            i -= 1; extra += (i > 0 and p[i] == p[i - 1]) or (i + 1 < len(p) and p[i] == p[i + 1])
    return int(D[-1, -1]), int(miss), int(extra)


@torch.no_grad()
def read(path: str, L) -> list[str]:
    path, _, cap = path.partition("@"); feats.MAX_EXTRA = int(cap or 4)      # 「重み@上限」で、複製の上限を変えて読む
    m = load_encoder(Path(path)).eval(); fs = [featurize(x[3]) for x in L]; o = np.argsort([len(f) for f in fs]); out = [""] * len(L)
    for i in range(0, len(o), 16):
        j = o[i:i + 16]; ln = torch.tensor([len(fs[k]) for k in j]); x = torch.zeros(len(j), pad_len(int(ln.max())), FEAT_DIM)
        for q, k in enumerate(j): x[q, :len(fs[k])] = torch.as_tensor(fs[k])
        lp, ol = m(x, ln)[:2]
        for q, k in enumerate(j): out[k] = "".join(greedy(lp[q], int(ol[q])))
    return out


def main():
    torch.set_num_threads(3); L = lines(); R = {}
    for a in sys.argv[1:]:
        n, p = a.split("=", 1); rows = []
        for (s, sid, kana, _), h in zip(L, read(p, L)):
            g = min(spellings(kana), key=lambda g: ops(h, g)[0]); e, miss, ex = ops(h, g)
            rows.append((s, sid, e, len(g), miss, sum(x == y for x, y in zip(g, g[1:])), ex, h == g))
        R[n] = rows
    base = next(iter(R)); rng = np.random.default_rng(0); res = {}
    for s in ["全部", "文章", "続けて・練習文", "続けて・評価文", "一筆"]:
        for n, rows in R.items():
            idx = [i for i, r in enumerate(rows) if s in ("全部", r[0])]
            c = lambda q, rr=rows: sum(rr[i][q] for i in idx)  # noqa: E731
            d = {"線": len(idx), "誤り": c(2), "文字": c(3), "率": round(c(2) / c(3), 4), "全部合った線": c(7), "重なる文字の読み落とし": c(4), "重なる文字": c(5), "余分な重なり": c(6)}
            if n != base:
                keys = sorted({(rows[i][0], rows[i][1]) for i in idx}); pos = {k: q for q, k in enumerate(keys)}; A = np.zeros((len(keys), 4))
                for i in idx:
                    q = pos[(rows[i][0], rows[i][1])]; A[q] += (rows[i][2], rows[i][3], R[base][i][2], R[base][i][3])
                B = A[rng.integers(0, len(keys), (10000, len(keys)))].sum(1); v = B[:, 0] / B[:, 1] - B[:, 2] / B[:, 3]
                d["基準との差"] = round(float(A[:, 0].sum() / A[:, 1].sum() - A[:, 2].sum() / A[:, 3].sum()), 4); d["95%"] = np.percentile(v, [2.5, 97.5]).round(4).tolist()
            res[f"{s}|{n}"] = d; print(f"{s:8s} {n:10s}", json.dumps(d, ensure_ascii=False))
    return res


if __name__ == "__main__":
    import os
    r = main()
    (HERE / os.environ.get("OUT", "results/stitch") / ("eval_" + "_".join(a.split("=")[0] for a in sys.argv[1:]) + ".json")).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
