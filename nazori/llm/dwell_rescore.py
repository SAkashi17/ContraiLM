"""止まった時間を、候補を選ぶときに直接使う（学習なし）。決め方は results/dwell_direct/決め方.md。2026-12-16

  python dwell_rescore.py words     (a) 単語の線の組（きて／きって など）。→ results/dwell_direct/words.json
  python dwell_rescore.py decode80  (b) 前の本物の 80 文で、S の候補を 8 つ出しておく
  python dwell_rescore.py decode100 (c) 新しい 100 文で、同じことをする
  python dwell_rescore.py rescore   (b)(c) 候補を選び直して数える（λ は words で決めた値）
線の座標は結果に書かない。Mac の外に出さない。
"""
from __future__ import annotations
import collections, json, os, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent; CMP = HERE.parents[1] / "nazori-ios" / "compare"; OUT = HERE / "results" / "dwell_direct"
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "webapp"), str(CMP)]
import torch
import jaconv
from kana_romaji import kana_to_romaji as kr, to_hiragana
from eval_pilot import spellings
from feats import featurize, SYM2ID
import stitch
from stitch import KID, XY, align, mids
stitch.MAX_DIST = 9
S = HERE / "results/stitch_lm/llm_s3_small_merge_encC_stitcho.pt"; C = HERE / "results/st_enc_stitcho_rw.pt"; C0 = HERE / "results/stitch/st_enc_stitcho.pt"
LAMS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0); ALPHA = 0.5; GAP = -30.0
can = lambda c: c not in "lqvxr-wyh"  # noqa: E731  重なりえないキー


def runs(g: str) -> list[tuple[str, int]]:
    out: list = []
    for c in g:
        if out and out[-1][0] == c: out[-1][1] += 1
        else: out.append([c, 1])
    return [tuple(x) for x in out]


def key_feats(P, r) -> np.ndarray | None:
    """線 P と、縮めた綴り r → キーごとの (時間の対数, ほかのキーの中央値との比の対数, 端か)。対応がつかなければ None。"""
    P = np.asarray(P, float)
    if len(P) < 2: return None
    kid = np.array([KID[c] for c, _ in r]); idx = align(P, kid)
    if idx is None: return None
    b = mids(P, idx); t = np.zeros(len(kid))
    for j in range(len(kid)):
        s = P[b[j]:b[j + 1] + 1]; a = s[np.linalg.norm(s[:, :2] - XY[kid[j]], axis=1) < .6]; t[j] = a[-1, 2] - a[0, 2] if len(a) > 1 else 0.
    med = np.array([np.median(np.delete(t, j)) if len(t) > 1 else t[j] for j in range(len(t))]); edge = np.zeros(len(t)); edge[[0, -1]] = 1
    return np.stack([np.log(t + .02), np.log((t + .02) / (med + .02)), edge], 1)


class Judge:
    """重なるキーかを、時間から判定する。値は対数オッズ（両方の種類を同じ重みにして学習）。"""
    def __init__(self, data: list[tuple]):                          # data：(線, 綴り)
        from sklearn.linear_model import LogisticRegression
        X, y = [], []
        for P, g in data:
            r = runs(g); f = key_feats(P, r)
            if f is None: continue
            for j, (c, n) in enumerate(r):
                if can(c): X.append(f[j]); y.append(n > 1)
        X, y = np.array(X), np.array(y); self.n = (int(y.sum()), int((~y).sum())); self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit((X - self.mu) / self.sd, y)

    def D(self, P, g: str) -> float:
        r = runs(g); f = key_feats(P, r)
        if f is None or not any(n > 1 for _, n in r): return 0.0
        z = self.m.decision_function((f - self.mu) / self.sd); return float(sum(z[j] for j, (c, n) in enumerate(r) if n > 1 and can(c)))


def best_spell(reading: str, full) -> str | None:
    """読みの綴りのうち、読み取り部の点がいちばん高いもの。"""
    try: G = [g for g in dict.fromkeys(spellings(reading)) if all(c in SYM2ID for c in g)]
    except ValueError: return None
    return max(G, key=full) if G else None


def words() -> int:
    import eval_llm
    from decode import CTCPrefix
    from eval_new100 import MODELS  # noqa: F401  場所の確認だけ
    from score import mcnemar
    from swipe_llm import SEP_OUT, pad_feats
    from wordlist import PAIRS
    torch.set_num_threads(4)
    W = [json.loads(l) for l in (HERE.parent / "webapp/data/traces/P01.jsonl").open(encoding="utf-8")]
    W = [r for r in W if r["phase"] == "trial" and r["status"] == "accepted" and r.get("task") != "sentences"]
    res = {}
    for tag, enc in (("追加学習の前", C0), ("C（参考）", C)):
        model, tok = eval_llm.load(S, "cpu", encoder=enc); rows = []; sp = {}
        for k, r in enumerate(W):
            P = np.array(r["points"], float); x = to_hiragana(r["reading"]); f = featurize(P)
            with torch.no_grad(): lp, ol = model.encoder(*pad_feats([f]))
            ctc = CTCPrefix(lp[0, :int(ol[0])].float().numpy()); sp[k] = best_spell(x, ctc.full)
            if r.get("set") != "pair": continue
            a, b, _ = PAIRS[r["pair_id"]]; a, b = to_hiragana(a), to_hiragana(b); o = b if x == a else a; assert x in (a, b)
            ga, gb = best_spell(x, ctc.full), best_spell(o, ctc.full)
            lm = model.score([f], [tok(jaconv.hira2kata(w) + SEP_OUT, add_special_tokens=False).input_ids for w in (x, o)], "cpu")
            rows.append({"k": k, "pair": r["pair_id"], "word": x, "other": o, "longer": len(ga) > len(gb), "lm": float(lm[0] - lm[1]), "ctc": ctc.full(ga) - ctc.full(gb), "ga": ga, "gb": gb})
        pids = sorted({r["pair"] for r in rows})
        for p in pids:                                                # その組の線を抜いて判定器を学習し、その組で試す
            J = Judge([(W[k]["points"], g) for k, g in sp.items() if W[k].get("pair_id") != p and g])
            for r in rows:
                if r["pair"] == p: pts = W[r["k"]]["points"]; r["d"] = J.D(pts, r["ga"]) - J.D(pts, r["gb"])
        # ほかの組での正解から λ を選ぶ（ほかの組の D も、その組を抜いた判定器の値を使う）
        ok = {l: np.array([r["lm"] + ALPHA * r["ctc"] + l * r["d"] > 0 for r in rows]) for l in LAMS}; pr = np.array([r["pair"] for r in rows]); cv = np.zeros(len(rows), bool); pick = {}
        for p in pids:
            l = max(LAMS, key=lambda l: (ok[l][pr != p].sum(), -l)); pick[str(p)] = l; cv[pr == p] = ok[l][pr == p]
        lam = max(LAMS, key=lambda l: (ok[l].sum(), -l)); L = np.array([r["longer"] for r in rows]); t = np.array([r["d"] > 0 for r in rows])
        c0 = np.array([r["ctc"] > 0 for r in rows]); l0 = np.array([r["lm"] > 0 for r in rows])
        f = lambda v: f"{v.mean():.1%}（{int(v.sum())}/{len(v)}。長い方が正解 {v[L].mean():.0%}、短い方が正解 {v[~L].mean():.0%}）"  # noqa: E731
        plus, minus = int((cv & ~ok[0.0]).sum()), int((~cv & ok[0.0]).sum())
        out = [f"読み取り部だけ {f(c0)}", f"言語モデルだけ {f(l0)}", f"今まで通り（λ=0） {f(ok[0.0])}", f"時間だけ {f(t)}", f"時間を足す（λ はほかの組で選ぶ） {f(cv)}",
               f"足す − 今まで通り：+{plus}／−{minus}、p={mcnemar(plus, minus):.4f}", "λ ごと（参考）：" + "、".join(f"{l:g}→{ok[l].mean():.1%}" for l in LAMS), f"全部の組で選んだ λ：{lam:g}", f"組ごとに選ばれた λ：{dict(collections.Counter(pick.values()))}"]
        print(f"== {tag}（線 {len(rows)}、組 {len(pids)}）"); print("\n".join("  " + o for o in out))
        res[tag] = {"lam": lam, "summary": out, "rows": [{k: v for k, v in r.items() if k != "k"} for r in rows]}
    (OUT / "words.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); return 0


def items80() -> list[dict]:
    import data
    return data.load(("m2", "c1", "s40"))


def items100() -> list[dict]:
    import new_run
    return new_run.load()


def decode_to(items, path: Path) -> None:
    import data, decode, eval_llm
    from swipe_llm import pad_feats
    if path.exists(): print("出力があるので飛ばす", path.name); return
    torch.set_num_threads(4); model, tok = eval_llm.load(S, "cpu", encoder=C); tmp = path.with_suffix(".tmp"); LP = {}
    with tmp.open("w", encoding="utf-8") as f:
        for it in items:
            F = [featurize(s) for s in data.for_ours(it)]; c = decode.beam_decode(model, tok, F, "cpu", beams=8, alpha=ALPHA, nbest=8)
            with torch.no_grad(): lp, ol = model.encoder(*pad_feats(F))
            for j in range(len(F)): LP[f"{it['id']}|{j}"] = lp[j, :int(ol[j])].float().numpy()
            f.write(json.dumps({"id": it["id"], "set": it["set"], "cands": c}, ensure_ascii=False) + "\n"); f.flush()
    np.savez_compressed(path.with_suffix(".npz"), **LP); tmp.rename(path); print("出した", path.name, len(items), flush=True)


def split_spell(lps: list[np.ndarray], g: str) -> list[str]:
    """綴り g を、読み取り部の答えに沿って（CTC の最もよい道すじ）、線ごとの綴りに分ける。"""
    gap = np.full((1, lps[0].shape[1]), GAP); gap[0, 0] = 0.; rows, own = [], []
    for j, lp in enumerate(lps):
        if j: rows.append(gap); own.append([-1])
        rows.append(lp); own.append([j] * len(lp))
    lp = np.concatenate(rows).astype(float); own = np.concatenate(own); lab = [0]
    for c in g: lab += [SYM2ID[c], 0]
    lab = np.array(lab); m = len(lab); T = len(lp); V = np.full(m, -np.inf); V[0] = lp[0, 0]; V[1] = lp[0, lab[1]]; B = np.zeros((T, m), np.int8)
    skip = np.zeros(m, bool); skip[3::2] = lab[3::2] != lab[1:-2:2]
    for t in range(1, T):
        c1 = np.concatenate([[-np.inf], V[:-1]]); c2 = np.where(skip, np.concatenate([[-np.inf, -np.inf], V[:-2]]), -np.inf); A = np.stack([V, c1, c2]); B[t] = A.argmax(0); V = A.max(0) + lp[t, lab]
    s = m - 1 if V[m - 1] >= V[m - 2] else m - 2; first = {}
    for t in range(T - 1, -1, -1):
        if s % 2: first[s // 2] = t
        s -= int(B[t, s]) if t else 0
    out = [""] * len(lps)
    for i, c in enumerate(g):
        j = own[first[i]] if i in first else -1
        out[j if j >= 0 else 0] += c
    return out


def rescore() -> int:
    import data
    from decode import CTCGuide
    from eval_stitch import lines
    from score import edit, kata, mcnemar
    lam = json.loads((OUT / "words.json").read_text(encoding="utf-8"))["追加学習の前"]["lam"]; print("λ", lam)
    W = [json.loads(l) for l in (HERE.parent / "webapp/data/traces/P01.jsonl").open(encoding="utf-8")]
    W = [r for r in W if r["phase"] == "trial" and r["status"] == "accepted" and r.get("task") != "sentences"]; hb = lambda x: kr(to_hiragana(x), "hepburn")  # noqa: E731
    JG = {"練習文の線（主）": Judge([(P, hb(k)) for s, _, k, P in lines() if s == "続けて・練習文"]), "単語の線（参考）": Judge([(r["points"], hb(r["reading"])) for r in W])}
    res = {"lam": lam, "judge_n": {k: v.n for k, v in JG.items()}}; print("判定器の学習（重なる, ほか）", res["judge_n"])
    for name, items in (("前の 80 文", items80), ("新しい 100 文", items100)):
        path = OUT / ("cands80.jsonl" if "80" in name else "cands100.jsonl")
        if not path.exists(): print("候補がない", path.name); continue
        I = {i["id"]: i for i in items()}; LP = np.load(path.with_suffix(".npz")); R = []
        for r in map(json.loads, path.open(encoding="utf-8")):
            it = I[r["id"]]; st = data.for_ours(it); lps = [LP[f"{r['id']}|{j}"] for j in range(len(st))]; full = CTCGuide(lps).ctc.full; gold = kata(it["reading"]); e = {"id": r["id"], "set": r["set"], "gold": gold, "n": len(gold), "c": []}
            for c in r["cands"]:
                try: g = best_spell(c["reading"], full)
                except KeyError: g = None
                sp = split_spell(lps, g) if g else []; e["c"].append({"r": kata(c["reading"]), "s": c["surface"], "total": c["total"], **{k: sum(J.D(P, q) for P, q in zip(st, sp) if q) for k, J in JG.items()}})
            R.append(e)
        N = sum(e["n"] for e in R); pick = lambda e, k, l: max(e["c"], key=lambda c: c["total"] + l * c.get(k, 0.))  # noqa: E731
        base = [e["c"][0] for e in R]; b = np.array([c["r"] == e["gold"] for c, e in zip(base, R)]); orc = sum(any(c["r"] == e["gold"] for c in e["c"]) for e in R)
        out = [f"今まで通り：読み {b.sum()}/{len(R)}、文字の誤り {sum(edit(c['r'], e['gold']) for c, e in zip(base, R)) / N:.1%}（候補 8 つの中に正解がある文 {orc}）"]
        for k in JG:
            for l in dict.fromkeys((lam, *LAMS[1:])):
                q = [pick(e, k, l) for e in R]; a = np.array([c["r"] == e["gold"] for c, e in zip(q, R)]); p, m = int((a & ~b).sum()), int((~a & b).sum())
                out.append(f"{k} λ={l:g}{'（決めた値）' if l == lam else '（参考）'}：読み {a.sum()}、+{p}／−{m}、p={mcnemar(p, m):.3f}、文字の誤り {sum(edit(c['r'], e['gold']) for c, e in zip(q, R)) / N:.1%}、選び直した文 {sum(c is not d for c, d in zip(q, base))}")
        print(f"== {name}"); print("\n".join("  " + o for o in out)); res[name] = {"summary": out, "rows": R}
    (OUT / "rescore.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); return 0


if __name__ == "__main__":
    a = sys.argv[1]
    sys.exit(words() if a == "words" else rescore() if a == "rescore" else decode_to(*((items80(), OUT / "cands80.jsonl") if a == "decode80" else (items100(), OUT / "cands100.jsonl"))) or 0)
