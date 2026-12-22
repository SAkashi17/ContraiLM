"""アブレーション実験（2026-12-20）。決め方は results/ablation/決め方.md。
開発用の本物 180 文（nazori-ios/onphone/work/golden_real.json。X が 132 文を読めた線）だけで測る。最後の確かめ用の 100 文には触れない。

  python eval_ablation.py reader                 ① 軌跡認識のみ：読み取り部 EC1 の貪欲解（線ごと）をかなに直してつなぐ
  python eval_ablation.py kkc                    ② 軌跡認識＋従来のかな漢字変換：辞書の木で CTC を探す（線の中の文節の切れ目も探す）＋文節の 2-gram
  python eval_ablation.py lm <名前> <重み.pt> [--alpha 0.25] [--beams 16] [--encoder 読み取り部.pt]
                                                 ③ の 2 つ（Python の読み方、decode.beam_decode）。文字列だけの形も読める（textonly.py）
  python eval_ablation.py notime_golden          ④ 用：線の時刻を「一定の速さ」に付け直した 180 文（止まりの特徴が 0、止まった点の複製なし）
  python eval_ablation.py reader_bin <読み取り部.pt> <出力フォルダ>
                                                 ④ 用：X（Mall_EC1）の reader.bin の読み取り部だけを入れ替える（つなぎ部・言語モデルは X のまま）
  python eval_ablation.py table                  results/ablation/結果.md にまとめる
文ごとの正誤は results/ablation/hits_<名前>.json。iPhone 版の読み方（Swift）の出力は nazori-ios/onphone/work/ablation/<名前>.json。

最後の確かめ（新しい 100 文＋短い言葉 50）でも参考に同じ表を作る（2026-12-20 に決め方へ書き足し）。そのときだけ、
環境変数 ABL_GOLD・ABL_GOLD_NOTIME・ABL_OUT・ABL_SWIFT で読む線と書く場所を替える（run_final_ablation.sh）。既定は今まで通り。
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import shutil
import struct
import sys
import time
from math import comb
from pathlib import Path

import jaconv
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common"), str(HERE.parent / "decoder")]
ONP = HERE.parents[1] / "nazori-ios/onphone"
GOLD = Path(os.environ.get("ABL_GOLD", ONP / "work/golden_real.json"))
GOLD_NOTIME = Path(os.environ.get("ABL_GOLD_NOTIME", ONP / "work/golden_real_notime.json"))
SWIFT = Path(os.environ.get("ABL_SWIFT", ONP / "work/ablation"))
OUT = Path(os.environ.get("ABL_OUT", HERE / "results/ablation"))
FINAL = "ABL_GOLD" in os.environ                   # 最後の確かめの線で、参考の表を作るとき
ENC = HERE / "results/cv_enc_EC1_rw.pt"           # X の読み取り部
X_DIR = ONP / "work/models/Mall_EC1"
kata = jaconv.hira2kata


def gold() -> list[dict]:
    return json.load(open(GOLD, encoding="utf-8"))


def edit(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def save_hits(name: str, rows: dict, meta: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hits_{name}.json").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=0), encoding="utf-8")
    n = len(rows); ok = sum(r["ok"] for r in rows.values())
    ce = sum(r["edit"] for r in rows.values()) / sum(r["len"] for r in rows.values())
    print(f"{name}: 読みが全部合った文 {ok}/{n}、文字の誤り {ce:.1%}")


def row(pred: str | None, g: dict) -> dict:
    gk = kata(g["reading"]); pk = kata(pred or "")
    return {"ok": pk == gk, "pred": pk, "edit": edit(pk, gk), "len": len(gk)}


def lps(enc, strokes) -> list[np.ndarray]:
    from eval_encoder import logprobs
    with torch.no_grad():
        return [x.float().numpy() for x in logprobs(enc, [np.asarray(s, float) for s in strokes])]


# ---- ① 軌跡認識のみ
def greedy(lp: np.ndarray) -> str:
    from feats import SYMBOLS
    out, prev = [], 0
    for v in lp.argmax(-1).tolist():
        if v != prev and v != 0:
            out.append(SYMBOLS[v - 1])
        prev = v
    return "".join(out)


def to_kana_loose(s: str) -> str:
    """romaji_to_kana が直せないときは、直せる所まで直して残りはローマ字のまま（その文は誤りになる）。"""
    from eval_cascade import romaji_to_kana
    k = romaji_to_kana(s)
    if k is not None:
        return k
    for cut in range(len(s) - 1, 0, -1):
        k = romaji_to_kana(s[:cut])
        if k is not None:
            return k + s[cut:]
    return s


def cmd_reader(a):
    from encoder import load_encoder
    enc = load_encoder(Path(a.encoder)).eval()
    rows, t0 = {}, time.time()
    for g in gold():
        pred = "".join(to_kana_loose(greedy(lp)) for lp in lps(enc, g["strokes"]))
        rows[g["id"]] = row(pred, g)
    save_hits(a.name or "reader_only", rows, {"what": "軌跡認識のみ（CTC の貪欲解→かな）", "encoder": Path(a.encoder).name, "sec": time.time() - t0})


# ---- ② 軌跡認識＋従来のかな漢字変換（辞書の木 × CTC ＋ 文節の 2-gram）
class Lex:
    def __init__(self):
        from eval_cascade import build_lexicon
        from feats import SYM2ID
        entries, self.index, (self.big, self.ctx) = build_lexicon()
        self.read = [e.reading for e in entries]
        f = np.array([e.freq for e in entries], float); self.logp1 = np.log(f / f.sum())
        self.child: list[dict] = [{}]; self.words: list[list | None] = [None]
        for i, e in enumerate(entries):
            for k in ("hepburn", "kunrei"):
                s = e.spellings.get(k)
                if not s or any(c not in SYM2ID for c in s):
                    continue
                n = 0
                for c in s:
                    c = SYM2ID[c]; nx = self.child[n].get(c)
                    if nx is None:
                        nx = len(self.child); self.child.append({}); self.words.append(None); self.child[n][c] = nx
                    n = nx
                if self.words[n] is None:
                    self.words[n] = []
                if i not in self.words[n]:
                    self.words[n].append(i)
        print(f"辞書 {len(entries)} 文節、木の節 {len(self.child)}", flush=True)

    def lp_word(self, prev: str, w: int, b: float) -> float:
        p1 = math.exp(self.logp1[w])
        if b <= 0:
            return self.logp1[w]
        c = self.ctx.get(prev)
        p2 = self.big.get((prev, self.read[w]), 0) / c if c else 0.0
        return math.log(b * p2 + (1 - b) * p1)

    def covered(self, reading: str, max_len: int = 24) -> bool:
        """正解の読みを、辞書の文節だけで区切れるか（読みの上限の目安）。"""
        ok = [True] + [False] * len(reading)
        for i in range(len(reading)):
            if ok[i]:
                for j in range(i + 1, min(len(reading), i + max_len) + 1):
                    if reading[i:j] in self.index:
                        ok[j] = True
        return ok[-1]

    def stroke(self, lp: np.ndarray, lam: float, beam: int = 64, thr: float = -8.0, nbest: int = 20):
        """1 本の線 → [(CTC の対数尤度, 文節の番号の列)]。探す間の言葉の点は 1-gram（λ 倍）。線の終わりは文節の終わり。"""
        NEG = -1e30
        beams = {((), 0): [0.0, NEG, 0.0, 0]}            # (文節の列, 木の節) → [p_blank, p_nonblank, 言葉の点, 最後の記号]
        for t in range(len(lp)):
            row_ = lp[t]; cand = np.nonzero(row_ > thr)[0].tolist()
            new: dict = {}

            def add(key, pb, pnb, lm, last):
                cur = new.get(key)
                if cur is None:
                    new[key] = [pb, pnb, lm, last]
                else:
                    cur[0] = np.logaddexp(cur[0], pb); cur[1] = np.logaddexp(cur[1], pnb)
            for key, (pb, pnb, lm, last) in beams.items():
                tot = np.logaddexp(pb, pnb)
                add(key, tot + row_[0], NEG, lm, last)                      # 空白
                if last:
                    add(key, NEG, pnb + row_[last], lm, last)               # 同じ記号が続く
                words, node = key
                ends = self.words[node] if node else None
                for c in cand:
                    if c == 0:
                        continue
                    base = pb if c == last else tot
                    nx = self.child[node].get(c)
                    if nx is not None:
                        add((words, nx), NEG, base + row_[c], lm, c)
                    if ends:
                        nx0 = self.child[0].get(c)
                        if nx0 is not None:
                            for w in ends:
                                add((words + (w,), nx0), NEG, base + row_[c], lm + lam * self.logp1[w], c)
            beams = dict(heapq.nlargest(beam, new.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]) + kv[1][2]))
        out: dict = {}
        for (words, node), (pb, pnb, lm, last) in beams.items():
            for w in (self.words[node] or []) if node else []:
                ws = words + (w,)
                s = np.logaddexp(pb, pnb)
                if out.get(ws, (NEG,))[0] < s + lm + lam * self.logp1[w]:
                    out[ws] = (s + lm + lam * self.logp1[w], s)
        best = heapq.nlargest(nbest, out.items(), key=lambda kv: kv[1][0])
        return [(ll, ws) for ws, (_, ll) in best]

    def sentence(self, cands: list, lam: float, b: float, n: int = 20) -> list:
        beams = [(0.0, "", "")]
        for cs in cands:
            merged: dict = {}
            for s0, r0, prev in beams:
                for ll, ws in cs:
                    s, p, r = s0 + ll, prev, r0
                    for w in ws:
                        s += lam * self.lp_word(p, w, b); p = self.read[w]; r += p
                    if merged.get((r, p), (-1e30,))[0] < s:
                        merged[(r, p)] = (s,)
            beams = heapq.nlargest(n, [(v[0], k[0], k[1]) for k, v in merged.items()])
            if not beams:
                return []
        return beams


def cmd_kkc(a):
    from encoder import load_encoder
    enc = load_encoder(Path(a.encoder)).eval(); lex = Lex()
    rows, t0, cov = {}, time.time(), 0
    for k, g in enumerate(gold()):
        cands = [lex.stroke(lp, a.lam) for lp in lps(enc, g["strokes"])]
        res = lex.sentence(cands, a.lam, a.big)
        r = row(res[0][1] if res else "", g)
        r["in20"] = any(kata(x[1]) == kata(g["reading"]) for x in res)
        r["covered"] = lex.covered(g["reading"]); cov += r["covered"]
        rows[g["id"]] = r
        if k % 30 == 29:
            print(f"  {k + 1} 文 {time.time() - t0:.0f} 秒", flush=True)
    print(f"辞書の文節だけで区切れる正解 {cov}/{len(rows)}、候補 20 件に正解 {sum(r['in20'] for r in rows.values())}")
    save_hits(a.name or "kkc", rows, {"what": "軌跡認識＋従来のかな漢字変換（辞書の木 × CTC ＋ 文節の 2-gram）", "encoder": Path(a.encoder).name,
                                      "lam": a.lam, "big": a.big, "sec": time.time() - t0})


def cmd_kkc_tune(a):
    """② の重み（λ・2-gram の割合）を、監視用の合成 200 文（results/distill/dev.pkl）だけで決める。本物の 180 文は見ない。"""
    import pickle
    from encoder import load_encoder, pad_len
    from feats import FEAT_DIM
    enc = load_encoder(Path(a.encoder)).eval(); lex = Lex()
    items = pickle.load(open(HERE / "results/distill/dev.pkl", "rb"))
    L = []
    with torch.no_grad():
        for it in items:
            fs = it["feats"]; lens = torch.tensor([len(f) for f in fs]); x = torch.zeros(len(fs), pad_len(int(lens.max())), FEAT_DIM)
            for j, f in enumerate(fs):
                x[j, : len(f)] = torch.as_tensor(f)
            lp, ol = enc(x, lens); L.append([lp[j, : int(ol[j])].float().numpy() for j in range(len(fs))])
    res = {}
    for lam in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        C = [[lex.stroke(lp, lam) for lp in ls] for ls in L]
        for b in (0.0, 0.4, 0.7, 0.9):
            ok = e = n = 0
            for cs, it in zip(C, items):
                r = lex.sentence(cs, lam, b); pk = kata(r[0][1]) if r else ""; gk = kata(it["gold"][0])
                ok += pk == gk; e += edit(pk, gk); n += len(gk)
            res[(lam, b)] = (ok, -e / n); print(f"  λ {lam} b {b}: {ok}/{len(items)} 文字の誤り {e / n:.1%}", flush=True)
    best = max(res, key=lambda k: res[k])
    print("選んだ", best, res[best])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kkc_tune.json").write_text(json.dumps({"best": best, "grid": {f"{k[0]},{k[1]}": v for k, v in res.items()}}, indent=1), encoding="utf-8")


# ---- ③ 言語モデルの 2 つ（Python の読み方）
def cmd_lm(a):
    from decode import beam_decode
    from feats import featurize
    from textonly import load_any
    torch.set_num_threads(a.threads)
    model, tok, ck = load_any(Path(a.ckpt), Path(a.encoder), a.device)
    rows, t0 = {}, time.time()
    for k, g in enumerate(gold()):
        F = [featurize(np.asarray(s, float)) for s in g["strokes"]]
        with torch.no_grad():
            c = beam_decode(model, tok, F, a.device, beams=a.beams, alpha=a.alpha, nbest=a.beams)
        rows[g["id"]] = row(c[0]["reading"] if c else "", g)
        if k % 30 == 29:
            print(f"  {k + 1} 文 {time.time() - t0:.0f} 秒", flush=True)
    save_hits(a.name, rows, {"what": "Python の読み方（decode.beam_decode）", "ckpt": str(a.ckpt), "encoder": Path(a.encoder).name,
                             "text_only": bool((ck.get("args") or {}).get("text_only")), "alpha": a.alpha, "beams": a.beams, "sec": time.time() - t0})


# ---- ④ 用
def retime(points: list) -> list:
    """同じ道筋を一定の速さでなぞった時刻に付け直す。feats の止まりの特徴（中央値との比）がどの点でも 1（log で 0）になり、
    止まった点の複製もなくなる。終点にも、ほかの点と同じだけの滞在を足す（最後の点を同じ位置で 1 つ足す）。"""
    p = np.asarray(points, float)
    if len(p) < 2:
        return points
    seg = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1); cum = np.concatenate([[0.0], np.cumsum(seg)]); total = float(cum[-1])
    if total <= 0:
        return points
    from feats import SPACING
    n = max(3, int(total / SPACING) + 1); dt = 0.01                     # 格子の 1 区間に 0.01 秒（値そのものは効かない）
    t = cum / (total / (n - 1)) * dt
    q = np.concatenate([p[:, :2], t[:, None]], 1).tolist()
    q.append([q[-1][0], q[-1][1], q[-1][2] + dt])
    return q


def cmd_notime_golden(a):
    from feats import featurize
    G = gold(); worst = 0.0
    for g in G:
        new = [retime(s) for s in g["strokes"]]
        for s0, s1 in zip(g["strokes"], new):
            f0 = featurize(np.asarray(s0, float), no_dwell=True); f1 = featurize(np.asarray(s1, float), no_dwell=False)
            assert f0.shape == f1.shape, (g["id"], f0.shape, f1.shape)
            worst = max(worst, float(np.abs(f0 - f1).max()))
        g["strokes"] = new; g["feat0"] = []; g["lp0"] = []; g["prefix"] = []
    assert worst < 1e-4, worst
    GOLD_NOTIME.write_text(json.dumps(G, ensure_ascii=False), encoding="utf-8")
    print(f"書いた {GOLD_NOTIME.name}（{len(G)} 文）。止まりの特徴を消した入力とのずれの最大 {worst:.2e}")


def cmd_reader_bin(a):
    from encoder import load_encoder
    src = (X_DIR / "reader.bin").read_bytes(); hl = struct.unpack("<I", src[:4])[0]; head = json.loads(src[4:4 + hl])
    data = np.frombuffer(src[4 + hl:], dtype="<f4").copy()
    sd = load_encoder(Path(a.encoder)).state_dict(); done = 0
    for k, (off, shape) in head["tensors"].items():
        if not k.startswith("enc."):
            continue
        v = sd[k[4:]].detach().float().numpy()
        assert list(v.shape) == shape, (k, v.shape, shape)
        data[off:off + v.size] = v.ravel(); done += 1
    assert done == len(sd), ("読み取り部の重みの数が合わない", done, len(sd))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "reader.bin").write_bytes(src[:4 + hl] + data.astype("<f4").tobytes())
    for f in ("vocab.bin",):
        shutil.copy(X_DIR / f, out / f)
    if not (out / "model.gguf").exists():
        (out / "model.gguf").symlink_to(X_DIR / "model.gguf")
    (out / "作り方.txt").write_text(f"X（Mall_EC1）の reader.bin の読み取り部だけを {Path(a.encoder).name} に替えた（eval_ablation.py reader_bin）\n", encoding="utf-8")
    print("書いた", out, "入れ替えた重み", done)


# ---- 表
def mcnemar(a: list, b: list):
    p = sum(x and not y for x, y in zip(a, b)); m = sum(y and not x for x, y in zip(a, b)); n = p + m
    return p, m, (min(1.0, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n) if n else 1.0)


def load_rows(name: str) -> dict | None:
    p = OUT / f"hits_{name}.json"
    if p.exists():
        return json.load(open(p, encoding="utf-8"))["rows"]
    s = SWIFT / f"{name}.json"
    if not s.exists():
        return None
    G = {g["id"]: g for g in gold()}
    return {x["id"]: row(x["cands"][0][0] if x["cands"] else "", G[x["id"]]) for x in json.load(open(s))}


def cmd_table(a):
    ids_all = [g["id"] for g in gold()]
    if FINAL:                                       # 最後の確かめ：100 文（f）と短い言葉 50（w）を分けて、表を 2 つ作る
        parts = [(t, [i for i in ids_all if i.startswith(pre)]) for t, pre in (("新しい 100 文", "f"), ("短い言葉 50", "w"))]
        groups: dict = {}
    else:
        parts = [("", ids_all)]
        groups = {"文章モード 40（文節ごと）": "s40:", "一筆 20（c1）": "c1:", "離して続ける 20（m2）": "m2:", "新しい 100（12-16）": "new:"}
    text = ""
    for title, ids in parts:
        if ids:
            text += (f"## {title}\n\n" if title else "") + table_one(ids, groups) + ("\n" if title else "")
    print(text)
    if a.write:
        (OUT / "表.md").write_text(text, encoding="utf-8")


def table_one(ids: list, groups: dict) -> str:
    lines = [f"| 比較 | 中身 | 読みが全部合った文（{len(ids)}） | 文字の誤り | 相手 | 片方だけ合った文 | p |", "|---|---|---|---|---|---|---|"]
    spec = [("① 軌跡認識のみ", "reader_only", "X_full"), ("② 軌跡認識＋従来のかな漢字変換", "kkc", "X_full"),
            ("③ 言語モデルに文字列だけ", "lm_text", "lm_emb"), ("　（③の相手）同じ学習で軌跡の特徴あり", "lm_emb", None),
            ("④ 滞在時間なし", "X_notime", "X_time"), ("　（④の相手）同じ学習で滞在時間あり", "X_time", None),
            ("⑤ CTC の加点なし", "X_noctc", "X_full"), ("⑥ 現在の ContraiLM（X）", "X_full", None),
            ("参考：X で辞書なし", "X_nolex", "X_full"), ("参考：X で CTC の加点も辞書もなし", "X_noctc_nolex", "X_full"),
            ("参考：X の入力から時刻だけ消す（学習し直さない）", "X_input_notime", "X_full"),
            ("参考：③の出発点 R3_G（Python の読み方）", "lm_R3G", None),
            ("参考：③ 文字列だけ・CTC の加点なし", "lm_text_a0", "lm_emb_a0"), ("参考：③の相手・CTC の加点なし", "lm_emb_a0", None),
            ("参考：④ 種 6 で滞在時間なし", "X_notime_s6", "X_time_s6"), ("参考：④ 種 6 で滞在時間あり", "X_time_s6", None),
            ("参考：② 12-17 の重み（λ 2.0・割合 0.7）", "kkc_lam2_b07", "X_full")]
    per = ["", "| 名前 | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for label, name, vs in spec:
        r = load_rows(name)
        if r is None:
            if not FINAL:                           # 最後の確かめでは、測らないと決めた行は出さない
                lines.append(f"| {label} | `{name}` | （まだ） | | | | |")
            continue
        ok = [r[i]["ok"] for i in ids]
        ce = sum(r[i]["edit"] for i in ids) / sum(r[i]["len"] for i in ids)
        cmp_ = ["", "", ""]
        rv = load_rows(vs) if vs else None
        if rv is not None:
            p, m, pv = mcnemar(ok, [rv[i]["ok"] for i in ids]); cmp_ = [f"`{vs}`", f"+{p}／−{m}", f"{pv:.3g}"]
        lines.append(f"| {label} | `{name}` | {sum(ok)} | {ce:.1%} | " + " | ".join(cmp_) + " |")
        per.append(f"| `{name}` | " + " | ".join(str(sum(r[i]["ok"] for i in ids if i.startswith(pre))) for pre in groups.values()) + " |")
    return "\n".join(lines + (per if groups else [])) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("reader"); s.add_argument("--encoder", default=str(ENC)); s.add_argument("--name", default="")
    s = sub.add_parser("kkc"); s.add_argument("--encoder", default=str(ENC)); s.add_argument("--lam", type=float, default=2.0)
    s.add_argument("--big", type=float, default=0.7); s.add_argument("--name", default="")
    s = sub.add_parser("lm"); s.add_argument("name"); s.add_argument("ckpt"); s.add_argument("--encoder", default=str(ENC))
    s.add_argument("--alpha", type=float, default=0.25); s.add_argument("--beams", type=int, default=16)
    s.add_argument("--device", default="cpu"); s.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("kkc_tune"); s.add_argument("--encoder", default=str(ENC))
    sub.add_parser("notime_golden")
    s = sub.add_parser("reader_bin"); s.add_argument("encoder"); s.add_argument("out")
    s = sub.add_parser("table"); s.add_argument("--write", action="store_true")
    a = ap.parse_args()
    {"reader": cmd_reader, "kkc": cmd_kkc, "kkc_tune": cmd_kkc_tune, "lm": cmd_lm, "notime_golden": cmd_notime_golden, "reader_bin": cmd_reader_bin, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
