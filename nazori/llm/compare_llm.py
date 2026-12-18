"""読み取り部を入れ替えて学習し直した なぞり→文モデル を、P01 の実データで比べる。

  単語モード（217 語）: CTC＋辞書 の上位 K 語を、CTC の点数 ＋ w × なぞり→文モデルの点数 で並べ直す。
    ・w は合成の単語では決まらない（合成では 1位が 95% 前後で頭打ちになり、どの w でも差が出ない）。
      そこで、前回のモデルで決めてあった w = 0.25 に固定した結果を主に見る。w ごとの値は参考に出す。
      （P01 の中で w を選ぶ交差検証は使わない。w ごとの差が 1〜2 語しかないと、抜いた語で外れる w が選ばれやすく、
        どの w よりも低い値になる。1語抜きで試すと enmix は 63.1% になった。別の参加者のデータが集まったら、人を分けて w を決める。）
    ・基準（合成だけの読み取り部の CTC＋辞書）との差は、対応のある正確検定（McNemar）で見る。
  文章モード（40 文）: eval_llm.py が書き出した文ごとの出力から、読みの一致と文字の誤り率（CER）を比べる。

  python compare_llm.py   → results/llm_compare.json, results/llm_compare.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from compare_encoders import mcnemar  # noqa: E402
from eval_llm import cer, load  # noqa: E402
from swipe_llm import resolve_encoder  # noqa: E402
from eval_rescore import K, PAIRS, CTCLexiconDecoder, candidates_scores, load_encoder, load_ja, load_trials, logprobs  # noqa: E402

R = HERE / "results"
MODELS = [  # (表示名, 読み取り部の説明, なぞり→文モデル, 文章モードの結果)
    ("base", "日本語の合成だけ", "llm_s3_small_long.pt", "llm_s3_small_long_sentences_eval.json"),
    ("enmix", "英語 → 英語＋日本語の合成", "llm_s3_small_enmix_long.pt", "llm_s3_small_enmix_long_eval.json"),
    ("enft", "英語 → 日本語の合成だけ", "llm_s3_small_enft_long.pt", "llm_s3_small_enft_long_eval.json"),
]
W_GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
W_FIXED = 0.25


def word_rows(ckpt: Path, entries, index, dec, trials, trajs):
    """各試行の（候補, CTC の点数, なぞり→文モデルの点数, 正解の番号, 組の相手の番号, 長い方が正解か）。"""
    enc_path = resolve_encoder(torch.load(ckpt, map_location="cpu")["encoder"])
    enc = load_encoder(enc_path)
    real = R / ("encoder_real.json" if enc_path.stem == "encoder" else f"{enc_path.stem}_real.json")
    lam = json.loads(real.read_text(encoding="utf-8"))["lambda"]
    model, tok = load(ckpt, "cpu")
    rows = []
    for r, t, lp in zip(trials, trajs, logprobs(enc, trajs)):
        c, b, s = candidates_scores(dec, model, tok, t, lp, lam, "cpu")
        g = index.get(r["reading"], -1)
        oi, long_side = -1, None
        if r["pair_id"] is not None:
            a, bb, _ = PAIRS[r["pair_id"]]
            other = bb if r["reading"] == a else a
            oi = index.get(other, -1); long_side = len(r["reading"]) > len(other)
        rows.append({"c": np.asarray(c), "b": np.asarray(b, dtype=float), "s": np.asarray(s, dtype=float),
                     "g": g, "other": oi, "long": long_side, "reading": r["reading"], "pair": r["pair_id"] is not None})
    return rows, lam


def judge(rows, w) -> dict:
    """重み w（None はなぞり→文モデルだけ）での、試行ごとの正誤と、組の2語の勝ち負け。"""
    ok, forced = [], []
    for x in rows:
        sc = x["s"] if w is None else x["b"] + w * x["s"]
        ok.append(bool(x["c"][int(np.argmax(sc))] == x["g"]))
        pos = {int(ci): k for k, ci in enumerate(x["c"])}
        forced.append(bool(sc[pos[x["g"]]] > sc[pos[x["other"]]]) if x["pair"] and x["g"] in pos and x["other"] in pos else None)
    return {"ok": ok, "forced": forced}


def summary(rows, j) -> dict:
    ok = np.array(j["ok"]); pair = np.array([x["pair"] for x in rows])
    fl = [f for f, x in zip(j["forced"], rows) if f is not None and x["long"]]
    fs = [f for f, x in zip(j["forced"], rows) if f is not None and not x["long"]]
    o = {"all": float(ok.mean()), "pair": float(ok[pair].mean()), "nonpair": float(ok[~pair].mean()),
         "forced_long": float(np.mean(fl)), "forced_short": float(np.mean(fs))}
    o["forced_balanced"] = 0.5 * (o["forced_long"] + o["forced_short"])
    return o


def sentences(path: Path) -> dict:
    ex = json.loads(path.read_text(encoding="utf-8"))["real_sentences"]["examples"]
    return {e["id"]: {"exact": e["gold_reading"] == e["pred_reading"], "surf": e["gold_surface"] == e["pred_surface"],
                      "cer": cer(e["pred_reading"], e["gold_reading"]), "gold": e["gold_surface"], "pred": e["pred_surface"]} for e in ex}


def main():
    torch.set_num_threads(6)
    entries = load_ja(10000)
    index = {e.reading: i for i, e in enumerate(entries)}
    dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
    trials = load_trials()
    trajs = [np.asarray(r["points"], dtype=float) for r in trials]
    res = {"n_words": len(trials), "K": K, "w_fixed": W_FIXED, "w_grid": W_GRID, "words": {}, "sentences": {}}
    base_ok = None
    lines = ["# なぞり→文モデルの比較（読み取り部を入れ替えて学習し直した結果、P01）", "",
             f"## 単語モード（{len(trials)} 語、辞書の上位 {K} 語を並べ直す）", "",
             "| 読み取り部 | 方式 | 全体 1位 | 最小対 1位 | 最小対以外 | 組の2語で選ぶ（長・短） | 基準との差：全体（だけ正解 新／基準、p） | 基準との差：最小対 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, label, ckpt, _ in MODELS:
        rows, lam = word_rows(R / ckpt, entries, index, dec, trials, trajs)
        methods = {"ctc": judge(rows, 0.0), "llm": judge(rows, None), f"ctc+llm w={W_FIXED}": judge(rows, W_FIXED)}
        if base_ok is None:
            base_ok = methods["ctc"]["ok"]                                # 基準：合成だけの読み取り部の CTC＋辞書
        res["words"][name] = {"lambda": lam, "methods": {}, "by_w": {str(w): summary(rows, judge(rows, w)) for w in W_GRID}}
        for m, j in methods.items():
            o = summary(rows, j); o["vs_base"] = mcnemar(base_ok, j["ok"])
            o["vs_base_pair"] = mcnemar([a for a, x in zip(base_ok, rows) if x["pair"]], [a for a, x in zip(j["ok"], rows) if x["pair"]])
            res["words"][name]["methods"][m] = o
            v, vp = o["vs_base"], o["vs_base_pair"]
            lines.append(f"| {label} | {m} | {o['all']:.1%} | {o['pair']:.1%} | {o['nonpair']:.1%} | {o['forced_balanced']:.1%}"
                         f"（{o['forced_long']:.0%}・{o['forced_short']:.0%}） | +{v['only_new']}／−{v['only_base']}、p={v['p']:.3f} | +{vp['only_new']}／−{vp['only_base']}、p={vp['p']:.3f} |")
            print(lines[-1], flush=True)
    lines += ["", "基準は、日本語の合成だけの読み取り部の ctc（CTC＋辞書）。p は対応のある正確検定（McNemar）。", "",
              "w ごとの全体 1位／最小対 1位（参考。P01 を見て w を選ぶのは後知恵なので、主な結果には使わない）", "",
              "| 読み取り部 | " + " | ".join(f"w={w}" for w in W_GRID) + " |", "|---|" + "---|" * len(W_GRID)]
    for name, label, _, _ in MODELS:
        bw = res["words"][name]["by_w"]
        lines.append(f"| {label} | " + " | ".join(f"{bw[str(w)]['all']:.1%}／{bw[str(w)]['pair']:.1%}" for w in W_GRID) + " |")

    sent = {name: sentences(R / f) for name, _, _, f in MODELS}
    ids = sorted(sent["base"])
    lines += ["", f"## 文章モード（{len(ids)} 文、文をまとめて入れる）", "",
              "| 読み取り部 | 読みの一致 | 文の一致 | 読みの CER（平均） | 基準より CER が低い文／高い文（p） |", "|---|---|---|---|---|"]
    for name, label, _, _ in MODELS:
        s = sent[name]
        better = [s[i]["cer"] < sent["base"][i]["cer"] for i in ids]; worse = [s[i]["cer"] > sent["base"][i]["cer"] for i in ids]
        sign = mcnemar(worse, better)                                    # 符号検定（低い文＝新だけ良い、高い文＝基準だけ良い）
        o = {"read_exact": float(np.mean([s[i]["exact"] for i in ids])), "surf_exact": float(np.mean([s[i]["surf"] for i in ids])),
             "read_cer": float(np.mean([s[i]["cer"] for i in ids])), "cer_lower": int(sum(better)), "cer_higher": int(sum(worse)), "sign_p": sign["p"],
             "exact_vs_base": mcnemar([sent["base"][i]["exact"] for i in ids], [s[i]["exact"] for i in ids])}
        res["sentences"][name] = o
        lines.append(f"| {label} | {o['read_exact']:.1%} | {o['surf_exact']:.1%} | {o['read_cer']:.3f} | "
                     + ("—" if name == "base" else f"{o['cer_lower']}／{o['cer_higher']}（p={o['sign_p']:.4f}）") + " |")
        print(lines[-1], flush=True)
    lines += ["", "文ごとの出力（正解 → 基準 ／ enmix ／ enft）", ""]
    for i in ids:
        lines.append(f"- {sent['base'][i]['gold']} → {sent['base'][i]['pred']} ／ {sent['enmix'][i]['pred']} ／ {sent['enft'][i]['pred']}")
    (R / "llm_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (R / "llm_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("書き出し:", R / "llm_compare.md")


if __name__ == "__main__":
    main()
