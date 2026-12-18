"""P01 の実データで追加学習した読み取り部（finetune_real.py）を、追加学習の前と比べてまとめる。

  単語モード（217 語、文節で追加学習した *_rc を測る）
    ・辞書ありの 1位、最小対、組の2語の判定（重なる語が正解の回・短い語が正解の回に分ける）
    ・「最小対かどうか」×「学習側の文節にその語が出てくるか」の 4 つに分けた内訳
    ・追加学習した 3 つの読み取り部どうしの差（対応のある正確検定）
  文節（157 個、単語モードで追加学習した *_rw を測る）
    ・辞書なしの綴りの一致。3 つの読み取り部どうしの差
  文章モード（40 文）
    ・*_rw を、学習済みのなぞり→文モデルに差し込んだ結果（eval_llm.py --encoder）を、差し込む前と比べる

  python compare_finetune.py   → results/finetune_compare.json, results/finetune_compare.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from compare_encoders import mcnemar, score  # noqa: E402
from compare_llm import sentences  # noqa: E402
from encoder import load_encoder  # noqa: E402
from eval_ctc import CTCLexiconDecoder  # noqa: E402
from finetune_real import items_of, lexicon_eval, predict  # noqa: E402
from lexicon import load_ja  # noqa: E402
from wordlist import PAIRS  # noqa: E402

R = HERE / "results"
ENC = [("encoder", "日本語の合成だけ"), ("enc_en_mix", "英語 → 英語＋日本語の合成"), ("enc_en_ft", "英語 → 日本語の合成だけ")]
LLM = [  # (読み取り部, なぞり→文モデル, 差し込む前の文章モードの結果)
    ("encoder", "llm_s3_small_long", "llm_s3_small_long_sentences_eval.json"),
    ("enc_en_mix", "llm_s3_small_enmix_long", "llm_s3_small_enmix_long_eval.json"),
    ("enc_en_ft", "llm_s3_small_enft_long", "llm_s3_small_enft_long_eval.json"),
]


def pct(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def mc(a, b):
    v = mcnemar(a, b)
    return f"+{v['only_new']}／−{v['only_base']}、p={v['p']:.3f}"


def main():
    words, chunks = items_of("words"), items_of("chunks")
    entries = load_ja(10000)
    index = {e.reading: i for i, e in enumerate(entries)}
    dec = CTCLexiconDecoder(entries, "raw", ("hepburn", "kunrei"))
    pair = np.array([it["row"]["pair_id"] is not None for it in words])
    long_side = []
    for it in words:
        r = it["row"]
        if r["pair_id"] is None:
            long_side.append(None); continue
        a, b, _ = PAIRS[r["pair_id"]]
        long_side.append(len(r["reading"]) > len(b if r["reading"] == a else a))
    chunk_readings = [it["reading"] for it in chunks]
    seen = np.array([any(it["reading"] in c for c in chunk_readings) for it in words])
    groups = [("最小対・文節に出る", pair & seen), ("最小対・文節に出ない", pair & ~seen), ("最小対以外・文節に出る", ~pair & seen), ("最小対以外・文節に出ない", ~pair & ~seen)]

    res = {"words": {}, "chunks": {}, "sentences": {}}
    W, C = {}, {}                                                           # 試行ごとの正誤
    lines = ["# 少量の実データ（P01）での追加学習の結果", "",
             f"## 単語モード（{len(words)} 語）。文章モードの文節 {len(chunks)} 個で追加学習した読み取り部を測る", "",
             "| 読み取り部 | ステップ数 | 辞書なしの綴りの一致 | 辞書あり 全体 1位 | 最小対 1位 | 最小対以外 | 組の2語で選ぶ（重なる語・短い語） |", "|---|---|---|---|---|---|---|"]
    for stem, label in ENC:
        lam = json.loads((R / f"{stem}_real.json").read_text(encoding="utf-8"))["lambda"]
        ft = json.loads((R / f"{stem}_rc_finetune.json").read_text(encoding="utf-8"))
        for tag, name in (("before", stem), ("after", f"{stem}_rc")):
            model = load_encoder(R / f"{name}.pt")
            preds, lps = predict(model, [it["traj"] for it in words], "cpu")
            ok, forced = lexicon_eval(lps, words, dec, index, lam)
            ex = score(preds, [it["golds"] for it in words])["_exact"]
            fl = [f for f, s in zip(forced, long_side) if s is True]; fs = [f for f, s in zip(forced, long_side) if s is False]
            W[name] = {"ok": ok, "forced": forced, "exact": ex}
            o = {"greedy_exact": pct(ex), "all": pct(ok), "pair": pct(np.array(ok)[pair]), "nonpair": pct(np.array(ok)[~pair]),
                 "forced_long": pct(fl), "forced_short": pct(fs), "forced_balanced": 0.5 * (pct(fl) + pct(fs)), "lambda": lam,
                 "groups": {g: {"n": int(m.sum()), "top1": pct(np.array(ok)[m])} for g, m in groups}}
            res["words"][name] = o
            lines.append(f"| {label}{'' if tag == 'before' else '　＋追加学習'} | {'—' if tag == 'before' else ft['steps']} | {o['greedy_exact']:.1%} | {o['all']:.1%} | {o['pair']:.1%} | "
                         f"{o['nonpair']:.1%} | {o['forced_balanced']:.1%}（{o['forced_long']:.0%}・{o['forced_short']:.0%}） |")
            print(lines[-1], flush=True)
    base = W["encoder"]
    lines += ["", "追加学習の前後の差（対応のある正確検定。＋は追加学習でだけ当たった回、−は前だけ当たっていた回）", "",
              "| 読み取り部 | 全体 1位 | 最小対 1位 | 組の2語で選ぶ | 重なる語が正解の回 | 短い語が正解の回 |", "|---|---|---|---|---|---|"]
    for stem, label in ENC:
        a, b = W[stem], W[f"{stem}_rc"]
        sel = lambda xs, m: [x for x, k in zip(xs, m) if k]                 # noqa: E731
        fl = [s is True for s in long_side]; fs = [s is False for s in long_side]
        row = {"all": mcnemar(a["ok"], b["ok"]), "pair": mcnemar(sel(a["ok"], pair), sel(b["ok"], pair)),
               "forced": mcnemar(sel(a["forced"], pair), sel(b["forced"], pair)),
               "forced_long": mcnemar(sel(a["forced"], fl), sel(b["forced"], fl)), "forced_short": mcnemar(sel(a["forced"], fs), sel(b["forced"], fs)),
               "vs_baseline": mcnemar(base["ok"], b["ok"]), "vs_baseline_pair": mcnemar(sel(base["ok"], pair), sel(b["ok"], pair))}
        res["words"][f"{stem}_rc"]["tests"] = row
        f = lambda v: f"+{v['only_new']}／−{v['only_base']}、p={v['p']:.3f}"    # noqa: E731
        lines.append(f"| {label} | {f(row['all'])} | {f(row['pair'])} | {f(row['forced'])} | {f(row['forced_long'])} | {f(row['forced_short'])} |")
    lines += ["", "語の種類ごとの 1位（追加学習の前 → 後）。「文節に出る」は、追加学習に使った文節の読みの中にその語の読みが含まれる語", "",
              "| 読み取り部 | " + " | ".join(f"{g}（{int(m.sum())} 回）" for g, m in groups) + " |", "|---|" + "---|" * len(groups)]
    for stem, label in ENC:
        cells = []
        for g, m in groups:
            a, b = np.array(W[stem]["ok"])[m], np.array(W[f"{stem}_rc"]["ok"])[m]
            cells.append(f"{a.mean():.0%} → {b.mean():.0%}（{mc(list(a), list(b))}）")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "追加学習した読み取り部どうしの差（全体 1位）", ""]
    for i in range(len(ENC)):
        for j in range(i + 1, len(ENC)):
            a, b = f"{ENC[i][0]}_rc", f"{ENC[j][0]}_rc"
            lines.append(f"- {ENC[i][1]} と {ENC[j][1]}: {mc(W[a]['ok'], W[b]['ok'])}（＋は後者だけ当たった回）")
    lines.append("- 追加学習の前の基準（日本語の合成だけ、66.8%）との差: " + "、".join(
        f"{label} {mc(base['ok'], W[f'{stem}_rc']['ok'])}" for stem, label in ENC))

    lines += ["", f"## 文節（{len(chunks)} 個）。単語モードの {len(words)} 語で追加学習した読み取り部を測る（辞書なし）", "",
              "| 読み取り部 | ステップ数 | 綴りの一致 | 文字誤り率 | 余分 | 抜け | 前後の差 |", "|---|---|---|---|---|---|---|"]
    for stem, label in ENC:
        ft = json.loads((R / f"{stem}_rw_finetune.json").read_text(encoding="utf-8"))
        g = ft["greedy"]
        preds, _ = predict(load_encoder(R / f"{stem}_rw.pt"), [it["traj"] for it in chunks], "cpu")
        C[stem] = score(preds, [it["golds"] for it in chunks])["_exact"]
        res["chunks"][stem] = {"steps": ft["steps"], "before": g["before"], "after": g["after"], "mcnemar": g["mcnemar"]}
        lines.append(f"| {label} | {ft['steps']} | {g['before']['exact']:.1%} → {g['after']['exact']:.1%} | {g['before']['cer']:.3f} → {g['after']['cer']:.3f} | "
                     f"{g['before']['extra']:.3f} → {g['after']['extra']:.3f} | {g['before']['missing']:.3f} → {g['after']['missing']:.3f} | "
                     f"+{g['mcnemar']['only_new']}／−{g['mcnemar']['only_base']}、p={g['mcnemar']['p']:.1e} |")
        print(lines[-1], flush=True)
    lines += ["", "追加学習した読み取り部どうしの差（綴りの一致）", ""]
    for i in range(len(ENC)):
        for j in range(i + 1, len(ENC)):
            lines.append(f"- {ENC[i][1]} と {ENC[j][1]}: {mc(C[ENC[i][0]], C[ENC[j][0]])}（＋は後者だけ当たった回）")

    lines += ["", "## 文章モード（40 文）。単語モードで追加学習した読み取り部を、学習済みのなぞり→文モデルに差し込む（つなぎ部と LoRA はそのまま）", "",
              "| なぞり→文モデル | 読みの一致 | 文の一致 | 読みの CER（平均） | 読みの一致の差 | CER が下がった文／上がった文 |", "|---|---|---|---|---|---|"]
    out = []
    for stem, llm, before in LLM:
        a, b = sentences(R / before), sentences(R / f"{llm}__{stem}_rw_sentences_eval.json")
        ids = sorted(a)
        lower = [b[i]["cer"] < a[i]["cer"] for i in ids]; higher = [b[i]["cer"] > a[i]["cer"] for i in ids]
        o = {t: {"read_exact": pct([s[i]["exact"] for i in ids]), "surf_exact": pct([s[i]["surf"] for i in ids]), "read_cer": pct([s[i]["cer"] for i in ids])}
             for t, s in (("before", a), ("after", b))}
        o["exact_test"] = mcnemar([a[i]["exact"] for i in ids], [b[i]["exact"] for i in ids])
        o["cer_lower"], o["cer_higher"], o["sign_p"] = int(sum(lower)), int(sum(higher)), mcnemar(higher, lower)["p"]
        o["correct_after"] = [b[i]["gold"] for i in ids if b[i]["exact"]]
        res["sentences"][stem] = o
        label = dict(ENC)[stem]
        lines.append(f"| {label} | {o['before']['read_exact']:.1%} → {o['after']['read_exact']:.1%} | {o['before']['surf_exact']:.1%} → {o['after']['surf_exact']:.1%} | "
                     f"{o['before']['read_cer']:.3f} → {o['after']['read_cer']:.3f} | +{o['exact_test']['only_new']}／−{o['exact_test']['only_base']}、p={o['exact_test']['p']:.3f} | "
                     f"{o['cer_lower']}／{o['cer_higher']}（p={o['sign_p']:.4f}） |")
        print(lines[-1], flush=True)
        out.append((label, ids, a, b))
    lines += ["", "差し込んだ後どうしの差（読みの一致。＋は後者だけ当たった文）", ""]
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            ids = out[i][1]
            lines.append(f"- {out[i][0]} と {out[j][0]}: {mc([out[i][3][k]['exact'] for k in ids], [out[j][3][k]['exact'] for k in ids])}")
    for label, ids, a, b in out:
        lines += ["", f"文ごとの出力（{label}。正解 → 差し込む前 ／ 差し込んだ後）", ""]
        lines += [f"- {'○' if b[i]['exact'] else '　'} {a[i]['gold']} → {a[i]['pred']} ／ {b[i]['pred']}" for i in ids]
    (R / "finetune_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (R / "finetune_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("書き出し:", R / "finetune_compare.md")


if __name__ == "__main__":
    main()
