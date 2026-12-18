"""事前検証の結果を表と図にまとめる。

  python report_precheck.py   → results/precheck_summary.md, results/precheck_alignment.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / "results"
plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]


def j(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def main():
    lines = ["# なぞり→文モデル 事前検証の結果（研究計画書 15.8）", ""]
    enc = j("encoder_real.json")
    rows = [("CTC＋頻度（旧・重複を縮めて学習、止まりなし）※", 0.668, 0.453, None),
            ("方法A：止まりの比で並べ替え（P01 での試作）※", 0.747, 0.598, 0.624)]
    if enc:
        for cond, label in (("dwell", "新しい読み取り部＋辞書（止まりあり）"), ("no_dwell", "同・止まりの特徴を消した入力")):
            c = enc[cond]
            rows.append((label, c["全体"]["top1"], c["組:pair"]["top1"], c["組の2語で選ぶ"]["acc"]))
    for name, label in (("llm_s2_small_eval.json", "なぞり→文 zenz-small 段階②（つなぎ部だけ）"),
                        ("llm_s3_small_eval.json", "なぞり→文 zenz-small 段階③（＋LoRA）"),
                        ("llm_s3_small_hybrid_eval.json", "混合型 zenz-small 段階③（＋CTC のローマ字）"),
                        ("llm_s3_small_long_eval.json", "なぞり→文 zenz-small 段階③＋長い文も学習"),
                        ("llm_s3_xsmall_eval.json", "なぞり→文 zenz-xsmall 段階③（＋LoRA）")):
        e = j(name)
        if not e:
            continue
        for mode, suffix in (("dwell", ""), ("no_dwell_feat", "・止まりの特徴を消した入力")):
            o = e["real_P01"][mode]
            rows.append((label + suffix, o["all"], o["pair"], o["forced_balanced"]))
    for name, label in (("llm_s3_small_rescore.json", "辞書の上位20語をなぞり→文 zenz-small 段階③で採点"),
                        ("llm_s3_small_long_rescore.json", "辞書の上位20語をなぞり→文（長い文も学習）で採点")):
        e = j(name)
        if e:
            o = e["dwell"]["llm"]
            rows.append((label, o["all"], o["pair"], o["forced_balanced"]))
            o = e["dwell"]["ctc+llm"]
            rows.append((label.replace("で採点", f"＋CTC で採点（重み {e['w']}、合成で決定）"), o["all"], o["pair"], o["forced_balanced"]))
    lines += ["## P01 の実データ（単語モード 217 回、うち最小対 117 回）", "",
              "| 手法 | 全体の1位 | 最小対の1位 | 組の2語で選ぶ |", "|---|---|---|---|"]
    for label, a, p, f in rows:
        lines.append(f"| {label} | {pct(a)} | {pct(p)} | {pct(f)} |")
    lines += ["", "※ 以前のセッションでの値（同じ 217 回・117 回）。なぞり→文モデルは辞書を使わない（語彙の外も出せる）ので、",
              "辞書つきの手法より不利な条件。「組の2語で選ぶ」は、なぞり→文では組の長い方が正解の回と短い方が正解の回の",
              "正解率の平均（尤度の合計は短い語に有利なため）。", ""]

    for name, label in (("llm_s3_small_eval.json", "zenz-small 段階③"), ("llm_s3_small_hybrid_eval.json", "混合型 zenz-small 段階③"),
                        ("llm_s3_small_long_eval.json", "zenz-small 段階③＋長い文も学習"),
                        ("llm_s3_xsmall_eval.json", "zenz-xsmall 段階③")):
        e = j(name)
        if not e or "synth" not in e:
            continue
        lines += [f"## 合成の評価用の文（学習に使っていない 800 文）：{label}", "",
                  "| 軌跡の止まり／入力 | 読みの一致 | 文の一致 | 読みの文字誤り率 | 最小対を含む文 | うち組の相手に取り違え | 一般の文 |",
                  "|---|---|---|---|---|---|---|"]
        names = {"mixed/dwell": "いつもの合成／止まりあり", "mixed/no_dwell_feat": "いつもの合成／止まりの特徴を消す",
                 "no_dwell_synth/dwell": "止まらない合成", "always_pause/dwell": "必ず止まる合成"}
        for k, lab in names.items():
            o = e["synth"].get(k)
            if o:
                lines.append(f"| {lab} | {pct(o['read_exact'])} | {pct(o['surf_exact'])} | {o['read_cer']:.3f} | "
                             f"{pct(o['pair_acc'])} | {pct(o['pair_swap_rate'])} | {pct(o['general_acc'])} |")
        s = e["synth"]["swap_input"]
        lines += ["", f"別の文の軌跡を入れたとき：入れた軌跡の文に一致 {pct(s['matches_input_sentence'])}、"
                      f"元の文に一致 {pct(s['matches_original_slot'])}（{s['n']} 文）", ""]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, label in (("llm_s2_small_history.json", "段階② small"), ("llm_s3_small_history.json", "段階③ small")):
        h = j(name)
        if not h:
            continue
        pts = [(x["step"], x["read_acc"]) for x in h if "read_acc" in x]
        off = 0 if "s2" in name else max((x["step"] for x in (j("llm_s2_small_history.json") or [{"step": 0}])), default=0)
        ax.plot([s + off for s, _ in pts], [a for _, a in pts], label=label)
    ax.set_xlabel("学習ステップ"); ax.set_ylabel("読みの次トークン正解率（学習中）")
    ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(R / "precheck_alignment.png", dpi=150)
    lines += ["## 整合（読みの部分の次トークン正解率の推移）", "", "![](precheck_alignment.png)", ""]
    (R / "precheck_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
