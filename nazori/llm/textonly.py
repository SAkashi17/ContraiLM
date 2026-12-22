"""アブレーション「言語モデルに文字列だけを渡す」（2026-12-20）。決め方は results/ablation/決め方.md。

ContraiLM は、読み取り部の中の連続した値（つなぎ部を通したベクトル）を言語モデルに入れる。
この形では、それを入れず、読み取り部が出した文字列（CTC の貪欲解のローマ字。線ごとに空白で区切る）だけを入れる。
  入力 ＝ [先頭の記号][文脈の記号][ローマ字の文字列][プロンプト] → 出力 ＝ 読み・区切り・文（ContraiLM と同じ）
線の情報は、復号のときの CTC の点（α）からだけ入る。

使い方：build_model の直後、apply_lead の前に apply_text_only(model) を呼ぶ（train_llm.py --text_only、load_any）。
既存の呼び出し（学習・貪欲法・採点・decode.py・decode2.py）は「hybrid なら文字列を渡す」形なので、hybrid を立てて文字列を渡させ、
prefix で線のベクトルを捨てる。学習で文字列を抜く確率（P_DROP_CTC）は 0 にする（抜くと入力が空になるため）。
"""

from __future__ import annotations

import torch

import swipe_llm


def apply_text_only(model) -> None:
    if getattr(model, "text_only", False):
        raise RuntimeError("すでに文字列だけの形にしてある")
    if getattr(model, "lead_ids", None) is not None:
        raise RuntimeError("apply_text_only は apply_lead の前に呼ぶ")
    model.hybrid = True                # 呼び出し側に、CTC の貪欲解の文字列を作って渡させる
    model.text_only = True
    swipe_llm.P_DROP_CTC = 0.0         # 学習中に文字列を抜かない

    def prefix(strokes, text_ids=None):
        if not text_ids:
            raise ValueError("文字列だけの形なのに、文字列が渡されていない")
        dev = strokes[0].device if len(strokes) else model.sep.device
        parts = [model.wte(torch.tensor(text_ids, dtype=torch.long, device=dev))]
        if model.prompt_ids:
            parts.append(model.wte(torch.tensor(model.prompt_ids, dtype=torch.long, device=dev)))
        return torch.cat(parts, 0)

    model.prefix = prefix


def load_any(ckpt, encoder, device: str = "cpu"):
    """train_llm.py の重み（文字列だけの形でも、ふつうの形でも）を読む。encoder は読み取り部の .pt。"""
    from projnorm import apply_lead
    from swipe_llm import build_model
    ck = torch.load(ckpt, map_location="cpu")
    a = ck.get("args") or {}
    model, tok = build_model(encoder, ck["size"], lora=bool(ck.get("lora", True)), r=ck.get("lora_r", 16), grad_ckpt=False)
    if a.get("text_only"):
        apply_text_only(model)
    apply_lead(model, a.get("lead", "none"))
    miss = model.load_state_dict(ck["trainable"], strict=False)
    assert not miss.unexpected_keys, miss.unexpected_keys[:3]
    model.to(device).eval()
    return model, tok, ck
