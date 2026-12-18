"""前の文（入力欄の、カーソルより前にある文）をモデルに渡す。決め方は results/ctx/決め方.md。2026-12-18
並びは [U+EE02][前の文][なぞり…][U+EE00] 読み U+EE01 文 </s>（zenz の「文脈つき」の形。前の文がなければ、これまでとまったく同じ）。
前の文は、目標の列の先頭に負の番号で入れて運ぶ（学習の例の受け渡しを変えないため）。"""
import re
import torch

MAX_CHARS = 30
clean = lambda t: re.sub(r"\s+", "", t or "")[-MAX_CHARS:]
hide = lambda ids: [-i - 10 for i in ids]


class Feats(list):
    """候補の文の線。前の文も一緒に持つ。"""
    ctx = None


def ctx_ids(tok, text: str) -> list[int]:
    t = clean(text); return tok(t, add_special_tokens=False).input_ids if t else []


def install(model) -> None:
    """model.prefix に前の文を足す。どの文のものかは、model.ctx_queue（1 文に 1 つ、順に使う）か、model.ctx_fixed（ずっと同じ）で決める。"""
    if hasattr(model, "ctx_queue"): return
    base, build, n = model.prefix, model.build, len(model.lead_ids); model.ctx_queue, model.ctx_fixed = [], None

    def prefix(strokes, text_ids=None):
        p = base(strokes, text_ids); c = model.ctx_queue.pop(0) if model.ctx_queue else model.ctx_fixed
        return torch.cat([p[:n], model.wte(torch.tensor(c, device=p.device)).to(p.dtype), p[n:]], 0) if c else p

    def build_ctx(x, lens, counts, targets):
        model.ctx_queue = [[-i - 10 for i in t if i < 0] for t in targets]
        out = build(x, lens, counts, [[i for i in t if i >= 0] for t in targets]); assert not model.ctx_queue; return out
    model.prefix, model.build = prefix, build_ctx
