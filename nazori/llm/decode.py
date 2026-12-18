"""なぞり→文モデルの復号：候補を複数出す（ビーム探索）、読み取り部（CTC）の答えで暴走を抑える（研究計画書 15.2 (4)）。

  ・ビーム探索で、「読み＋漢字かな交じり文」の候補を上位 N 件出す（これまでは貪欲法で 1 件だけだった）。
  ・読みを書いている間、各候補の点数に「α × その読みの出だしが、なぞりに合っている度合い」を足す。
    度合いは、読み取り部の CTC から計算する、ローマ字の出だしの確率（prefix score。音声認識の CTC／attention 併用復号と同じ計算）。
    読みを書き終えたら「α × 読み全体が、なぞりに合っている度合い（CTC の対数尤度）」に置き換える。
    なぞりに合わない読みは、書いている途中で点数が下がり、候補から落ちる。α = 0 なら、ふつうのビーム探索。
  ・かなの出だしをローマ字に直すとき、最後のかなは、次のかなで綴りが変わりうる（キ → キャ、ッ、ン）。
    そこで、最後のかなは最初の 1 文字だけを使う（変わらない部分だけで採点する）。
  ・綴りはヘボン式と訓令式の両方で計算し、高い方を使う。
  ・長さでの正規化はしない（計画書 15.2 のとおり）。

  python decode.py   … CTC の計算の自己検査（torch の CTC 損失、出だしの確率の性質と照らし合わせる）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
from kana_romaji import _VOWELS, _syllables, kana_to_romaji, to_hiragana  # noqa: E402
from swipe_llm import SEP_OUT, SYMS, pad_feats  # noqa: E402

SYM_ID = {c: i + 1 for i, c in enumerate(SYMS)}     # 0 は blank
GAP = -30.0                                          # 文節の間に入れる「blank だけ」のフレームでの、blank 以外の対数確率
BAD = -1e3                                           # ローマ字に直せない読みの点数


def _logsumexp(a: np.ndarray) -> float:
    m = a.max()
    return float(m + np.log(np.exp(a - m).sum())) if np.isfinite(m) else float("-inf")


class CTCPrefix:
    """1文ぶんの CTC の対数確率 (T, V) に対する、ローマ字列の「出だしの確率」と「全体の尤度」。文字列ごとに覚えておく。

    r^n_t(g), r^b_t(g): 時刻 t までにちょうど g を出し、最後が文字／blank である確率（対数）。
    出だしの確率 ψ(h·c) = Σ_t φ_{t-1}(h) · p_t(c)。φ は r^n + r^b（c が h の最後と同じ文字なら r^b だけ）。
    漸化式は累積和で書けるので、1文字のばすのは O(T) のベクトル計算で済む。
    """

    def __init__(self, lp: np.ndarray):
        self.lp = lp.astype(np.float64)
        self.T = len(lp)
        self.cum = np.concatenate([np.zeros((1, lp.shape[1])), np.cumsum(self.lp, 0)])   # (T+1, V)
        self.memo = {"": (np.full(self.T + 1, -np.inf), self.cum[:, 0].copy(), 0.0)}

    def _state(self, s: str):
        st = self.memo.get(s)
        if st is not None:
            return st
        rn_h, rb_h, _ = self._state(s[:-1])
        c = SYM_ID[s[-1]]
        with np.errstate(invalid="ignore"):
            phi = rb_h if len(s) > 1 and s[-1] == s[-2] else np.logaddexp(rn_h, rb_h)      # t = 0..T
            C, B = self.cum[:, c], self.cum[:, 0]
            rn = np.full(self.T + 1, -np.inf)
            rn[1:] = C[1:] + np.logaddexp.accumulate(phi[:-1] - C[:-1])
            rb = np.full(self.T + 1, -np.inf)
            rb[1:] = B[1:] + np.logaddexp.accumulate(rn[:-1] - B[:-1])
            psi = _logsumexp(phi[:-1] + self.lp[:, c])
        self.memo[s] = (rn, rb, psi)
        return self.memo[s]

    def prefix(self, s: str) -> float:
        """s で始まる文字列を出す確率（対数）。"""
        return self._state(s)[2]

    def full(self, s: str) -> float:
        """ちょうど s を出す確率（対数）。"""
        rn, rb, _ = self._state(s)
        return float(np.logaddexp(rn[-1], rb[-1]))


def _join(syl: list[str], tail_next: str = "") -> str:
    """kana_to_romaji と同じ組み立て。最後の音節の次に来るものを tail_next で指定できる。"""
    res = []
    for j, s in enumerate(syl):
        nxt = syl[j + 1] if j + 1 < len(syl) else tail_next
        if s == "ー":
            res.append("-")
        elif s == "っ":
            res.append(nxt[0] if nxt and nxt not in ("っ", "ん", "ー") and nxt[0] not in _VOWELS else "xtu")
        elif s == "ん":
            res.append("nn" if (not nxt) or nxt in ("ん", "っ", "ー") or nxt[0] in _VOWELS or nxt[0] in ("y", "n") else "n")
        else:
            res.append(s)
    return "".join(res)


def safe_prefix(kana: str, style: str) -> str | None:
    """かなの出だし → この先に何が続いても変わらない、ローマ字の出だし。直せない文字があれば None。"""
    try:
        syl = _syllables(to_hiragana(kana), style)
    except ValueError:
        return None
    if not syl:
        return ""
    last = syl[-1]
    if last == "ー":
        out = _join(syl)
    elif last == "っ":                                   # 次の子音が分かるまで書けない
        out = _join(syl[:-1], "っ")
    elif last == "ん":                                   # n か nn かは次で決まる。n までは確か
        out = _join(syl[:-1], "ん") + "n"
    elif last in ("u", "i", "hu"):                       # ウィ・イェ・ファ などで最初の文字が変わりうる
        out = _join(syl[:-1], last)
    else:                                                # キ → キャ などで後ろは変わるが、最初の文字は変わらない
        out = _join(syl[:-1], last) + last[0]
    return out if all(c in SYM_ID for c in out) else None


def full_romaji(kana: str, style: str) -> str | None:
    try:
        out = kana_to_romaji(kana, style)
    except ValueError:
        return None
    return out if all(c in SYM_ID for c in out) else None


class CTCGuide:
    """1文のなぞりに対して、読み（カタカナ）の出だし／全体が、なぞりにどれだけ合っているかを返す。"""

    def __init__(self, lps: list[np.ndarray]):
        rows = []
        gap = np.full((1, lps[0].shape[1]), GAP); gap[0, 0] = 0.0
        for j, lp in enumerate(lps):                     # 文節の間に blank を1つ挟む（指を離しているので、文字がつながらない）
            if j:
                rows.append(gap)
            rows.append(lp)
        self.ctc = CTCPrefix(np.concatenate(rows))
        self.memo: dict = {}

    def score(self, reading: str, done: bool) -> float:
        key = (reading, done)
        if key not in self.memo:
            best = BAD
            for style in ("hepburn", "kunrei"):
                s = full_romaji(reading, style) if done else safe_prefix(reading, style)
                if s is not None:
                    best = max(best, self.ctc.full(s) if done else self.ctc.prefix(s))
            self.memo[key] = max(best, BAD)
        return self.memo[key]


def split_text(text: str):
    """生成した文字列 → (読み, 文, 読みを書き終えたか)。途中のバイトは捨てる。"""
    if SEP_OUT in text:
        r, s = text.split(SEP_OUT, 1)
        return r, s.rstrip("�"), True
    return text.rstrip("�"), "", False


@torch.no_grad()
def beam_decode(model, tok, feats: list[np.ndarray], device: str = "cpu", beams: int = 8, alpha: float = 0.0,
                nbest: int = 3, max_new: int = 80) -> list[dict]:
    """1文を復号して、上位 nbest 件の候補を返す。各候補は {reading, surface, lm, ctc, total}。"""
    x, lens = pad_feats(feats)
    x, lens = x.to(device), lens.to(device)
    strokes, texts = model.encode_strokes(x, lens)
    pre = model.prefix(strokes, model.ctc_text_ids(texts) if model.hybrid else None)
    guide = None
    if alpha > 0:
        lp, ol = model.encoder(x, lens)
        lp = lp.float().cpu().numpy()
        guide = CTCGuide([lp[j, : int(ol[j])] for j in range(len(feats))])
    eos = model.eos_id
    live = [{"ids": [], "lm": 0.0, "ctc": 0.0, "total": 0.0}]
    done: list[dict] = []
    # なぞりの部分は 1 回だけ計算して覚えておき、あとは候補ごとに最後の 1 トークンだけを足していく
    out = model.lm(inputs_embeds=pre[None], use_cache=True)
    cache = out.past_key_values
    for _ in range(max_new):
        logp = out.logits[:, -1].float().log_softmax(-1).cpu()
        top = logp.topk(beams, -1)
        cands = []
        for b, h in enumerate(live):
            for v, t in zip(top.values[b].tolist(), top.indices[b].tolist()):
                lm = h["lm"] + v
                ids = h["ids"] if t == eos else h["ids"] + [t]
                r, s, fin = split_text(tok.decode(ids, clean_up_tokenization_spaces=False))
                ctc = guide.score(r, fin or t == eos) if guide else 0.0
                cands.append({"ids": ids, "lm": lm, "ctc": ctc, "total": lm + alpha * ctc, "eos": t == eos, "reading": r, "surface": s, "parent": b})
        cands.sort(key=lambda c: -c["total"])
        live = []
        for c in cands[:beams]:
            (done if c["eos"] else live).append(c)
        done.sort(key=lambda c: -c["total"])
        # 点数は書き進めるほど下がる一方なので、残りの候補が nbest 位に届かなくなったら終わり
        if not live or (len(done) >= nbest and live[0]["total"] < done[nbest - 1]["total"]):
            break
        cache.batch_select_indices(torch.tensor([c["parent"] for c in live], device=device))
        out = model.lm(input_ids=torch.tensor([[c["ids"][-1]] for c in live], device=device), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
    if not done:
        done = live
    return [{k: c[k] for k in ("reading", "surface", "lm", "ctc", "total")} for c in done[:nbest]]


def _selftest():
    rng = np.random.default_rng(0)
    T, V = 40, len(SYMS) + 1
    lp = torch.tensor(rng.normal(size=(T, V))).log_softmax(-1)
    ctc = CTCPrefix(lp.numpy())
    loss = torch.nn.CTCLoss(blank=0, reduction="sum", zero_infinity=True)
    for s in ["kitte", "kite", "a", "aa", "nnn", "gakkou", "to-kyo-"]:
        ref = -loss(lp.unsqueeze(1), torch.tensor([[SYM_ID[c] for c in s]]), torch.tensor([T]), torch.tensor([len(s)])).item()
        assert abs(ctc.full(s) - ref) < 1e-6, (s, ctc.full(s), ref)
    for h in ["", "k", "ki", "kit", "kitt", "aa"]:      # P(h で始まる) = P(ちょうど h) + Σ_c P(h·c で始まる)
        rhs = np.logaddexp(ctc.full(h), _logsumexp(np.array([ctc.prefix(h + c) for c in SYMS])))
        assert abs(ctc.prefix(h) - rhs) < 1e-6, (h, ctc.prefix(h), rhs)
    for kana in ["キッテ", "キテ", "シンブン", "コーヒー", "チャント", "カンイ", "ガッコウ", "ティッシュ", "キョウハアメニナルトオモイマス"]:
        for style in ("hepburn", "kunrei"):
            fullr = kana_to_romaji(kana, style)
            for n in range(len(kana) + 1):
                p = safe_prefix(kana[:n], style)
                assert p is not None and fullr.startswith(p), (kana, n, style, p, fullr)
    print("OK: CTC の尤度は torch と一致、出だしの確率の性質も成立、安全な出だしはどれも全体の綴りの出だしになっている")
    print("  例:", [(k, safe_prefix(k, "hepburn")) for k in ["キ", "キッ", "キッテ", "シン", "シンブ", "キョ", "コー"]])


if __name__ == "__main__":
    _selftest()
