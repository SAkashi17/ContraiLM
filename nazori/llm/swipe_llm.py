"""なぞり→文モデル（研究計画書 15.2）：読み取り部 → つなぎ部 → zenz（GPT-2）＋LoRA。

入力の並び（1文）:
  [文節1 のなぞりの埋め込み] [区切り] [文節2 …] … [文節k …]    →  読み（カタカナ）  漢字かな交じり文 </s>
  - なぞりの埋め込み：読み取り部の中間表現（道のり約 0.5 キーごと）を 2 つずつ連結し（約 1 キーごと）、
    2 層の全結合層で LLM の埋め込みと同じ次元に写す。平均はしない（1 点だけの長い止まりが薄まるため）。
  - 出力は「読み → 漢字かな交じり文」の2段。zenz はもともと「 読み  変換結果」の形で学習されて
    いるので、後半はそのまま使える。読みの部分は、なぞりとの対応を後で確かめられる（研究計画書 15.2 (4)）。
  - 損失は、読み・・変換結果・</s> のトークンだけにかける。

段階②：読み取り部と LLM は固定し、つなぎ部と区切りだけを学習する。
段階③：つなぎ部・区切り・LoRA（c_attn, c_proj, c_fc、r=16）を学習する。読み取り部は固定のまま。
"""

from __future__ import annotations

import contextlib
import math
import sys
from pathlib import Path

import jaconv
import numpy as np
import torch
from torch import nn
from torch.utils.data import IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
from encoder import MAX_FRAMES, POS, Corpus, GestureEncoder, pad_len  # noqa: E402
from feats import FEAT_DIM, featurize  # noqa: E402
from synth2 import DwellConfig, random_style, synth_stroke  # noqa: E402

ZENZ = {"small": "Miwa-Keita/zenz-v2.5-small", "xsmall": "Miwa-Keita/zenz-v2.5-xsmall", "medium": "Miwa-Keita/zenz-v2.5-medium"}
PROMPT = ""
SEP_OUT = ""
STACK = 2
MAX_SENT_FRAMES = 440        # 1文の特徴量のフレーム数の上限（つなぎ部のあとで約120トークン）。長い文は学習から除く


def resolve_encoder(path) -> Path:
    """学習結果に記録された読み取り部の場所。別のマシン（VM）で学習した結果でも、同じ名前のファイルを results/ から探す。"""
    p = Path(path)
    return p if p.exists() else HERE / "results" / p.name


def _fp32(x: torch.Tensor):
    """読み取り部は、混合精度（fp16）の中でも fp32 のまま計算する（CUDA のときだけ意味がある）。"""
    return torch.autocast("cuda", enabled=False) if x.is_cuda else contextlib.nullcontext()


def load_tokenizer(size: str = "small"):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ZENZ[size])


def target_text(sent: dict) -> str:
    reading = jaconv.hira2kata("".join(c["reading"] for c in sent["chunks"]))
    return reading + SEP_OUT + sent["surface"]


def target_ids(tok, sent: dict) -> list[int]:
    return tok(target_text(sent), add_special_tokens=False).input_ids + [tok.eos_token_id]


CTX = chr(0xEE02)          # zenz で文脈の前に置く記号。混合型では CTC の推定結果（ローマ字）をここに入れる
P_DROP_CTC = 0.5           # 混合型の学習で CTC のテキストを抜く確率（頼りすぎを防ぐ。Li ら Interspeech 2024）

SYMS = "abcdefghijklmnopqrstuvwxyz-"


class SwipeLLM(nn.Module):
    def __init__(self, encoder: GestureEncoder, lm, tok, hybrid: bool = False):
        super().__init__()
        self.hybrid = hybrid
        self.tok = tok
        self.ctx_ids = tok(CTX, add_special_tokens=False).input_ids
        self.encoder = encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.lm = lm
        n = lm.config.n_embd
        self.proj = nn.Sequential(nn.Linear(encoder.d * STACK, n), nn.GELU(), nn.Linear(n, n))
        self.sep = nn.Parameter(torch.randn(n) * 0.02)
        self.prompt_ids = tok(PROMPT, add_special_tokens=False).input_ids
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id

    def wte(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lm.get_input_embeddings()(ids)

    def stroke_embeds(self, x: torch.Tensor, lens: torch.Tensor):
        return self.encode_strokes(x, lens)[0]

    def encode_strokes(self, x: torch.Tensor, lens: torch.Tensor):
        """x: (S, T, F) の全ストローク → (ストロークごとの埋め込みの列のリスト, CTC の貪欲解のローマ字のリスト)。"""
        with torch.no_grad(), _fp32(x):
            h, ol = self.encoder.hidden(x, lens)
            texts = []
            if self.hybrid:
                ids = self.encoder.out(h).argmax(-1).cpu().tolist()
                for i in range(h.shape[0]):
                    out, prev = [], 0
                    for v in ids[i][: int(ol[i])]:
                        if v != prev and v != 0:
                            out.append(SYMS[v - 1])
                        prev = v
                    texts.append("".join(out))
        s, t, d = h.shape
        t2 = math.ceil(t / STACK) * STACK
        h = torch.nn.functional.pad(h, (0, 0, 0, t2 - t)).reshape(s, t2 // STACK, d * STACK)
        e = self.proj(h)
        el = torch.div(ol + STACK - 1, STACK, rounding_mode="floor")
        return [e[i, : int(el[i])] for i in range(s)], texts

    def ctc_text_ids(self, texts: list[str]) -> list[int]:
        return self.ctx_ids + self.tok(" ".join(texts), add_special_tokens=False).input_ids

    def prefix(self, strokes: list[torch.Tensor], text_ids: list[int] | None = None) -> torch.Tensor:
        """1文のストロークの埋め込み → [文節1][区切り][文節2]…[] の埋め込み列。"""
        dev = strokes[0].device
        parts = []
        for j, e in enumerate(strokes):
            if j:
                parts.append(self.sep[None, :])
            parts.append(e)
        if text_ids:
            parts.append(self.wte(torch.tensor(text_ids, device=dev)))
        parts.append(self.wte(torch.tensor(self.prompt_ids, device=dev)))
        return torch.cat(parts, 0)

    def build(self, x, lens, counts, targets):
        """学習用の入力。counts: 文ごとのストローク数、targets: 文ごとの目標トークン列。"""
        dev = x.device
        strokes, texts = self.encode_strokes(x, lens)
        embs, labels, k = [], [], 0
        for c, tgt in zip(counts, targets):
            tids = None
            if self.hybrid and not (self.training and np.random.random() < P_DROP_CTC):
                tids = self.ctc_text_ids(texts[k:k + c])
            pre = self.prefix(strokes[k:k + c], tids); k += c
            tid = torch.tensor(tgt, device=dev)
            embs.append(torch.cat([pre, self.wte(tid)], 0))
            labels.append(torch.cat([torch.full((len(pre),), -100, device=dev), tid]))
        L = max(len(e) for e in embs)
        B, n = len(embs), embs[0].shape[1]
        inp = torch.zeros(B, L, n, device=dev)
        lab = torch.full((B, L), -100, dtype=torch.long, device=dev)
        att = torch.zeros(B, L, dtype=torch.long, device=dev)
        for i, (e, l) in enumerate(zip(embs, labels)):
            inp[i, : len(e)] = e; lab[i, : len(l)] = l; att[i, : len(e)] = 1
        return inp, att, lab

    def forward(self, x, lens, counts, targets):
        inp, att, lab = self.build(x, lens, counts, targets)
        out = self.lm(inputs_embeds=inp, attention_mask=att, labels=lab)
        return out.loss, out.logits, lab

    @torch.no_grad()
    def generate(self, strokes_feats: list[np.ndarray], max_new: int = 80, device: str = "cpu") -> list[int]:
        """1文を貪欲法で生成する（読み  変換結果 </s>）。"""
        x, lens = pad_feats(strokes_feats)
        strokes, texts = self.encode_strokes(x.to(device), lens.to(device))
        emb = self.prefix(strokes, self.ctc_text_ids(texts) if self.hybrid else None)[None]
        out = self.lm(inputs_embeds=emb, use_cache=True)
        past, ids = out.past_key_values, []
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(max_new):
            if nxt == self.eos_id:
                break
            ids.append(nxt)
            out = self.lm(input_ids=torch.tensor([[nxt]], device=device), past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
        return ids

    @torch.no_grad()
    def score(self, strokes_feats: list[np.ndarray], cands: list[list[int]], device: str = "cpu") -> np.ndarray:
        """同じなぞりに対する候補（トークン列）ごとの対数尤度の合計。"""
        x, lens = pad_feats(strokes_feats)
        strokes, texts = self.encode_strokes(x.to(device), lens.to(device))
        pre = self.prefix(strokes, self.ctc_text_ids(texts) if self.hybrid else None)
        embs, labs = [], []
        for c in cands:
            tid = torch.tensor(c, device=device)
            embs.append(torch.cat([pre, self.wte(tid)], 0))
            labs.append(torch.cat([torch.full((len(pre),), -100, device=device), tid]))
        L = max(len(e) for e in embs)
        inp = torch.zeros(len(embs), L, pre.shape[1], device=device)
        lab = torch.full((len(embs), L), -100, dtype=torch.long, device=device)
        att = torch.zeros(len(embs), L, dtype=torch.long, device=device)
        for i, (e, l) in enumerate(zip(embs, labs)):
            inp[i, : len(e)] = e; lab[i, : len(l)] = l; att[i, : len(e)] = 1
        logits = self.lm(inputs_embeds=inp, attention_mask=att).logits[:, :-1].float()
        lab = lab[:, 1:]
        lp = logits.log_softmax(-1).gather(-1, lab.clamp(min=0)[..., None])[..., 0]
        return (lp * (lab >= 0)).sum(-1).cpu().numpy()


def pad_feats(feats: list[np.ndarray]):
    lens = torch.tensor([len(f) for f in feats])
    x = torch.zeros(len(feats), pad_len(int(lens.max())), FEAT_DIM)
    for k, f in enumerate(feats):
        x[k, : len(f)] = torch.as_tensor(f)
    return x, lens


def synth_sentence(sent: dict, rng, dwell: DwellConfig = DwellConfig(), style: dict | None = None,
                   spelling: str | None = None) -> list[np.ndarray]:
    """1文の文節ごとの合成軌跡。綴りの方式と速さは文の中でそろえる（1人がなぞる想定）。"""
    style = style or random_style(rng)
    sp = spelling or ("hepburn" if rng.random() < 0.5 else "kunrei")
    out = []
    for c in sent["chunks"]:
        st = dict(style, v0=style["v0"] * float(np.exp(rng.normal(0, 0.1))))
        out.append(synth_stroke(c[sp], POS, rng, dwell=dwell, **st))
    return out


class SentenceSamples(IterableDataset):
    """学習用：文 70%・単語 30%。毎回、合成軌跡を作り直す。"""

    def __init__(self, size: str = "small", seed: int = 0, p_word: float = 0.3, max_sent_frames: int = MAX_SENT_FRAMES):
        self.size, self.seed, self.p_word, self.max_sent_frames = size, seed, p_word, max_sent_frames

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + 4242)
        corpus = Corpus("train")
        tok = load_tokenizer(self.size)
        while True:
            if rng.random() < self.p_word:
                i = rng.choice(len(corpus.words), p=corpus.wp) if rng.random() < 0.5 else rng.integers(len(corpus.words))
                sent = corpus.words[i]
            else:
                sent = corpus.sents[rng.integers(len(corpus.sents))]
            feats = [featurize(t) for t in synth_sentence(sent, rng)]
            if max(len(f) for f in feats) > MAX_FRAMES or sum(len(f) for f in feats) > self.max_sent_frames:
                continue
            yield feats, target_ids(tok, sent)


def collate_sents(batch):
    feats = [f for fs, _ in batch for f in fs]
    counts = [len(fs) for fs, _ in batch]
    targets = [t for _, t in batch]
    x, lens = pad_feats(feats)
    return x, lens, counts, targets


def build_model(encoder_path: Path, size: str = "small", lora: bool = False, r: int = 16, hybrid: bool = False, grad_ckpt: bool = True):
    from transformers import GPT2LMHeadModel
    from encoder import load_encoder
    tok = load_tokenizer(size)
    lm = GPT2LMHeadModel.from_pretrained(ZENZ[size], torch_dtype=torch.float32)
    for p in lm.parameters():
        p.requires_grad_(False)
    for m in lm.modules():                    # 固定した LLM のドロップアウトは切る（学習モードで損失が崩れたため）
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    if grad_ckpt:                             # メモリ節約（そのぶん遅い。メモリに余裕のある GPU では切る）
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.config.use_cache = False
    if lora:
        lm = add_lora(lm, r)
    return SwipeLLM(load_encoder(encoder_path), lm, tok, hybrid=hybrid), tok


def add_lora(lm, r: int = 16):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=["c_attn", "c_proj", "c_fc"],
                     fan_in_fan_out=True, bias="none")
    return get_peft_model(lm, cfg)
