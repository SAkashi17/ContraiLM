"""なぞりの読み取り部（研究計画書 15.2 (1)）と、その学習データ。

  - モデル: 畳み込み（時間を 1/2 に間引く）＋ Transformer エンコーダ ＋ CTC 出力。decoder/ctc_model.py と同じ形で、
    入力に止まりの特徴を足した 32 次元。hidden() は LLM につなぐための中間表現を返す。
  - 学習の目標: 重複を縮めない綴り（kitte）。縮めると、読み取り部が止まりを捨てるように学んでしまう。
  - 学習データ: 文の文節（田中コーパス）と単語（上位1万語）を半々。綴りはヘボン式・訓令式を半々。
    軌跡は改良版の合成器（common/synth2.py）で毎回作り直す。
  - 英語の実データ（FUTO Swipe, prep_futo.py）での事前学習と、英語と日本語の合成の混合（FutoSamples, MixSamples）。
    ローマ字入力は英語と同じ QWERTY なので、人がなぞった軌跡の癖を英語で先に覚えさせる（研究計画書 15.3）。
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
from keyboard import key_positions  # noqa: E402
from synth2 import DwellConfig, random_style, synth_stroke  # noqa: E402
from feats import FEAT_DIM, N_CLASSES, SYMBOLS, encode_raw, featurize  # noqa: E402

DATA = HERE / "data"
POS = key_positions()
MAX_FRAMES = 256


def pad_len(t: int, m: int = 32) -> int:
    """系列の長さを m の倍数に切り上げる（MPS で形が変わるたびにコンパイルし直すのを減らす）。"""
    return (t + m - 1) // m * m


class GestureEncoder(nn.Module):
    def __init__(self, d: int = 192, layers: int = 6, heads: int = 4, ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(FEAT_DIM, d)
        self.conv = nn.Conv1d(d, d, kernel_size=5, stride=2, padding=2)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, N_CLASSES)
        self.d = d

    @staticmethod
    def out_lengths(lens: torch.Tensor) -> torch.Tensor:
        return (lens - 1) // 2 + 1

    def _pos(self, t: int, device) -> torch.Tensor:
        pos = torch.arange(t, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d, 2, device=device) * (-math.log(10000.0) / self.d))
        pe = torch.zeros(t, self.d, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def hidden(self, x: torch.Tensor, lens: torch.Tensor):
        """x: (B, T, F) → h (B, T', d), out_lens (B,)。"""
        h = torch.relu(self.inp(x))
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        olens = self.out_lengths(lens)
        t = h.shape[1]
        h = h + self._pos(t, h.device)
        mask = torch.arange(t, device=h.device)[None, :] >= olens.to(h.device)[:, None]
        h = self.enc(h, src_key_padding_mask=mask)
        return self.norm(h), olens

    def forward(self, x: torch.Tensor, lens: torch.Tensor):
        h, olens = self.hidden(x, lens)
        return self.out(h).log_softmax(-1), olens


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Corpus:
    """文と単語。文は文節の列、単語は文節1つの文として扱う。"""

    def __init__(self, split: str = "train"):
        self.sents = load_jsonl(DATA / f"sentences_{split}.jsonl")
        self.words = load_jsonl(DATA / "words.jsonl")
        f = np.array([w["count"] for w in self.words])
        self.wp = f / f.sum()

    def sample_chunk(self, rng) -> dict:
        if rng.random() < 0.5:
            s = self.sents[rng.integers(len(self.sents))]
            return s["chunks"][rng.integers(len(s["chunks"]))]
        i = rng.choice(len(self.words), p=self.wp) if rng.random() < 0.5 else rng.integers(len(self.words))
        return self.words[i]["chunks"][0]


def spelling(chunk: dict, rng) -> str:
    return chunk["hepburn"] if rng.random() < 0.5 else chunk["kunrei"]


class StrokeSamples(IterableDataset):
    def __init__(self, seed: int = 0, dwell: DwellConfig = DwellConfig()):
        self.seed, self.dwell = seed, dwell

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + 777)
        corpus = Corpus("train")
        while True:
            keys = spelling(corpus.sample_chunk(rng), rng)
            traj = synth_stroke(keys, POS, rng, dwell=self.dwell, **random_style(rng))
            f = featurize(traj)
            if len(f) <= MAX_FRAMES:                         # 長すぎる例は除く（全体の約1%）
                yield f, encode_raw(keys)


class FutoData:
    """FUTO Swipe（英語の実データ, prep_futo.py で変換済み）。座標はキー幅・段の高さ単位、t は秒。"""

    def __init__(self, split: str = "train"):
        self.pts = np.load(DATA / f"futo_{split}_points.npy", mmap_mode="r")
        self.off = np.load(DATA / f"futo_{split}_offsets.npy")
        self.words = (DATA / f"futo_{split}_words.txt").read_text(encoding="utf-8").split("\n")[: len(self.off) - 1]

    def __len__(self):
        return len(self.words)

    def traj(self, i: int) -> np.ndarray:
        return np.asarray(self.pts[self.off[i]:self.off[i + 1]], dtype=float)


def augment(traj: np.ndarray, rng) -> np.ndarray:
    """小さな幾何の揺らし（同じ配列の中なので控えめに。FUTO の報告では強い拡張は同じ配列で少し損）。"""
    t = traj.copy()
    t[:, 0] = (t[:, 0] - 4.75) * rng.uniform(0.95, 1.05) + 4.75 + rng.uniform(-0.1, 0.1)
    t[:, 1] = (t[:, 1] - 1.0) * rng.uniform(0.93, 1.07) + 1.0 + rng.uniform(-0.1, 0.1)
    return t


class FutoSamples(IterableDataset):
    def __init__(self, seed: int = 0, split: str = "train", aug: bool = True, double: bool = True):
        self.seed, self.split, self.aug, self.double = seed, split, aug, double     # double=False：重なる文字を含む語（good など）を外す

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + 4242)
        data = FutoData(self.split)
        while True:
            i = int(rng.integers(len(data)))
            if not self.double and any(a == b for a, b in zip(data.words[i], data.words[i][1:])):
                continue
            tr = data.traj(i)
            if self.aug:
                tr = augment(tr, rng)
            f = featurize(tr)
            if len(f) <= MAX_FRAMES:
                yield f, encode_raw(data.words[i])


class MixSamples(IterableDataset):
    """英語の実データ（確率 p_futo）と日本語の合成を混ぜる。"""

    def __init__(self, seed: int = 0, p_futo: float = 0.5, dwell: DwellConfig = DwellConfig()):
        self.seed, self.p, self.dwell = seed, p_futo, dwell

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + 99)
        en = iter(FutoSamples(self.seed))
        ja = iter(StrokeSamples(self.seed, self.dwell))
        while True:
            yield next(en) if rng.random() < self.p else next(ja)


def futo_dev_items(n: int = 2000, seed: int = 321) -> list[dict]:
    """英語の実データ（dev）から固定の評価用ストローク。"""
    rng = np.random.default_rng(seed)
    data = FutoData("dev")
    out = []
    for i in rng.choice(len(data), size=n * 2, replace=False):
        tr = data.traj(int(i))
        if len(featurize(tr)) <= MAX_FRAMES:
            out.append({"keys": data.words[int(i)], "traj": tr})
        if len(out) == n:
            break
    return out


def collate(batch):
    feats, targets = zip(*batch)
    feats = [torch.as_tensor(f, dtype=torch.float32) for f in feats]
    targets = [[int(s) for s in t] for t in targets]
    lens = torch.tensor([len(f) for f in feats])
    x = torch.zeros(len(feats), pad_len(int(lens.max())), FEAT_DIM)
    for k, f in enumerate(feats):
        x[k, : len(f)] = f
    tl = torch.tensor([len(t) for t in targets])
    y = torch.tensor([s for t in targets for s in t], dtype=torch.long)
    return x, lens, y, tl


def bucketed_batches(sample_iter, batch: int, pool: int = 32):
    while True:
        buf = [next(sample_iter) for _ in range(batch * pool)]
        buf.sort(key=lambda s: len(s[0]))
        chunks = [buf[i:i + batch] for i in range(0, len(buf), batch)]
        random.shuffle(chunks)
        for c in chunks:
            yield collate(c)


def greedy(lp: torch.Tensor, olen: int) -> str:
    ids = lp[:olen].argmax(-1).tolist()
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(SYMBOLS[i - 1])
        prev = i
    return "".join(out)


def dev_items(n: int = 2000, seed: int = 123) -> list[dict]:
    """評価用の文（sentences_test）の文節と単語から、固定の合成ストロークを作る。"""
    rng = np.random.default_rng(seed)
    test = Corpus("test")
    out = []
    for _ in range(n):
        if rng.random() < 0.6:
            s = test.sents[rng.integers(len(test.sents))]
            c = s["chunks"][rng.integers(len(s["chunks"]))]
        else:
            c = test.words[rng.integers(len(test.words))]["chunks"][0]
        keys = spelling(c, rng)
        out.append({"keys": keys, "traj": synth_stroke(keys, POS, rng, **random_style(rng))})
    return out


def load_encoder(path: Path) -> GestureEncoder:
    ck = torch.load(path, map_location="cpu")
    m = GestureEncoder(**ck.get("arch", {}))
    m.load_state_dict(ck["model"])
    m.eval()
    return m
