"""一筆入力（文節の区切りなしで、一文を 1 本でなぞる）の実験 1 の部品。

  ・綴り：文全体の読みをつないでから、1 回だけローマ字にする（文節ごとに直すと、文節の終わりの「ん」「っ」で綴りが変わる）
  ・合成：一筆（one）は合成器 synth_stroke を 1 回だけ呼ぶ。途中で離れた形（lift1・lift2）は、文全体の綴りを切ってから
    切れ端ごとに synth_stroke を呼ぶ。文節ごと（chunk）は、今の synth_sentence をそのまま呼ぶ。common/synth2.py は変えない
  ・評価だけの加工：一筆の軌跡そのものを途中で切る（cut1）、一筆の軌跡に後から止まりを入れる（onep）。学習には使わない
  ・長さ：つなぎ部のあとの埋め込みの数、文脈の長さ、上限を超えた理由。切り詰めはどこにもない（超えた例は外すか、印を付ける）
  ・評価用の軌跡：モデルによらない固定の軌跡（文ごと・条件ごとの種）。chunk は eval_decode.py と同じ軌跡
  ・一体型の学習データ（MixedFormSamples）：文の入力の形（一筆・離れた形・文節ごと）を割合で混ぜる。乱数は「文の流れ」と
    「例ごとの形と軌跡」に分けてあり、形の割合が違っても、子プロセスごとに同じ文が同じ順に出る。長さの記録（log_lengths）
  ・一体型の学習（train_llm.py の --forms の分かれ道の中身）：入口の検査（precheck_train_llm）、データの用意（setup_train_llm）、
    終わりの記録（finish_train_llm）、形ごとの開発用データ（dev_set_forms）、重みの名前の照合（check_trainable）
  ・読み取り部の学習データ（LongStrokeSamples・MixLongSamples）とバッチ（budget_batches：件数 × 詰めたあとの長さ² で区切る）、
    長いなぞりの開発用データ（long_dev_items・dev_eval_long）。短いデータだけにすると、既存の学習（--data mix）と同じ列になる
  ・試し画面（一筆の試し入力）の JSON の読み込みと、途中で離れた線・止まりの集計

読み込んだだけでは何も起きない（ファイルを書かない、乱数を引かない、環境変数を変えない）。
プロジェクトの中で読み込んでよいのは encoder・feats・swipe_llm・synth2・kana_romaji・runlog だけ
（train_llm・train_encoder・decode・eval_*・finetune_real は読み込まない。読み込みが輪にならない）。

  python test_onestroke.py   … 自己検査
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jaconv
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
import runlog  # noqa: E402
from encoder import DATA, MAX_FRAMES, POS, Corpus, FutoData, FutoSamples, augment, collate, greedy, load_jsonl, pad_len  # noqa: E402
from encoder import spelling as chunk_spelling  # noqa: E402
from feats import KEY_XY, SPACING, SYMBOLS, encode_raw, featurize  # noqa: E402
from kana_romaji import kana_to_romaji  # noqa: E402
from swipe_llm import MAX_SENT_FRAMES, STACK, load_tokenizer, synth_sentence, target_ids  # noqa: E402
from synth2 import RATE, DwellConfig, random_style, runs, synth_stroke  # noqa: E402

# ---------------------------------------------------------------- 定数

OS_MAX_FRAMES = 1024                                  # 一筆の実験での上限（1 本・1 文）。encoder.MAX_FRAMES（256）は変えない
FORMS = ("chunk", "one", "lift1", "lift2")            # 一体型の学習で選べる形
TRAIN_FORMS = FORMS + ("merge",)                      # 学習だけで選べる形。merge：隣り合う文節をまとめて 1 本にし、文節の切れ目だけで離す（2026-12-15）。
                                                      # 評価の決めごと（os1_plan.json）と既定の条件は FORMS のまま変えない
REF_CONDS = ("lift1r", "cut1", "onep")                # 評価だけの参考の条件（学習には使わない）
N_LIFT = {"chunk": 0, "one": 0, "lift1": 1, "lift2": 2, "lift1r": 1, "cut1": 1, "onep": 0}
KINDS = ("short", "span", "whole", "piece")           # 読み取り部用の種類
ENC_COST = 128 * 384 ** 2                             # 読み取り部のバッチの上限（件数 × 詰めたあとの長さ²）
DEFAULT_FORMS = "one:0.5,lift1:0.15,lift2:0.1,chunk:0.25"
DEFAULT_JA_MIX = "short:0.4,span:0.2,whole:0.3,piece:0.1"
SPLITS = {"m1": "0:200", "m2": "400:600", "alpha": "700:800", "mon": "200:300,600:700", "spare": "300:400"}
EVAL_SEED = 20261213
COND_CODE = {"chunk": 0, "one": 1, "lift1": 2, "lift2": 3, "lift1r": 2, "cut1": 4, "onep": 5}   # lift1r は lift1 と同じ乱数（切る位置が同じになる）
MAX_NEW = 80                                          # 評価の文脈の長さに入れる、これから書くトークンの数（decode.beam_decode の max_new の既定）
N_PROMPT = 3                                          # 印（swipe_llm.PROMPT）のトークン数。評価用の軌跡はモデルによらないので、ここに置く
MAX_CTX = 1024                                        # 文脈の上限（zenz の n_positions）
CHUNK_SEED = 99                                       # 評価の chunk の軌跡の種（eval_decode.py・eval_llm.py と同じ）
CUT_TRIES = 20                                        # cut_traj が切る位置を引き直す回数
SPELLINGS = ("hepburn", "kunrei")
SKIP_CHECK_N = 200                                    # strip_meta：一筆・離れた形を、形ごとにこの回数引いた時点で、外した割合を確かめる
SKIP_CHECK_RATE = 0.5                                 # 同：外した割合がこれを超えていたら止める（上限の付け忘れ）
LEN_BANDS = (("<=256", 0, 256), ("257-512", 257, 512), ("513-768", 513, 768), ("769-1024", 769, 1024), (">1024", 1025, None))
DEV_KINDS = ("chunk", "span", "whole", "piece")       # 長いなぞりの開発用データ（long_dev_items）の種類


@dataclass(frozen=True)
class LiftOpts:
    p_cut_boundary: float = 0.3      # 切る位置を、文節の境目から選ぶ確率（残りは綴りの添字から一様）
    min_piece_keys: int = 2          # 切れ端 1 本の、縮めたキーの数の下限
    retouch: bool = False            # True なら、続きのなぞりを「前の切れ端の最後のキー」から始める（評価の参考の条件だけ）


@dataclass(frozen=True)
class MergeOpts:
    """merge：文ごとに「切れ目で離す割合」p を [p_lo, p_hi] から一様に引き、文節の切れ目ごとに確率 p で離す。

    2026-12-15 の本物の記録（P01、続けてなぞる 40 文）では、離した 64 か所のうち 63 か所が文節の切れ目で、切れ目の 46% で離し、線 1 本は平均 1.70 文節だった。
    人によって離し方は違うはずなので、1 人の割合に合わせ込まず、ほぼ一筆（p_lo）からほぼ文節ごと（p_hi）までを広く混ぜる。"""
    p_lo: float = 0.1
    p_hi: float = 0.9


@dataclass(frozen=True)
class CutOpts:                       # cut1（評価だけ）：一筆の軌跡そのものを切る
    lo: float = 0.15                 # 切る位置（道のりの割合）の下の端
    hi: float = 0.85                 # 同、上の端
    min_path: float = 1.0            # 切れ端 1 本の道のりの下限（キー幅）


@dataclass(frozen=True)
class PauseOpts:                     # onep（評価だけ）：一筆の軌跡に後から止まりを入れる
    n_min: int = 1                   # 止まりの数の下の端
    n_max: int = 3                   # 同、上の端
    dur_min: float = 0.2             # 止まりの長さ（秒）の下の端
    dur_max: float = 0.8             # 同、上の端
    lo: float = 0.1                  # 入れる位置（道のりの割合）の下の端
    hi: float = 0.9                  # 同、上の端


# ---------------------------------------------------------------- 綴りと文の情報

def sentence_reading(sent: dict) -> str:
    """文節の読みをつないだひらがな。"""
    return "".join(c["reading"] for c in sent["chunks"])


def sentence_keys(sent: dict, sp: str) -> str:
    """文全体の綴り。読みをつないでから、1 回だけローマ字にする。"""
    return kana_to_romaji(sentence_reading(sent), sp)


def span_keys(sent: dict, i: int, j: int, sp: str) -> str:
    """文節 i〜j−1 の綴り。読みをつないでから、1 回だけローマ字にする。"""
    return kana_to_romaji("".join(c["reading"] for c in sent["chunks"][i:j]), sp)


def chunk_bounds(sent: dict, sp: str) -> list[int]:
    """文全体の綴りの中で、2 番目以降の文節が始まる位置（1 文節の文は空）。

    後ろ側の文節だけをつないだ綴りは、文全体の綴りの終わりと同じになる（「ん」「っ」の綴りは次の音で決まり、前の音では変わらない）。
    そうなっていなければ AssertionError。
    """
    whole = sentence_keys(sent, sp)
    n = len(sent["chunks"])
    out = []
    for i in range(1, n):
        tail = span_keys(sent, i, n, sp)
        if not whole.endswith(tail):
            raise AssertionError(f"文節の境目が決まらない: {whole!r} は {tail!r} で終わっていない")
        out.append(len(whole) - len(tail))
    return out


def kana_band(n_kana: int) -> str:
    """かなの数の帯。6〜24 かなの外は other（5 かな以下と 25 かな以上の区別は n_kana で見る）。"""
    return "6-10" if 6 <= n_kana <= 10 else "11-16" if 11 <= n_kana <= 16 else "17-24" if 17 <= n_kana <= 24 else "other"


def sentence_info(sent: dict, sp: str) -> dict:
    """文の情報（結果を分けて数えるための印）。sent は文でも単語の項目でもよい。

    n_kana・band・kana6_24（6〜24 かなか）・n_chunks、
    boundary_overlap（文全体の綴りで、文節の境目に同じキーが続く所があるか）、
    romaji_mismatch（文全体の綴りが、文節ごとの綴りの連結と違うか。文節の終わりの「ん」と、まれに「っ」）、
    pair（最小対の語を含む文か）、inner_double（境目以外に、同じキーが続く所があるか。kitte の tt など）。
    """
    reading = sentence_reading(sent)
    whole = kana_to_romaji(reading, sp)
    bounds = chunk_bounds(sent, sp)
    bset = set(bounds)
    n = len(reading)
    return {
        "n_kana": int(n),
        "band": kana_band(n),
        "kana6_24": bool(6 <= n <= 24),
        "n_chunks": int(len(sent["chunks"])),
        "boundary_overlap": bool(any(whole[b - 1] == whole[b] for b in bounds)),
        "romaji_mismatch": bool(whole != "".join(c[sp] for c in sent["chunks"])),
        "pair": bool(sent.get("pair_words")),                 # 単語の項目には pair_words がない
        "inner_double": bool(any(whole[i - 1] == whole[i] for i in range(1, len(whole)) if i not in bset)),
    }


def _masked_readings(sent: dict) -> list[tuple]:
    """文節の読みの列のうち、1 つだけを伏せた形（文節が 3 つ以上の文だけ）。"""
    r = [c["reading"] for c in sent["chunks"]]
    if len(r) < 3:
        return []
    return [tuple(r[:i] + [None] + r[i + 1:]) for i in range(len(r))]


def overlap_flags(test_sents: list[dict], train_sents: list[dict]) -> list[dict]:
    """評価用の文ごとに、学習用の文との近さの印 {"read_in_train", "near_train"} を返す。

    read_in_train：文全体の読みが同じ学習用の文がある。
    near_train   ：文節が 3 つ以上で、文節の読みの列のうち 1 つだけを伏せた形が、学習用のどれかの文と同じ
                   （文節 1 つだけ違う学習用の文がある。読みが同じ文も含む）。
    学習用の文を全部読むので数秒かかる。
    """
    want_read = {sentence_reading(s) for s in test_sents}
    want_mask = {m for s in test_sents for m in _masked_readings(s)}
    hit_read, hit_mask = set(), set()
    for s in train_sents:
        r = sentence_reading(s)
        if r in want_read:
            hit_read.add(r)
        for m in _masked_readings(s):
            if m in want_mask:
                hit_mask.add(m)
    return [{"read_in_train": bool(sentence_reading(s) in hit_read),
             "near_train": bool(any(m in hit_mask for m in _masked_readings(s)))} for s in test_sents]


def parse_idx(spec: str) -> list[int]:
    """文の番号の指定 → 番号のリスト。"m1"、"0:200"、"200:300,600:700"、"m1+m2"、"5"（1 文だけ）。

    組の名前は SPLITS。「,」と「+」は同じ意味（つなぐ）。同じ番号が 2 回出たら ValueError。
    """
    out: list[int] = []
    for part in str(spec).replace("+", ",").split(","):
        part = part.strip()
        if part in SPLITS:
            out += parse_idx(SPLITS[part])
        elif ":" in part:
            a, b = part.split(":")
            a, b = int(a), int(b)
            if not 0 <= a < b:
                raise ValueError(f"文の番号の範囲が正しくない: {part!r}（{spec!r}）")
            out += list(range(a, b))
        elif part.isdigit():
            out.append(int(part))
        else:
            raise ValueError(f"文の番号の指定が読めない: {part!r}（{spec!r}）。組の名前は {', '.join(SPLITS)}")
    if len(set(out)) != len(out):
        raise ValueError(f"同じ文の番号が 2 回出ている: {spec!r}")
    return out


# ---------------------------------------------------------------- 合成

def choose_cuts(keys: str, n: int, rng, bounds=(), p_boundary: float = 0.3, min_piece_keys: int = 2, tries: int = 20) -> list[int]:
    """綴り keys を切る位置を n か所選ぶ（昇順。0 < 位置 < len(keys)）。

    乱数を引く順番：1 か所ごとに u = rng.random() を引き、bounds（文節の境目）があって u < p_boundary なら
    境目から 1 つ（rng.integers）、そうでなければ 1〜len−1 から一様に 1 つ（rng.integers）。
    n か所が全部違い、どの切れ端も縮めたキーが min_piece_keys 個以上なら、それを返す。だめなら n か所とも引き直す（tries 回）。
    それでもだめなら n を 1 つ減らす。0 まで減ったら []（短い綴りでは、切る数が減る）。
    同じキーの連続の中（kit|te）で切れてもよい。
    """
    bounds = [int(b) for b in bounds]
    if len(keys) < 2:
        return []
    while n > 0:
        for _ in range(tries):
            cuts = []
            for _ in range(n):
                u = rng.random()
                if bounds and u < p_boundary:
                    cuts.append(bounds[int(rng.integers(len(bounds)))])
                else:
                    cuts.append(int(rng.integers(1, len(keys))))
            cuts.sort()
            if len(set(cuts)) != n:
                continue
            pieces = [keys[a:b] for a, b in zip([0] + cuts, cuts + [len(keys)])]
            if all(len(runs(p)[0]) >= min_piece_keys for p in pieces):
                return cuts
        n -= 1
    return []


def _chunk_meta(sent: dict, sp: str) -> dict:
    keys = [c[sp] for c in sent["chunks"]]
    return {"form": "chunk", "sp": sp, "keys": keys, "target_keys": list(keys), "cuts": [], "n_lift": 0,
            "cut_at_boundary": [], "cut_in_double": [], "retouch": False}


def _jitter(style: dict, rng) -> dict:
    """1 本ごとの速さの揺らし（v0 × exp(N(0, 0.1))）。継ぎ合わせの設定なら、stitch.jitter_speed（同じ幅）を使う。"""
    if "over" in style:
        import stitch
        return stitch.jitter_speed(style, rng)
    return dict(style, v0=style["v0"] * float(np.exp(rng.normal(0, 0.1))))


def synth_form(sent: dict, rng, form: str, *, style: dict | None = None, spelling: str | None = None,
               dwell: DwellConfig = DwellConfig(), lift: LiftOpts = LiftOpts(), synth: str = "v1",
               merge: MergeOpts = MergeOpts(), layout: str = "v1") -> tuple[list[np.ndarray], dict]:
    """1 文の合成軌跡を、形 form（chunk・one・lift1・lift2・merge）で作る。返り値は（なぞりごとの軌跡のリスト, 記録）。

    乱数を引く順番（固定。変えると評価の軌跡が変わる。検査 T2 で指紋を固定している）:
      1. style が None なら random_style(rng)
      2. spelling が None なら rng.random() < 0.5 でヘボン式／訓令式
      3. 離れた形だけ：choose_cuts（切る位置）
      4. なぞりごとに：速さの揺らし v0 × exp(rng.normal(0, 0.1)) → synth_stroke(綴り, POS, rng, dwell=dwell, **style) を 1 回

    形ごとの中身:
      chunk       ：swipe_llm.synth_sentence をそのまま呼ぶ（今の文節ごとの合成）。
      one         ：文全体の綴りで 4 を 1 回。synth_stroke は 1 回だけ。1 文節の文では chunk と同じ軌跡になる。
      lift1・lift2：文全体の綴りを 1・2 か所で切り、切れ端ごとに 4。切れ端の綴りをつなぐと、文全体の綴りにちょうど戻る。
                    続きは、次のキーの上から新しく始まる（きれいに区切り直した入力。うっかり離れた入力ではない）。
                    lift.retouch=True なら、2 本目以降は、前の切れ端の最後のキーを頭に足した綴りでなぞる
                    （前の最後と次の最初が同じキーなら足さない。目標の綴りは変えない。評価の参考の条件 lift1r だけが使う）。
      merge       ：（2026-12-15）3 の所で、p = rng.uniform(merge.p_lo, merge.p_hi) を 1 回、続けて文節の切れ目ごとに rng.random() < p なら離す。
                    まとめた文節の綴りは、読みをつないでから 1 回だけローマ字にする（span_keys）。

    layout="iphone"（2026-12-15）なら、iPhone の配置（2 段目を半キーずらさない）のキーをねらって合成し、iphone_to_v1 で学習の配置の座標に直す
    （iPhone の配置で集めた本物の線と同じ通り道）。既定の "v1" は、これまでと同じ（乱数の列も同じ）。

    記録：form、sp、keys（なぞりごとの、実際になぞった綴り）、target_keys（なぞりごとの目標の綴り）、cuts（切った位置）、
          n_lift（実際に切れた数）、cut_at_boundary・cut_in_double（切った位置ごと。文節の境目か、同じキーの連続の中か）、retouch。
    """
    if form not in TRAIN_FORMS:
        raise ValueError(f"知らない形: {form!r}（選べるのは {', '.join(TRAIN_FORMS)}）")
    if layout not in LAYOUTS:
        raise ValueError(f"知らない配置: {layout!r}（選べるのは {', '.join(LAYOUTS)}）")
    if layout == "iphone":
        pos, fix = POS_IPHONE, iphone_to_v1
    else:
        pos, fix = POS, (lambda a: a)
    stroke_fn, style_fn, sentence_fn = synth_fns(synth)        # synth="v1" なら、これまでと同じ関数（synth="real" は 2026-12-14 追加）
    if style is None:
        style = style_fn(rng)
    if "over" in style:                                        # 継ぎ合わせ（stitch.py）：1 文で共通の速さを先に決める
        import stitch
        style = stitch.sentence_style(style, rng)
    sp = spelling if spelling is not None else ("hepburn" if rng.random() < 0.5 else "kunrei")

    if form == "chunk" and layout == "v1":
        return sentence_fn(sent, rng, dwell, style=style, spelling=sp), _chunk_meta(sent, sp)
    if form in ("chunk", "merge"):
        n = len(sent["chunks"])
        if form == "merge":
            p = rng.uniform(merge.p_lo, merge.p_hi)
            cut = [0] + [i for i in range(1, n) if rng.random() < p] + [n]
            keys = [span_keys(sent, a, b, sp) for a, b in zip(cut, cut[1:])]
        else:                                                   # iPhone の配置の文節ごと（1 本ずつの作り方は synth_sentence と同じ）
            cut, keys = list(range(n + 1)), [c[sp] for c in sent["chunks"]]
        trajs = []
        for k in keys:
            st = _jitter(style, rng)
            trajs.append(fix(stroke_fn(k, pos, rng, dwell=dwell, **st)))
        return trajs, {"form": form, "sp": sp, "keys": keys, "target_keys": list(keys), "cuts": cut[1:-1], "n_lift": int(len(keys) - 1),
                       "cut_at_boundary": [True] * (len(keys) - 1), "cut_in_double": [], "retouch": False, "layout": layout}

    whole = sentence_keys(sent, sp)
    bounds = chunk_bounds(sent, sp)
    cuts = choose_cuts(whole, N_LIFT[form], rng, bounds, lift.p_cut_boundary, lift.min_piece_keys) if N_LIFT[form] else []
    targets = [whole[a:b] for a, b in zip([0] + cuts, cuts + [len(whole)])]
    keys = list(targets)
    if lift.retouch:
        for j in range(1, len(keys)):
            if targets[j - 1][-1] != targets[j][0]:
                keys[j] = targets[j - 1][-1] + targets[j]
    trajs = []
    for k in keys:
        st = _jitter(style, rng)
        trajs.append(fix(stroke_fn(k, pos, rng, dwell=dwell, **st)))
    bset = set(bounds)
    meta = {"form": form, "sp": sp, "keys": keys, "target_keys": targets, "cuts": [int(c) for c in cuts], "n_lift": int(len(cuts)),
            "cut_at_boundary": [bool(c in bset) for c in cuts], "cut_in_double": [bool(whole[c - 1] == whole[c]) for c in cuts],
            "retouch": bool(lift.retouch)}
    return trajs, meta


# ---------------------------------------------------------------- 合成器の選び方（2026-12-14 追加）
SYNTHS = ("v1", "real", "stitch", "stitcho", "stitchod")      # v1：common/synth2.py（実験 1 までの合成）。real：realsynth.py（本物の線に近づけた合成）


LAYOUTS = ("v1", "iphone")   # 合成でねらうキーの配置（2026-12-15）。iphone は、合成したあとで学習の配置の座標に直す
POS_IPHONE = {c: np.asarray(p, dtype=float) - np.array([0.5 if abs(float(p[1]) - 1.0) < 1e-9 else 0.0, 0.0]) for c, p in POS.items()}


def load_corpus(split: str = "train", tag: str = "") -> Corpus:
    """学習・評価の文と単語。tag があれば、読みを直した版（sentences_<split>_<tag>.jsonl・words_<tag>.jsonl。fix_readings.py が作る）を読む。"""
    if not tag:
        return Corpus(split)
    c = Corpus.__new__(Corpus)
    c.sents = load_jsonl(DATA / f"sentences_{split}_{tag}.jsonl")
    c.words = load_jsonl(DATA / f"words_{tag}.jsonl")
    f = np.array([w["count"] for w in c.words])
    c.wp = f / f.sum()
    return c


def synth_fns(synth: str = "v1"):
    """合成器の名前 → (1 本の合成, ばらつきの設定, 文節ごとの合成)。v1 なら、これまでと同じ関数そのもの（乱数の列も同じ）。"""
    if synth == "v1":
        return synth_stroke, random_style, synth_sentence
    if synth == "real":
        import realsynth
        return realsynth.synth_stroke_real, realsynth.random_style_real, realsynth.synth_sentence_real
    if synth in ("stitch", "stitcho", "stitchod"):                              # 英語の本物の線の継ぎ合わせ（stitch.py）。o は折り返しの行き過ぎつき、d は重なる文字での止まりつき
        import stitch
        return stitch.stroke_stitch, {"stitch": stitch.style_stitch, "stitcho": stitch.style_stitch_over, "stitchod": stitch.style_stitch_dwell}[synth], stitch.sentence_stitch
    raise ValueError(f"知らない合成器: {synth!r}（選べるのは {', '.join(SYNTHS)}）")


# ---------------------------------------------------------------- 評価だけの加工（学習には使わない）

def _cum_path(traj: np.ndarray) -> np.ndarray:
    """点ごとの、始点からの道のり（キー幅）。"""
    seg = np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _nearest_key(xy) -> tuple[str, float]:
    """点に最も近いキー（27 キーの中から）と、その中心までの距離。"""
    d = np.linalg.norm(KEY_XY.astype(float) - np.asarray(xy, dtype=float)[None, :], axis=1)
    j = int(d.argmin())
    return SYMBOLS[j], float(d[j])


def _median_speed(traj: np.ndarray) -> float:
    """その線の速さ（点の間の距離 ÷ 時間）の中央値。動いた区間だけで数える。"""
    seg = np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1)
    sp = seg / np.maximum(np.diff(traj[:, 2]), 1e-4)
    return float(np.median(sp[sp > 0])) if np.any(sp > 0) else 1.0


def _end_speed(traj: np.ndarray, window: float = 0.05) -> float:
    """線の終わりの速さ（最後の window 秒の間に動いた距離 ÷ 時間。点が足りなければ最後の 2 点）。"""
    t = traj[:, 2]
    k = min(len(traj), max(2, int((t >= t[-1] - window).sum())))
    return float(np.linalg.norm(traj[-1, :2] - traj[-k, :2]) / max(t[-1] - t[-k], 1e-4))


def cut_traj(traj: np.ndarray, rng, opts: CutOpts = CutOpts()) -> tuple[list[np.ndarray], dict]:
    """軌跡（(n, 3) の配列）を、作り直さずに 2 本に分ける（動いている途中で指が離れ、同じ場所から続ける形。評価の条件 cut1）。

    乱数を引く順番：rng.uniform(lo, hi) を 1 回引き、道のりがその割合を越えた最初の点 c で切る。
    1 本目は traj[:c+1]、2 本目は traj[c:]（切った点は両方に入る。2 本目の時刻は 0 から数え直す）。
    どちらかの道のりが min_path より短ければ引き直す（合わせて CUT_TRIES 回）。だめなら切らない（1 本のまま返し、n_lift = 0）。
    入力の配列は書き換えない（写しを返す）。

    記録：n_lift（0 か 1）、cut_index（切った点の番号）、cut_frac（切った点までの道のりの割合）、drawn_frac（引いた割合）、
          near_key・near_dist（切った点に最も近いキーと距離）、speed_ratio（切った点での速さ ÷ その線の速さの中央値）、
          paths（2 本の道のり）、tries（引いた回数）。
    """
    traj = np.array(traj, dtype=float)
    cum = _cum_path(traj)
    total = float(cum[-1])
    for k in range(1, CUT_TRIES + 1):
        frac = float(rng.uniform(opts.lo, opts.hi))
        c = int(np.searchsorted(cum, frac * total, side="right"))
        if 1 <= c <= len(traj) - 2 and cum[c] >= opts.min_path and total - cum[c] >= opts.min_path:
            break
    else:
        return [traj], {"n_lift": 0, "cut_index": None, "cut_frac": None, "drawn_frac": None, "near_key": None, "near_dist": None,
                        "speed_ratio": None, "paths": [total], "tries": int(CUT_TRIES)}
    first, second = traj[: c + 1].copy(), traj[c:].copy()
    second[:, 2] -= second[0, 2]
    key, dist = _nearest_key(traj[c, :2])
    meta = {"n_lift": 1, "cut_index": int(c), "cut_frac": float(cum[c] / total), "drawn_frac": frac, "near_key": key, "near_dist": dist,
            "speed_ratio": float(_end_speed(first) / max(_median_speed(traj), 1e-9)),
            "paths": [float(cum[c]), float(total - cum[c])], "tries": int(k)}
    return [first, second], meta


def add_pauses(traj: np.ndarray, rng, opts: PauseOpts = PauseOpts()) -> tuple[np.ndarray, dict]:
    """軌跡に、後から止まりを入れる（次の語を思い出して止まる形。評価の条件 onep）。

    乱数を引く順番：止まりの数 rng.integers(n_min, n_max + 1) → 止まりごとに、位置 rng.uniform(lo, hi)、長さ rng.uniform(dur_min, dur_max)。
    位置は、もとの軌跡で、道のりがその割合を越えた最初の点。その点を round(長さ × 60) 個複製し（座標は同じ。時刻は 1/60 秒ずつ進める）、
    後ろの点の時刻を同じだけ遅らせる。座標の列は変わらない（道のりも、特徴量の位置も同じ。変わるのは止まりの値と、複製されるフレームだけ）。
    入力の配列は書き換えない（写しを返す）。

    記録：n_pauses、added_s（延びた時間の合計）、pauses（止まりごとに index（もとの軌跡での点の番号）、frac（道のりの割合）、drawn_frac、
          dur（引いた長さ）、n_dup（複製した点の数）、near_key・near_dist（最も近いキーと距離））。
    """
    traj = np.array(traj, dtype=float)
    cum = _cum_path(traj)
    total = float(cum[-1])
    n = len(traj)
    recs, dups = [], {}
    for _ in range(int(rng.integers(opts.n_min, opts.n_max + 1))):
        frac = float(rng.uniform(opts.lo, opts.hi))
        dur = float(rng.uniform(opts.dur_min, opts.dur_max))
        j = min(int(np.searchsorted(cum, frac * total, side="right")), n - 1)
        m = int(round(dur * RATE))
        key, dist = _nearest_key(traj[j, :2])
        recs.append({"index": int(j), "frac": float(cum[j] / total) if total > 0 else 0.0, "drawn_frac": frac, "dur": dur, "n_dup": m,
                     "near_key": key, "near_dist": dist})
        dups.setdefault(j, []).append(m)
    rows, shift = [], 0
    for j in range(n):
        x, y, t = traj[j]
        rows.append((x, y, t + shift / RATE))
        for m in dups.get(j, ()):
            rows.extend((x, y, t + (shift + q) / RATE) for q in range(1, m + 1))
            shift += m
    out = np.asarray(rows, dtype=float)
    return out, {"n_pauses": int(len(recs)), "added_s": float(shift / RATE), "pauses": recs}


# ---------------------------------------------------------------- 長さ

def embed_len(n_frames: int) -> int:
    """なぞり 1 本（特徴量 n_frames フレーム）の、つなぎ部のあとの埋め込みの数。読み取り部で 1/2、つなぎ部で 1/STACK になる。"""
    return int((((int(n_frames) - 1) // 2 + 1) + STACK - 1) // STACK)


def context_len(frame_lens, n_target: int, n_prompt: int) -> int:
    """LLM に入る文脈の長さ：Σ 埋め込みの数 ＋ 区切り（本数−1）＋ 印 ＋ 目標のトークン数。

    学習では n_target は目標のトークン数。評価では、これから書くトークンの数（MAX_NEW）を入れる。
    """
    frame_lens = list(frame_lens)
    return int(sum(embed_len(n) for n in frame_lens) + (len(frame_lens) - 1) + int(n_prompt) + int(n_target))


def length_reason(frame_lens, n_target: int, n_prompt: int, max_stroke: int, max_sent: int, max_ctx: int) -> str | None:
    """長さの上限を超えた理由（先に当たったもの）。"stroke"：1 本が上限超え／"sent"：1 文の合計が上限超え／"ctx"：文脈の上限超え／None：超えていない。

    切り詰めはどこにもない。超えた例は、学習では外して数え、評価では印を付ける。
    """
    frame_lens = list(frame_lens)
    if max(frame_lens) > max_stroke:
        return "stroke"
    if sum(frame_lens) > max_sent:
        return "sent"
    if context_len(frame_lens, n_target, n_prompt) > max_ctx:
        return "ctx"
    return None


def ctc_fits(n_frames: int, keys: str) -> bool:
    """CTC の目標（綴り）が、読み取り部の出力の長さに入るか。同じ文字が続く所には、間に空白のフレームが 1 つ要る。

    入らない例は、CTC の損失が（zero_infinity で）0 になって気づけないので、学習データから外す。
    """
    rep = sum(a == b for a, b in zip(keys, keys[1:]))
    return bool((int(n_frames) - 1) // 2 + 1 >= len(keys) + rep)


# ---------------------------------------------------------------- 評価用の軌跡（モデルによらない）

def fingerprint(feats_list) -> str:
    """全なぞりの特徴量（float32 のバイト列と形）の sha1。比べる結果どうしで、同じ軌跡を測ったことを確かめるのに使う。"""
    h = hashlib.sha1()
    for f in feats_list:
        a = np.ascontiguousarray(f, dtype=np.float32)
        h.update(str(tuple(a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def make_eval_items(idxs, conds, seed: int = EVAL_SEED, lift: LiftOpts = LiftOpts(), cut: CutOpts = CutOpts(),
                    pause: PauseOpts = PauseOpts(), keep_traj: bool = False) -> dict[str, list[dict]]:
    """評価用の文（sentences_test の 800 文）の、条件ごとの固定の軌跡を作る。返り値は 条件 → 項目のリスト（idxs の順）。

    手順:
      ① rng = default_rng(99) で、800 文を必ず全部、先頭から順に、style = random_style(rng) → sp（rng.random() < 0.5）→
         synth_sentence(s, rng, dwell=DwellConfig(), style=style, spelling=sp)。これが chunk の軌跡で、eval_decode.py と同じ。
         文ごとの style と sp を覚える。
      ② one・lift1・lift2・lift1r は、idxs の文だけ、default_rng([seed, COND_CODE[条件], 文の番号]) で
         synth_form(s, rng, 形, style=その文の style, spelling=その文の sp, lift=…)。lift1r は lift1 を retouch=True で呼ぶ
         （乱数が同じなので、切る位置は同じ文の lift1 と同じ）。
      ③ cut1・onep は、まず同じ文の one の軌跡を作る（② と同じ乱数。one の条件の配列と完全に同じ）。
         次に default_rng([seed, COND_CODE[条件], 文の番号]) で cut_traj／add_pauses を掛ける。
    文を絞っても、条件を足しても、ほかの軌跡は変わらない。長い文も外さない（印を付けるだけ）。

    項目：idx、cond、feats（なぞりごとの特徴量）、gold_r（カタカナの読み）、gold_s（文）、sp、meta（synth_form の記録。cut1 は
          target_keys が None・keys が文全体の綴り 1 つ・cut に加工の記録。onep は one と同じ＋ pause に止まりの記録）、
          info（sentence_info）、frames（なぞりごとのフレーム数）、max_frames（最長の 1 本）、
          over_cap（1 本か合計が OS_MAX_FRAMES 超）、ctx_over（これから書く MAX_NEW トークンも入れて、文脈の上限超え）、fp（指紋）。
          keep_traj=True なら trajs（軌跡）も入れる（検査用）。
    """
    idxs = [int(i) for i in idxs]
    conds = list(conds)
    bad = [c for c in conds if c not in COND_CODE]
    if bad:
        raise ValueError(f"知らない条件: {bad}（選べるのは {', '.join(COND_CODE)}）")
    sents = Corpus("test").sents
    if any(not 0 <= i < len(sents) for i in idxs):
        raise ValueError(f"文の番号が範囲の外: 0〜{len(sents) - 1}")

    want = set(idxs)
    rng = np.random.default_rng(CHUNK_SEED)
    styles, sps, chunk_trajs = [], [], {}
    for i, s in enumerate(sents):                              # ① 必ず全部（乱数が 1 本の流れなので、途中を飛ばせない）
        style = random_style(rng)
        sp = "hepburn" if rng.random() < 0.5 else "kunrei"
        trajs = synth_sentence(s, rng, dwell=DwellConfig(), style=style, spelling=sp)
        styles.append(style); sps.append(sp)
        if i in want:
            chunk_trajs[i] = trajs

    one_cache: dict[int, tuple] = {}

    def one_of(i):
        if i not in one_cache:
            one_cache[i] = synth_form(sents[i], np.random.default_rng([seed, COND_CODE["one"], i]), "one", style=styles[i], spelling=sps[i])
        return one_cache[i]

    def build(cond, i):
        s = sents[i]
        if cond == "chunk":
            return chunk_trajs[i], _chunk_meta(s, sps[i])
        if cond == "one":
            trajs, meta = one_of(i)
            return trajs, dict(meta)
        if cond in ("lift1", "lift2", "lift1r"):
            form = "lift1" if cond == "lift1r" else cond
            opts = replace(lift, retouch=True) if cond == "lift1r" else lift
            return synth_form(s, np.random.default_rng([seed, COND_CODE[cond], i]), form, style=styles[i], spelling=sps[i], lift=opts)
        trajs, meta = one_of(i)
        rng_c = np.random.default_rng([seed, COND_CODE[cond], i])
        if cond == "cut1":
            parts, rec = cut_traj(trajs[0], rng_c, cut)
            return parts, dict(meta, target_keys=None, n_lift=int(rec["n_lift"]), cut=rec)
        out, rec = add_pauses(trajs[0], rng_c, pause)             # onep
        return [out], dict(meta, pause=rec)

    res: dict[str, list[dict]] = {}
    for cond in conds:
        items = []
        for i in idxs:
            s = sents[i]
            trajs, meta = build(cond, i)
            feats = [featurize(t) for t in trajs]
            frames = [int(len(f)) for f in feats]
            item = {"idx": int(i), "cond": cond, "feats": feats,
                    "gold_r": jaconv.hira2kata(sentence_reading(s)), "gold_s": s["surface"], "sp": sps[i],
                    "meta": meta, "info": sentence_info(s, sps[i]),
                    "frames": frames, "max_frames": int(max(frames)),
                    "over_cap": bool(max(frames) > OS_MAX_FRAMES or sum(frames) > OS_MAX_FRAMES),
                    "ctx_over": bool(context_len(frames, MAX_NEW, N_PROMPT) > MAX_CTX),
                    "fp": fingerprint(feats)}
            if keep_traj:
                item["trajs"] = trajs
            items.append(item)
        res[cond] = items
    return res


# ---------------------------------------------------------------- 一体型の学習データ（文の入力の形を混ぜる）

def parse_mix(text: str, allowed) -> list[tuple[str, float]]:
    """割合の指定 "one:0.5,chunk:0.5" → [(名前, 割合), …]。書いた順を保ち、合計が 1 になるように直す。

    知らない名前・負の値（数でない値）・合計 0・同じ名前の重なり・「名前:割合」でない書き方は ValueError。
    割合 0 の名前は、書いたまま残す（データのクラスの側で、選ばれない名前として落とす）。
    """
    allowed = tuple(allowed)
    out: list[tuple[str, float]] = []
    for part in str(text).split(","):
        name, sep, val = part.strip().partition(":")
        name = name.strip()
        if not sep or not name:
            raise ValueError(f"割合の指定が「名前:割合」の形でない: {part!r}（{text!r}）")
        if name not in allowed:
            raise ValueError(f"知らない名前: {name!r}（選べるのは {', '.join(allowed)}）")
        if name in [k for k, _ in out]:
            raise ValueError(f"同じ名前が 2 回出ている: {name!r}（{text!r}）")
        try:
            v = float(val)
        except ValueError:
            raise ValueError(f"割合が数でない: {part!r}（{text!r}）") from None
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"割合が負か、有限でない: {part!r}（{text!r}）")
        out.append((name, v))
    total = sum(v for _, v in out)
    if total <= 0:
        raise ValueError(f"割合の合計が 0: {text!r}")
    return [(name, v / total) for name, v in out]


def _mix_pairs(mix, allowed) -> list[tuple[str, float]]:
    """データのクラスの引数（文字列か、(名前, 割合) の並びか、辞書）を、parse_mix と同じ検査を通して、合計 1 の並びに直す。

    すでに合計が 1 の並び（parse_mix の返り値など）は、値を変えずに返す（文字列で渡しても、parse_mix の返り値で渡しても、同じ流れになる）。
    """
    if isinstance(mix, str):
        return parse_mix(mix, allowed)
    if isinstance(mix, dict):
        mix = list(mix.items())
    given = [(str(k), float(v)) for k, v in mix]
    pairs = parse_mix(",".join(f"{k}:{v!r}" for k, v in given), allowed)       # 名前と値の検査、合計 1 への直し
    return given if abs(sum(v for _, v in given) - 1.0) <= 1e-12 else pairs


def _pick(pairs, u: float) -> str:
    """割合の累積で、名前を 1 つ選ぶ（u は 0 以上 1 未満の乱数）。丸めで累積が 1 に届かなかったときは、割合が正の最後の名前。"""
    acc = 0.0
    for name, p in pairs:
        acc += p
        if u < acc:
            return name
    return [name for name, p in pairs if p > 0][-1]


class MixedFormSamples(IterableDataset):
    """一体型の学習用：文（1 − p_word）と単語（p_word）。文は、入力の形（FORMS）を forms の割合で混ぜる。毎回、合成軌跡を作り直す。

    乱数は 2 つに分けてある（w は子プロセスの番号。子プロセスなしは 0。n は子プロセスごとの例の番号で、1 から）:
      文の流れ   rs = default_rng([seed, w, 0])    … どの文・単語か、ばらつき（random_style）、綴りの方式
      形と軌跡   rt = default_rng([seed, w, 1, n]) … 形の抽選（u = rt.random()。単語でも、形が 1 つでも必ず引く）と、合成（synth_form）
    1 例につき rs から引く順番：rs.random() < p_word → 単語なら「頻度で／一様に」を半々（SentenceSamples と同じ引き方）、
    文なら rs.integers → random_style(rs) → rs.random() < 0.5 でヘボン式／訓令式。
    文の流れは、外したかどうかに関係なく 1 例につき同じ回数だけ進む。だから、同じ種・同じ子プロセスの数なら、forms が違っても、
    子プロセスごとの列は、同じ文が同じ順に、同じばらつき・同じ綴りで出る（外れた例が抜けるだけ）。文節ごとの形に当たった例は、軌跡まで同じ。
    子プロセスが 2 個以上のとき、全体の並びは「抜けるだけ」にはならない（例を突き合わせるときは、付け札の (w, n) を使う）。

    長さの上限（1 本・1 文の合計・文脈）を超えた例は、切り詰めずに外す。外した印は別の例として流さず、
    次に出す例の付け札 skipped に [形, 理由] のリストで付けて運ぶ。
    出すのは (なぞりごとの特徴量のリスト, 目標のトークン列, 付け札)。付け札は
      {"form"（word・chunk・one・lift1・lift2）, "n_lift"（実際に切れた数）, "n", "w", "sid"（文の番号。単語は −1−番号）, "sp", "skipped"}
    で、値は文字列・Python の数・リストだけ（numpy の数を入れると、DataLoader がテンソルに変え、JSON に書けなくなる）。

    今の SentenceSamples と同じ乱数の列にはならない（種の作り方が違う）。これまでの学習を再現するときは、これまでの道を使う。
    学習用の文と単語だけを使う（Corpus("train")）。
    """

    def __init__(self, size: str = "small", seed: int = 0, p_word: float = 0.3, forms=(("chunk", 1.0),),
                 max_stroke_frames: int = MAX_FRAMES, max_sent_frames: int = MAX_SENT_FRAMES, max_ctx: int = MAX_CTX,
                 n_prompt: int = N_PROMPT, lift: LiftOpts = LiftOpts(), dwell: DwellConfig = DwellConfig(), synth: str = "v1",
                 merge: MergeOpts = MergeOpts(), p_iphone: float = 0.0, corpus: str = ""):
        if int(seed) < 0:
            raise ValueError(f"種は 0 以上にする: {seed}")
        if lift.retouch:
            raise ValueError("学習に使う離れた形は「次のキーから続ける」形だけ（retouch=True は評価の参考の条件だけ）")
        self.size, self.seed, self.p_word = size, int(seed), float(p_word)
        self.forms = _mix_pairs(forms, TRAIN_FORMS)
        if not 0.0 <= float(p_iphone) <= 1.0:
            raise ValueError(f"iPhone の配置の割合は 0〜1 にする: {p_iphone}")
        self.merge, self.p_iphone, self.corpus = merge, float(p_iphone), str(corpus)   # 2026-12-15 追加。既定はこれまでと同じ列
        self.max_stroke_frames, self.max_sent_frames = int(max_stroke_frames), int(max_sent_frames)
        self.max_ctx, self.n_prompt = int(max_ctx), int(n_prompt)
        self.lift, self.dwell = lift, dwell
        synth_fns(synth)                                            # 名前を確かめる
        self.synth = synth

    def __iter__(self):
        wi = get_worker_info()
        w = int(wi.id) if wi else 0
        style_fn = synth_fns(getattr(self, "synth", "v1"))[1]
        rs = np.random.default_rng([self.seed, w, 0])              # 文の流れ
        corpus = load_corpus("train", self.corpus)
        tok = load_tokenizer(self.size)
        n, skipped = 0, []
        while True:
            n += 1
            if rs.random() < self.p_word:
                i = int(rs.choice(len(corpus.words), p=corpus.wp) if rs.random() < 0.5 else rs.integers(len(corpus.words)))
                sent, sid, word = corpus.words[i], -1 - i, True
            else:
                i = int(rs.integers(len(corpus.sents)))
                sent, sid, word = corpus.sents[i], i, False
            style = style_fn(rs)
            sp = "hepburn" if rs.random() < 0.5 else "kunrei"
            rt = np.random.default_rng([self.seed, w, 1, n])       # この例の「形と軌跡」の乱数
            u = rt.random()                                        # 形の抽選（単語でも、形が 1 つでも必ず引く）
            form = "word" if word else _pick(self.forms, u)
            layout = "iphone" if self.p_iphone > 0 and rt.random() < self.p_iphone else "v1"      # 割合 0 なら乱数を引かない（これまでの列のまま）
            trajs, meta = synth_form(sent, rt, "chunk" if word else form, style=style, spelling=sp, dwell=self.dwell, lift=self.lift,
                                     synth=getattr(self, "synth", "v1"), merge=self.merge, layout=layout)
            feats = [featurize(t) for t in trajs]
            tgt = target_ids(tok, sent)
            reason = length_reason([len(f) for f in feats], len(tgt), self.n_prompt, self.max_stroke_frames, self.max_sent_frames, self.max_ctx)
            if reason:
                skipped.append([form, reason])
                continue
            yield feats, tgt, {"form": form, "n_lift": int(meta["n_lift"]), "n": int(n), "w": int(w), "sid": int(sid), "sp": sp,
                               "skipped": skipped}
            skipped = []


def out_dir_of(args, here) -> Path:
    """出力先：--out_dir があればそれ、なければ here / "results"（train_llm.py の出力先と同じ式。相対パスは今いるフォルダから）。"""
    out = getattr(args, "out_dir", "")
    return Path(out) if out else Path(here) / "results"


def new_stats() -> dict:
    """strip_meta・log_lengths が数を足していく入れ物（空の辞書を渡しても同じ。足りない項目は作る）。

    emitted    ：形ごとの出した数
    skipped    ：形ごと・理由ごとの外した数（stroke：1 本が上限超え／sent：1 文の合計が上限超え／ctx：文脈の上限超え）
    n_lift     ：離れた形（lift1・lift2）ごとの、実際に切れた数の内訳（短い綴りでは、切る数が減る）
    checked    ：外した割合を確かめ終わった形
    batches    ：log_lengths を通ったバッチの数
    max_stroke・max_ctx        ：前に stats_snapshot を呼んでからの、最長の 1 本（フレーム）・最長の文脈（トークン）
    max_stroke_all・max_ctx_all：始めからの最大
    """
    return {"emitted": {}, "skipped": {}, "n_lift": {}, "checked": [], "batches": 0,
            "max_stroke": 0, "max_ctx": 0, "max_stroke_all": 0, "max_ctx_all": 0}


def _fill_stats(stats: dict) -> dict:
    for k, v in new_stats().items():
        stats.setdefault(k, v)
    return stats


def strip_meta(it, stats: dict):
    """MixedFormSamples の例から付け札を外して (特徴量, 目標) にする（既存の batches_from にそのまま渡せる形）。

    stats に、形ごとの出した数・外した数（形 × 理由）・離れた回数を足す。
    一筆・離れた形（one・lift1・lift2）は、形ごとに SKIP_CHECK_N（200）回引いた時点で、その形の外した割合が 5 割を超えていたら
    RuntimeError（上限の付け忘れ。一筆を混ぜるのに 1 本の上限が 256 のまま、など）。
    """
    _fill_stats(stats)
    for feats, tgt, tag in it:
        for form, reason in tag["skipped"]:
            d = stats["skipped"].setdefault(str(form), {})
            d[str(reason)] = d.get(str(reason), 0) + 1
        form = str(tag["form"])
        stats["emitted"][form] = stats["emitted"].get(form, 0) + 1
        if N_LIFT.get(form, 0) > 0 or form == "merge":
            d = stats["n_lift"].setdefault(form, {})
            k = str(int(tag["n_lift"]))
            d[k] = d.get(k, 0) + 1
        for f in TRAIN_FORMS:
            if f == "chunk" or f in stats["checked"]:
                continue
            n_skip = sum(stats["skipped"].get(f, {}).values())
            drawn = n_skip + stats["emitted"].get(f, 0)
            if drawn >= SKIP_CHECK_N:
                stats["checked"].append(f)
                if n_skip > SKIP_CHECK_RATE * drawn:
                    raise RuntimeError(f"形 {f} を {drawn} 回引いたうち、{n_skip} 回が長さの上限で外れた（{stats['skipped'].get(f)}）。"
                                       "上限の付け忘れではないか（一筆の実験では --max_stroke_frames 1024 --max_sent_frames 1024）")
        yield feats, tgt


def mps_mem(device: str | None = None) -> int | None:
    """MPS が確保しているメモリ（バイト。torch.mps.driver_allocated_memory）。MPS を使っていなければ None。

    device を渡せば、"mps" のときだけ測る。渡さなければ、MPS の上にテンソルがあるときだけ測る
    （driver_allocated_memory は、MPS を使っていなくても 0 にならない）。
    """
    if device is not None and str(device) != "mps":
        return None
    if not torch.backends.mps.is_available():
        return None
    if device is None and torch.mps.current_allocated_memory() <= 0:
        return None
    return int(torch.mps.driver_allocated_memory())


def log_lengths(batches, stats: dict, path, n_prompt: int, max_ctx: int, device: str | None = None):
    """一体型のバッチ（batches_from が出す (x, lens, counts, targets)）を 1 つ通すたびに、長さの記録を JSONL に 1 行書く。バッチの中身は変えない。

    1 行の項目:
      i（何番目か。1 から）、t（開始からの秒）、wait_s（データを待った秒）、
      since_prev_s（前のバッチを渡してから、次を頼まれるまでの秒 ＝ 前のバッチの計算の時間。最初のバッチは null）、
      n_sent（文の数）、n_strokes（なぞりの本数）、max_stroke（最長の 1 本）、max_sent（1 文の合計の最大）、T（詰めたあとの長さ）、
      max_ctx（文脈の長さの最大）、emitted・skipped（形ごとの出した数と外した数。ここまでの合計。データを先読みするので、
      このバッチまでの数ではなく、データの流れから取り出した分の数）、mps_mem（MPS のメモリ。MPS でなければ null）。
    文脈の長さの最大が max_ctx を超えていたら、行を書いたあとで AssertionError（計算に入る前に止める）。
    path は上書きで開く（同じ名前があるかどうかは、呼ぶ側が先に確かめる）。
    """
    _fill_stats(stats)
    path = Path(path)
    t0, t_prev, k = time.time(), None, 0
    with open(path, "w", encoding="utf-8") as f:
        while True:
            t_a = time.time()
            try:
                batch = next(batches)
            except StopIteration:
                return
            t_b = time.time()
            k += 1
            x, lens, counts, targets = batch
            ls = [int(v) for v in (lens.tolist() if hasattr(lens, "tolist") else lens)]
            sent_frames, ctxs, a = [], [], 0
            for c, tgt in zip(counts, targets):
                fl = ls[a:a + int(c)]
                a += int(c)
                sent_frames.append(sum(fl))
                ctxs.append(context_len(fl, len(tgt), n_prompt))
            rec = {"i": int(k), "t": round(t_b - t0, 4), "wait_s": round(t_b - t_a, 4),
                   "since_prev_s": None if t_prev is None else round(t_a - t_prev, 4),
                   "n_sent": int(len(counts)), "n_strokes": int(len(ls)), "max_stroke": int(max(ls)), "max_sent": int(max(sent_frames)),
                   "T": int(x.shape[1]), "max_ctx": int(max(ctxs)),
                   "emitted": dict(stats["emitted"]), "skipped": {form: dict(d) for form, d in stats["skipped"].items()},
                   "mps_mem": mps_mem(device)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            stats["batches"] += 1
            for key, v in (("max_stroke", rec["max_stroke"]), ("max_ctx", rec["max_ctx"])):
                stats[key] = max(stats[key], v)
                stats[key + "_all"] = max(stats[key + "_all"], v)
            if rec["max_ctx"] > max_ctx:
                raise AssertionError(f"バッチ {k} の文脈の長さ {rec['max_ctx']} が上限 {max_ctx} を超えている（データの側で外れているはず）")
            t_prev = time.time()
            yield batch


def stats_snapshot(stats: dict) -> dict:
    """ログ用の控え：前に呼んでからの最長の 1 本・最長の文脈と、形ごとの出した数・外した数（ここまでの合計）。区間の最大は 0 に戻す。

    返す辞書は、そのまま _history.json に入る（名前は os_ で始める。値は数と辞書だけ）。
    """
    _fill_stats(stats)
    snap = {"os_max_stroke": int(stats["max_stroke"]), "os_max_ctx": int(stats["max_ctx"]), "os_batches": int(stats["batches"]),
            "os_emitted": {k: int(v) for k, v in stats["emitted"].items()},
            "os_skipped": {form: {r: int(v) for r, v in d.items()} for form, d in stats["skipped"].items()},
            "os_n_lift": {form: {r: int(v) for r, v in d.items()} for form, d in stats["n_lift"].items()}}
    stats["max_stroke"] = 0
    stats["max_ctx"] = 0
    return snap


def stats_line(snap: dict) -> str:
    """stats_snapshot の控えを、ログの 1 行にする。"""
    names = [f for f in ("word",) + FORMS if f in snap["os_emitted"] or f in snap["os_skipped"]]
    names += sorted(f for f in set(snap["os_emitted"]) | set(snap["os_skipped"]) if f not in names)
    parts = []
    for f in names:
        sk = snap["os_skipped"].get(f, {})
        why = "（" + "・".join(f"{r} {v}" for r, v in sorted(sk.items())) + "）" if sk else ""
        parts.append(f"{f} {snap['os_emitted'].get(f, 0)}／{sum(sk.values())}{why}")
    return (f"形ごとの出した数／外した数: {'、'.join(parts) if parts else 'なし'}"
            f" ｜この間の最長の 1 本 {snap['os_max_stroke']} フレーム、最長の文脈 {snap['os_max_ctx']} トークン")


# ---------------------------------------------------------------- 一体型の学習（train_llm.py の --forms の分かれ道の中身）

DEV_FORMS = ("chunk", "one", "lift1")                 # 形ごとの開発用の成績を出す形
DEV_FORM_SEED = 7                                     # 形ごとの開発用データの種（train_llm.dev_set の既定と同じ数）
DEV_WORD_CODE = 9                                     # 同：単語の乱数の番号（default_rng([種, 9])）
DEV_MAX = 100                                         # 同：文の数・単語の数の上の端（監視用の文の前半 50 ＋後半 50）
TRAIN_SUFFIXES = (".pt", ".log", "_history.json", "_lengths.jsonl", "_manifest.json")   # train_llm.py --forms が書くファイル（<名前> のあとに付く）


def dev_form_idxs(n_sent: int = 100) -> list[int]:
    """形ごとの開発用データに使う文の番号：監視用の文（mon）の前半と後半から、前から半々（100 文なら 200〜249 と 600〜649）。

    n_sent が奇数なら、前半が 1 文多い。n_sent を小さくすると、それぞれの前から同じ文が残る。
    """
    mon = parse_idx("mon")
    half = len(mon) // 2
    n_sent = int(n_sent)
    if not 0 <= n_sent <= len(mon):
        raise ValueError(f"開発用の文の数は 0〜{len(mon)}（監視用の文の数）にする: {n_sent}")
    a = (n_sent + 1) // 2
    return mon[:a] + mon[half:half + n_sent - a]


def dev_set_forms(tok, forms=DEV_FORMS, n_sent: int = 100, n_word: int = 100, seed: int = DEV_FORM_SEED, *,
                  n_prompt: int = N_PROMPT, max_ctx: int = MAX_CTX) -> dict[str, list]:
    """形ごとの、固定の開発用データ（一体型の学習の途中で、形ごとの損失と正解率を見るため）。返り値は 名前 → [(なぞりごとの特徴量, 目標のトークン列), …]。

    文は、監視用の文（mon）の前から n_sent 文（dev_form_idxs：200〜249 と 600〜649 を半々）。同じ文を、全部の形で使う。
      ばらつきと綴りの方式：default_rng([seed, 0, 文の番号]) で random_style → rng.random() < 0.5（形によらず、文ごとに同じ）
      軌跡              ：default_rng([seed, 1 + 形の番号, 文の番号]) で synth_form（形の番号は FORMS の中の位置。chunk 0・one 1・lift1 2・lift2 3）
    "word" は単語 n_word 個：default_rng([seed, 9]) で、重ならないように選び（rng.choice）、同じ乱数を順に使って synth_sentence。
    単語は学習にも出る語（words.jsonl は学習と評価で共通）。単語の値は、見ていない語の成績としては読まない。
    長さの上限では外さない。文脈の上限（max_ctx トークン）を超える項目だけ除く（数が合わなければ、呼ぶ側が件数で気づける）。
    測る文（m1・m2）は入っていない。train_llm.dev_set（評価用の 800 文全体から引く）とは別のデータ。
    """
    forms = tuple(forms)
    bad = [f for f in forms if f not in TRAIN_FORMS]
    if bad:
        raise ValueError(f"知らない形: {bad}（選べるのは {', '.join(TRAIN_FORMS)}）")
    test = Corpus("test")
    out: dict[str, list] = {"word": []}
    out.update({f: [] for f in forms})
    for i in dev_form_idxs(n_sent):
        s = test.sents[i]
        rs = np.random.default_rng([seed, 0, i])
        style = random_style(rs)
        sp = "hepburn" if rs.random() < 0.5 else "kunrei"
        tgt = target_ids(tok, s)
        for form in forms:
            rt = np.random.default_rng([seed, 1 + TRAIN_FORMS.index(form), i])
            trajs, _ = synth_form(s, rt, form, style=style, spelling=sp)
            feats = [featurize(t) for t in trajs]
            if context_len([len(f) for f in feats], len(tgt), n_prompt) <= max_ctx:
                out[form].append((feats, tgt))
    rng = np.random.default_rng([seed, DEV_WORD_CODE])
    for i in rng.choice(len(test.words), int(n_word), replace=False):
        s = test.words[int(i)]
        feats = [featurize(t) for t in synth_sentence(s, rng)]
        tgt = target_ids(tok, s)
        if context_len([len(f) for f in feats], len(tgt), n_prompt) <= max_ctx:
            out["word"].append((feats, tgt))
    return out


def _show_names(names: list[str], n: int = 3) -> str:
    return f"{len(names)} 個（{', '.join(names[:n])}{' …' if len(names) > n else ''}）"


def check_trainable(model, ckpt_path, mode: str = "eval") -> None:
    """モデルの「学習する重み」（requires_grad）の名前と、重みのファイルの ckpt["trainable"] の名前を比べる。

    load_state_dict(strict=False) は、名前の合わない重みを黙って読み飛ばす。読み飛ばしたまま学習・評価しないための検査。
      mode="eval"（評価の側）              ：同じ集合でなければ RuntimeError。
      mode="init"（学習の初期値として読む）：重みのファイルにあって、モデルにない名前が 1 つでもあれば RuntimeError。
          モデルにあって重みにない名前は、重みが段階②のもの（ckpt["lora"] が偽）で、足りない名前がすべて lora_ を含むときだけ、
          注意を表示して通す（段階②の重みから段階③を始める使い方）。それ以外は RuntimeError。
    ckpt_path は、重みのファイルの場所（読み込み済みの辞書を渡してもよい）。
    """
    if mode not in ("eval", "init"):
        raise ValueError(f"mode は eval か init: {mode!r}")
    ck = ckpt_path if isinstance(ckpt_path, dict) else torch.load(ckpt_path, map_location="cpu")
    where = "（読み込み済みの重み）" if isinstance(ckpt_path, dict) else str(ckpt_path)
    have = set(ck["trainable"])
    want = {k for k, v in model.named_parameters() if v.requires_grad}
    extra = sorted(have - want)                        # 重みのファイルにあって、モデルにない（読み飛ばされる）
    missing = sorted(want - have)                      # モデルにあって、重みのファイルにない（初期値のまま残る）
    if extra:
        raise RuntimeError(f"重みの名前が合わない（{where}）: 重みのファイルにあって、モデルの学習する重みにない名前が {_show_names(extra)}。"
                           "段階（LoRA の有無）・lora_r・モデルの大きさが、重みを作ったときと同じかを確かめる")
    if not missing:
        return
    if mode == "init" and not ck.get("lora") and all("lora_" in n for n in missing):
        print(f"注意: 初期値の重み（{where}）は段階②のもの。LoRA の重み {len(missing)} 個は、初期値のまま学習を始める", flush=True)
        return
    raise RuntimeError(f"重みの名前が合わない（{where}）: モデルの学習する重みにあって、重みのファイルにない名前が {_show_names(missing)}。"
                       "読み込まれずに初期値のまま残る")


def precheck_train_llm(args, ap, here) -> None:
    """train_llm.py --forms の入口の検査（モデルを読み込む前に分かるもの）。だめなら ap.error で止まる（終了コード 2）。

    止める条件：--name がない／--lr が 0（既定に任せない）／--encoder が既定の results/encoder.pt のまま（--init は読み取り部を引き継がない）／
    --hybrid 付き／--forms の書式の誤り／出力先に <名前>.pt・.log・_history.json・_lengths.jsonl・_manifest.json のどれかがあり、--overwrite がない。
    ほかに、数の範囲の誤り（上限・種・開発用データの数）と、--encoder・--init のファイルがないとき。
    一筆・離れた形を含むのに上限が 1,024 未満なら、注意を表示する（止めない）。
    """
    if not args.name:
        ap.error("--forms のときは --name を必ず付ける（既定の名前は、これまでの結果と同じ名前になる）")
    if not args.lr or args.lr < 0:
        ap.error("--forms のときは --lr を必ず書く（0 のまま既定に任せない。比べる条件どうしで同じ値にするため）")
    if args.encoder == ap.get_default("encoder"):
        ap.error("--forms のときは --encoder を必ず書く（--init は読み取り部を引き継がない。既定の results/encoder.pt のままになっている）")
    if args.hybrid:
        ap.error("--forms は --hybrid と一緒には使えない")
    try:
        forms = parse_mix(args.forms, TRAIN_FORMS)
    except ValueError as e:
        ap.error(f"--forms: {e}")
    if args.max_stroke_frames < 1 or args.max_sent_frames < 1:
        ap.error("--max_stroke_frames・--max_sent_frames は 1 以上にする")
    if args.seed < 0:
        ap.error("--seed は 0 以上にする")
    if args.dev_sent < 0 or args.dev_word < 0 or args.dev_sent + args.dev_word < 1:
        ap.error("--dev_sent・--dev_word は 0 以上で、どちらかは 1 以上にする")
    for label, path in (("--encoder", args.encoder), ("--init", args.init)):
        if path and not Path(path).is_file():
            ap.error(f"{label} のファイルがない: {path}")
    out = out_dir_of(args, here)
    there = [f"{args.name}{s}" for s in TRAIN_SUFFIXES if (out / f"{args.name}{s}").exists()]
    if there and not args.overwrite:
        ap.error(f"同じ名前の出力がある（{out}: {', '.join(there)}）。名前を変えるか、--overwrite を付ける")
    long_forms = [k for k, p in forms if p > 0 and k != "chunk"]
    if long_forms and min(args.max_stroke_frames, args.max_sent_frames) < OS_MAX_FRAMES:
        print(f"注意: 一筆・離れた形（{', '.join(long_forms)}）を含むのに、上限が {OS_MAX_FRAMES} フレームより小さい"
              f"（1 本 {args.max_stroke_frames}、1 文 {args.max_sent_frames}）。長い例は切り詰めずに外す。"
              f"一筆の実験では --max_stroke_frames {OS_MAX_FRAMES} --max_sent_frames {OS_MAX_FRAMES} を書く", flush=True)


def setup_train_llm(args, tok, model, batches_from, name, here):
    """train_llm.py --forms のデータの用意。返り値は (items, dev_parts, dl, batches, stats)。

      items     ：既存の「dev」の行に使う開発用データ（単語 ＋ 文節ごとの文。これまでと同じ種類のデータ）
      dev_parts ：形ごとの開発用データ {"chunk", "one", "lift1"}（空の形は入れない）
      dl        ：DataLoader(MixedFormSamples(…))。上限は --max_stroke_frames・--max_sent_frames、文脈の上限はモデルの n_positions
      batches   ：log_lengths(batches_from(strip_meta(iter(dl), stats), args.batch), …)。バッチの組み方は、引数で受け取った既存の batches_from
      stats     ：strip_meta・log_lengths が数を足していく入れ物。stats["run"] に、finish_train_llm が記録に書くものを入れておく
    手順：出力先を作る（train_llm.py が出力先を作る行より前に呼ばれる）→ --init があれば、重みの名前を照合する（check_trainable）→
    読み取り部の重みのハッシュを取る → 開発用データ → データとバッチ。長さの記録は <出力先>/<名前>_lengths.jsonl。
    全体の乱数（torch・random・numpy）は、iter(dl) が torch の乱数を 1 回引くだけ（これまでの道と同じ）。
    """
    out = out_dir_of(args, here)
    out.mkdir(parents=True, exist_ok=True)
    if args.init:
        check_trainable(model, args.init, mode="init")
    enc_hash = runlog.state_hash(model.encoder.state_dict())
    n_prompt, max_ctx = int(len(model.prompt_ids)), int(model.lm.config.n_positions)
    device = str(next(model.parameters()).device.type)
    forms = parse_mix(args.forms, TRAIN_FORMS)
    merge = MergeOpts(*(float(x) for x in str(getattr(args, "merge_p", "0.1,0.9")).split(",")))
    p_iphone, corpus = float(getattr(args, "p_iphone", 0.0)), str(getattr(args, "corpus", ""))

    n_sent, n_word = min(int(args.dev_sent), DEV_MAX), min(int(args.dev_word), DEV_MAX)
    dev_forms = DEV_FORMS + (("merge",) if any(k == "merge" and v > 0 for k, v in forms) else ())
    parts = dev_set_forms(tok, forms=dev_forms, n_sent=n_sent, n_word=n_word, n_prompt=n_prompt, max_ctx=max_ctx)
    items = parts["word"] + parts["chunk"]
    dev_parts = {f: parts[f] for f in dev_forms if parts[f]}

    stats = new_stats()
    ds = MixedFormSamples(args.size, seed=args.seed, forms=forms, max_stroke_frames=args.max_stroke_frames,
                          max_sent_frames=args.max_sent_frames, max_ctx=max_ctx, n_prompt=n_prompt, synth=getattr(args, "synth", "v1"),
                          merge=merge, p_iphone=p_iphone, corpus=corpus)
    dl = DataLoader(ds, batch_size=None, num_workers=args.workers, persistent_workers=args.workers > 0)
    lengths = out / f"{name}_lengths.jsonl"
    batches = log_lengths(batches_from(strip_meta(iter(dl), stats), args.batch), stats, lengths, n_prompt, max_ctx, device=device)
    stats["run"] = {"t0": time.time(), "device": device, "encoder_hash_before": enc_hash, "n_prompt": n_prompt, "max_ctx": max_ctx,
                    "forms": [[k, float(v)] for k, v in forms], "p_word": float(ds.p_word), "lift": asdict(ds.lift), "synth": ds.synth,
                    "merge": asdict(ds.merge), "p_iphone": ds.p_iphone, "corpus": ds.corpus,
                    "dev": {"seed": DEV_FORM_SEED, "n_sent": n_sent, "n_word": n_word, "sents": dev_form_idxs(n_sent),
                            "items": {k: int(len(v)) for k, v in parts.items()}},
                    "lengths": str(lengths)}
    stats["_batches"] = batches                        # 終わりに閉じるため（記録には書かない）
    print(f"一筆入力の実験 1: 合成器 {ds.synth}、形の割合 {', '.join(f'{k} {v:g}' for k, v in forms)}（単語 {ds.p_word:g}）、"
          f"上限 1 本 {args.max_stroke_frames}・1 文 {args.max_sent_frames} フレーム・文脈 {max_ctx} トークン ｜"
          f"開発用データ: {', '.join(f'{k} {len(v)}' for k, v in parts.items())}（監視用の文。dev の行は 単語＋chunk）｜"
          f"長さの記録: {lengths}", flush=True)
    return items, dev_parts, dl, batches, stats


def finish_train_llm(args, name, out_dir, model, stats) -> None:
    """train_llm.py --forms の終わりの記録。読み取り部の重みのハッシュが学習の前と同じことを確かめ（違えば RuntimeError）、
    <名前>_manifest.json を書く（runlog.manifest）。

    記録に入るもの：引数の全部、--init・--encoder・出力の重みの sha256（files の init・encoder・out）、
    extra に、保存された更新数（step。--save last なら予定の更新数 steps と同じはず）、装置、かかった秒、形の割合、
    形ごとの出した数・外した数（理由別）・離れた回数、バッチの数、最長の 1 本・最長の文脈、読み取り部の重みの前後のハッシュ、
    保存した重み（学習した部分）のハッシュ、開発用データの中身。評価の側（eval_onestroke.py の compare・guard）が plan と照合する。
    """
    run = stats.get("run", {})
    batches = stats.pop("_batches", None)
    if batches is not None:
        batches.close()                                # 長さの記録のファイルを閉じる
    before, after = run.get("encoder_hash_before"), runlog.state_hash(model.encoder.state_dict())
    if before != after:
        raise RuntimeError(f"読み取り部の重みが、学習の前後で変わっている（前 {str(before)[:12]}…、後 {after[:12]}…）。読み取り部は固定のはず")
    out_dir = Path(out_dir)
    pt = out_dir / f"{name}.pt"
    ck = torch.load(pt, map_location="cpu")
    extra = {"device": run.get("device"), "step": int(ck["step"]), "steps": int(args.steps), "save": str(args.save),
             "seconds": round(time.time() - run["t0"], 1) if "t0" in run else None,
             "forms": run.get("forms"), "p_word": run.get("p_word"), "lift": run.get("lift"),
             "merge": run.get("merge"), "p_iphone": run.get("p_iphone"), "corpus": run.get("corpus"),
             "max_stroke_frames": int(args.max_stroke_frames), "max_sent_frames": int(args.max_sent_frames),
             "max_ctx": run.get("max_ctx"), "n_prompt": run.get("n_prompt"),
             "emitted": stats.get("emitted", {}), "skipped": stats.get("skipped", {}), "n_lift": stats.get("n_lift", {}),
             "batches": int(stats.get("batches", 0)), "max_stroke_all": int(stats.get("max_stroke_all", 0)),
             "max_ctx_all": int(stats.get("max_ctx_all", 0)),
             "encoder_hash_before": before, "encoder_hash_after": after,
             "trainable_hash": runlog.state_hash(ck["trainable"]), "n_trainable": int(len(ck["trainable"])),
             "dev": run.get("dev")}
    files = {"init": args.init, "encoder": args.encoder, "out": pt, "log": out_dir / f"{name}.log",
             "history": out_dir / f"{name}_history.json", "lengths": out_dir / f"{name}_lengths.jsonl"}
    man = runlog.manifest(vars(args), files, extra)
    runlog.write_json(out_dir / f"{name}_manifest.json", man, overwrite=bool(args.overwrite))
    print(f"書き出し: {out_dir}/{name}.pt（step {extra['step']}）, .log, _history.json, _lengths.jsonl, _manifest.json", flush=True)


# ---------------------------------------------------------------- 読み取り部の学習データとバッチ

def _kind_keys(sent: dict, sp: str, kind: str, rng, lift: LiftOpts = LiftOpts()) -> str:
    """読み取り部用の、文から作る綴り（whole・span・piece）。どれも、読みをつないでから 1 回だけローマ字にしたもの（とその切れ端）。

    乱数を引く順番:
      whole：引かない（文全体の綴り）。
      span ：文節が 1〜2 個なら引かない（文全体）。3 個以上なら、文節の数 m = rng.integers(2, 4)（2 か 3）→
             始まり i = rng.integers(0, 文節の数 − m + 1) → 文節 i〜i+m−1 の綴り。
      piece：切る数 rng.integers(1, 3)（1 か 2）→ choose_cuts（文全体の綴りを切る）→ 切れたときだけ、切れ端の 1 つを rng.integers で選ぶ
             （切れなければ文全体）。
    """
    if kind == "whole":
        return sentence_keys(sent, sp)
    n = len(sent["chunks"])
    if kind == "span":
        if n <= 2:
            return sentence_keys(sent, sp)
        m = int(rng.integers(2, 4))
        i = int(rng.integers(0, n - m + 1))
        return span_keys(sent, i, i + m, sp)
    if kind == "piece":
        whole = sentence_keys(sent, sp)
        cuts = choose_cuts(whole, int(rng.integers(1, 3)), rng, chunk_bounds(sent, sp), lift.p_cut_boundary, lift.min_piece_keys)
        if not cuts:
            return whole
        pieces = [whole[a:b] for a, b in zip([0] + cuts, cuts + [len(whole)])]
        return pieces[int(rng.integers(len(pieces)))]
    raise ValueError(f"知らない種類: {kind!r}")


class LongStrokeSamples(IterableDataset):
    """読み取り部の学習用の、日本語の合成なぞり 1 本。種類（KINDS）を mix の割合で混ぜる。

      short：今と同じ単語・文節（encoder.StrokeSamples と同じ引き方）
      span ：続いた 2〜3 文節　　whole：文全体（一筆）　　piece：離れた形の切れ端（語の途中から始まるなぞり）

    乱数は default_rng(seed*1000 + 子プロセスの番号 + 777)（StrokeSamples と同じ）。1 例ごとに引く順番:
      種類を選ぶ（rng.random() を割合の累積で。割合が正の種類が 1 つなら、乱数を引かない）→
        short ：encoder.spelling(corpus.sample_chunk(rng), rng)
        ほか  ：文 rng.integers → 綴りの方式 rng.random() < 0.5 → _kind_keys（種類ごとの引き方）
      → featurize(synth_stroke(綴り, POS, rng, dwell=dwell, **random_style(rng)))（StrokeSamples と同じ式）
    max_frames を超えた例は外す（理由 "stroke"）。short 以外は、CTC の目標が出力の長さに入らない例も外す（理由 "ctc"。
    short には、この検査を足さない。今と同じ列にするため）。外した印は、次に出す例の付け札 skipped に付けて運ぶ。
    出すのは (特徴量, CTC の目標, {"kind", "sid"（文の番号。short は −1）, "skipped": [[種類, 理由], …]})。

    mix が short だけ・max_frames が 256 なら、StrokeSamples と同じ例が同じ順で出る。
    CTC の目標は綴りそのまま（n で終わる切れ端の目標が n 1 つになることがある。文節ごとのなぞりでは、n で終わる綴りは必ず nn）。
    """

    def __init__(self, seed: int = 0, mix=(("short", 1.0),), max_frames: int = MAX_FRAMES, dwell: DwellConfig = DwellConfig(),
                 lift: LiftOpts = LiftOpts(), synth: str = "v1"):
        self.seed, self.max_frames, self.dwell, self.lift = seed, int(max_frames), dwell, lift
        synth_fns(synth)                                            # 名前を確かめる
        self.synth = synth
        self.mix = [(k, p) for k, p in _mix_pairs(mix, KINDS) if p > 0]

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + 777)
        corpus = Corpus("train")
        stroke_fn, style_fn, _ = synth_fns(getattr(self, "synth", "v1"))
        skipped = []
        while True:
            kind = self.mix[0][0] if len(self.mix) == 1 else _pick(self.mix, rng.random())
            if kind == "short":
                keys, sid = chunk_spelling(corpus.sample_chunk(rng), rng), -1
            else:
                sid = int(rng.integers(len(corpus.sents)))
                sp = "hepburn" if rng.random() < 0.5 else "kunrei"
                keys = _kind_keys(corpus.sents[sid], sp, kind, rng, self.lift)
            f = featurize(stroke_fn(keys, POS, rng, dwell=self.dwell, **style_fn(rng)))
            if len(f) > self.max_frames:
                skipped.append([kind, "stroke"])
                continue
            if kind != "short" and not ctc_fits(len(f), keys):
                skipped.append([kind, "ctc"])
                continue
            yield f, encode_raw(keys), {"kind": kind, "sid": int(sid), "skipped": skipped}
            skipped = []


class MixLongSamples(IterableDataset):
    """英語の実データ（確率 p_futo）と、日本語の合成（LongStrokeSamples）を混ぜる。encoder.MixSamples と同じ作り。

    乱数は default_rng(seed*1000 + 子プロセスの番号 + 99)。英語は FutoSamples(seed) をそのまま使う（英語の上限は 256 のまま）。
    英語の例の付け札は {"kind": "futo", "sid": -1, "skipped": []}。英語の実データで外した数は数えない
    （FutoSamples は 256 フレームを超えた例を黙って飛ばし、外からは数えられない。割合は futo_over_rate で 1 回だけ測る）。
    mix が short だけ・max_frames が 256 なら、MixSamples と同じ例が同じ順で出る。
    """

    def __init__(self, seed: int = 0, p_futo: float = 0.5, mix=(("short", 1.0),), max_frames: int = MAX_FRAMES,
                 dwell: DwellConfig = DwellConfig(), synth: str = "v1", en_double: bool = True):
        self.seed, self.p, self.max_frames, self.dwell, self.en_double = seed, p_futo, int(max_frames), dwell, en_double
        self.mix = _mix_pairs(mix, KINDS)
        synth_fns(synth)                                            # 名前を確かめる
        self.synth = synth

    def __iter__(self):
        wi = get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + 99)
        en = iter(FutoSamples(self.seed, double=getattr(self, "en_double", True)))
        ja = iter(LongStrokeSamples(self.seed, self.mix, self.max_frames, self.dwell, synth=getattr(self, "synth", "v1")))
        while True:
            if rng.random() < self.p:
                f, y = next(en)
                yield f, y, {"kind": "futo", "sid": -1, "skipped": []}
            else:
                yield next(ja)


def _batch_info(chunk: list) -> dict:
    """バッチ 1 つの記録：B（件数）、T（詰めたあとの長さ）、len_min・len_max（例の長さの範囲）、
    kinds・frames（種類別の件数とフレーム数）、skipped（そのバッチの例が運んできた外した数。種類 → 理由 → 数）。付け札のない例は種類 "?"。"""
    lens = [int(len(s[0])) for s in chunk]
    kinds, frames, skipped = {}, {}, {}
    for s, n in zip(chunk, lens):
        tag = s[2] if len(s) > 2 else {"kind": "?", "skipped": []}
        k = str(tag["kind"])
        kinds[k] = kinds.get(k, 0) + 1
        frames[k] = frames.get(k, 0) + n
        for kind, reason in tag["skipped"]:
            d = skipped.setdefault(str(kind), {})
            d[str(reason)] = d.get(str(reason), 0) + 1
    return {"B": int(len(chunk)), "T": int(pad_len(max(lens))), "len_min": int(min(lens)), "len_max": int(max(lens)),
            "kinds": kinds, "frames": frames, "skipped": skipped}


def budget_batches(sample_iter, cost: int = ENC_COST, max_batch: int = 128, pool_items: int = 4096, with_info: bool = False,
                   raw: bool = False):
    """読み取り部のバッチ：「件数 × 詰めたあとの長さ² ≤ cost、件数 ≤ max_batch」で区切る（長いなぞりのバッチは件数が少ない）。

    pool_items 例ためて長さの昇順に並べ、長い方から切り出す：いちばん後ろの例の長さから T = pad_len(長さ)、
    B = min(max_batch, max(1, cost // T²))、後ろの B 例を 1 バッチ。端数のバッチは、いちばん短い例の側にできる
    （長い例の小さいバッチを作らない）。並べ直して（短い方から）、全体の random で混ぜてから、encoder.collate で詰める。
    既定の cost（128×384²）での件数：384 フレームまで 128、448 で 94、512 で 72、640 で 46、768 で 32、896 で 23、1,024 で 18。
    256 フレーム以下のデータでは、encoder.bucketed_batches(…, 128) と同じバッチが同じ順で出る
    （pool_items が max_batch の倍数のとき。全体の random を使うのも同じ）。

    例は (特徴量, 目標) でも (特徴量, 目標, 付け札) でもよい。返すのは (x, lens, y, tl)。
    with_info=True なら (x, lens, y, tl, info)。info は _batch_info の記録（B・T・種類別の件数など）。
    raw=True なら、詰める前の例 (特徴量, 目標) のリストと info を返す（real_mix_batches が実データを足すため）。
    sample_iter が尽きたら、残りを同じ決まりでバッチにして終わる。
    """
    cost, max_batch, pool_items = int(cost), int(max_batch), int(pool_items)
    if cost < 1 or max_batch < 1 or pool_items < 1:
        raise ValueError(f"cost・max_batch・pool_items は 1 以上にする: {cost}, {max_batch}, {pool_items}")
    done = False
    while not done:
        buf = []
        for _ in range(pool_items):
            try:
                buf.append(next(sample_iter))
            except StopIteration:
                done = True
                break
        buf.sort(key=lambda s: len(s[0]))
        chunks, end = [], len(buf)
        while end > 0:
            t = pad_len(len(buf[end - 1][0]))
            b = min(max_batch, max(1, cost // (t * t)))
            start = max(0, end - b)
            chunks.append(buf[start:end])
            end = start
        chunks.reverse()
        random.shuffle(chunks)
        for c in chunks:
            pairs = [(s[0], s[1]) for s in c]
            if raw:
                yield pairs, _batch_info(c)
            elif with_info:
                yield (*collate(pairs), _batch_info(c))
            else:
                yield collate(pairs)


def real_mix_batches(replay_batches, real_items: list[dict], rng, p_real: float = 0.25, max_frames: int = OS_MAX_FRAMES):
    """復習のバッチ（合成と英語）に、実データを混ぜる（train_encoder_os.py --real words だけが使う）。

    replay_batches は budget_batches(…, cost=int(cost × (1 − p_real)), max_batch=round(max_batch × (1 − p_real)), raw=True)。
    バッチごとに、実データを n = max(1, round(復習の件数 × p_real / (1 − p_real))) 件引く（rng.integers(len(real_items), size=n)）。
    引いた順に featurize(encoder.augment(軌跡, rng)) と encode_raw(目標の綴り) を作り（finetune_real.py と同じ式）、
    max_frames を超えたものを除いて、復習の例の前に足し、encoder.collate で詰める。
    復習が 96 件のとき実データは 32 件（finetune_real.py の 32＋96 と同じ割合）。長いバッチでは、件数に合わせて実データも減る。
    real_items は {"traj", "target"} のリスト（作るのは呼ぶ側。onestroke.py は finetune_real を読み込まない）。

    返すのは (x, lens, y, tl, info)。info は復習のバッチの記録に、n_replay（復習の件数）・n_real_drawn（引いた数）・
    n_real（上限以内で、バッチに入った数）を足し、B・T・len_min・len_max・kinds・frames を実データ（種類 "real"）込みに直したもの。
    """
    if not 0 < p_real < 1:
        raise ValueError(f"p_real は 0 より大きく 1 より小さくする: {p_real}")
    if not real_items:
        raise ValueError("実データが 1 件もない")
    for pairs, info in replay_batches:
        n = max(1, round(len(pairs) * p_real / (1 - p_real)))
        real = [real_items[int(i)] for i in rng.integers(len(real_items), size=n)]
        batch = [(featurize(augment(it["traj"], rng)), encode_raw(it["target"])) for it in real]
        batch = [b for b in batch if len(b[0]) <= max_frames]
        both = batch + list(pairs)
        lens = [int(len(b[0])) for b in both]
        info = dict(info, n_replay=int(len(pairs)), n_real_drawn=int(n), n_real=int(len(batch)),
                    B=int(len(both)), T=int(pad_len(max(lens))), len_min=int(min(lens)), len_max=int(max(lens)))
        if batch:
            info["kinds"] = dict(info["kinds"], real=int(len(batch)))
            info["frames"] = dict(info["frames"], real=int(sum(len(b[0]) for b in batch)))
        yield (*collate(both), info)


def futo_over_rate(n: int = 2000, seed: int = 321, max_frames: int = MAX_FRAMES) -> float:
    """英語の実データ（開発用。FutoData("dev")）から n 件を引いて、特徴量が max_frames フレームを超える割合を測る。

    学習の流れ（FutoSamples）は、256 フレームを超えた例を黙って飛ばし、外した数を外から数えられない。その代わりの目安として、
    1 回だけ測って記録に書く（学習は train の組を少し揺らして使うので、同じ値にはならない）。
    """
    rng = np.random.default_rng(seed)
    data = FutoData("dev")
    idx = rng.choice(len(data), size=min(int(n), len(data)), replace=False)
    over = sum(len(featurize(data.traj(int(i)))) > max_frames for i in idx)
    return float(over / len(idx))


def long_dev_items(seed: int = 456, n_sent: int = 200) -> list[dict]:
    """長いなぞりの開発用データ（固定）。監視用の文（mon）の前から n_sent 文について、文ごとに 4 種類を 1 つずつ作る（既定で 800 件）。

      chunk：文節 1 つ（rng.integers で選ぶ。保存済みの綴り）　span・whole・piece：_kind_keys（学習データと同じ作り方）
    rng = default_rng(seed) を順に使う：文ごと・種類ごとに、綴りの方式（rng.random() < 0.5）→ 種類ごとの引き方 →
    synth_stroke(綴り, POS, rng, **random_style(rng))（encoder.dev_items と同じ式）。n_sent を小さくすると、前から同じ項目が出る。
    項目は {"keys", "traj", "kind", "frames", "sid"（文の番号）, "sp"}。上限では外さない（長さ別の成績で分けて見る）。
    K や割合を決めるときは、これを見る（測る文 m1・m2 は入っていない）。
    """
    sents = Corpus("test").sents
    rng = np.random.default_rng(seed)
    out = []
    for i in parse_idx("mon")[: int(n_sent)]:
        s = sents[i]
        for kind in DEV_KINDS:
            sp = "hepburn" if rng.random() < 0.5 else "kunrei"
            if kind == "chunk":
                keys = s["chunks"][int(rng.integers(len(s["chunks"])))][sp]
            else:
                keys = _kind_keys(s, sp, kind, rng)
            traj = synth_stroke(keys, POS, rng, **random_style(rng))
            out.append({"keys": keys, "traj": traj, "kind": kind, "frames": int(len(featurize(traj))), "sid": int(i), "sp": sp})
    return out


def _edit(a: str, b: str) -> int:
    """編集の数（置き換え・余分・抜けの合計が最小になる数）。"""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return int(prev[-1])


def _len_band(n: int) -> str:
    for name, lo, hi in LEN_BANDS:
        if n >= lo and (hi is None or n <= hi):
            return name
    return LEN_BANDS[-1][0]


@torch.no_grad()
def dev_eval_long(model, items: list[dict], device, cost: int = ENC_COST) -> dict:
    """長いなぞりの開発用データでの成績。budget_batches と同じ決まり（件数 × 詰めたあとの長さ² ≤ cost、件数 ≤ 128。長い方から）で
    区切って計算する（train_encoder.dev_eval は 256 件ずつで、長いなぞりではメモリが足りない）。

    返り値：{"n", "all": ます, "kind": {種類: ます}, "len": {長さの帯: ます}, "ctc_nofit"}。
    ます ＝ {"n"（件数）, "loss_per_token"（CTC の損失の合計 ÷ 綴りの長さの合計）, "exact"（greedy の完全一致）,
             "cer"（編集の数の合計 ÷ 綴りの長さの合計）}。件数 0 のますは、値が None。
    長さの帯は、特徴量のフレーム数で 〜256、257〜512、513〜768、769〜1,024、1,025〜。
    ctc_nofit は、CTC の目標が出力の長さに入らない項目の数（損失は 0 に数えられる。train_encoder.dev_eval と同じ扱い）。
    """
    was_training = model.training
    model.eval()
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")
    rows = sorted(((featurize(it["traj"]), it) for it in items), key=lambda r: len(r[0]))
    recs, end = [], len(rows)
    while end > 0:
        t = pad_len(len(rows[end - 1][0]))
        b = min(128, max(1, int(cost) // (t * t)))
        chunk = rows[max(0, end - b):end]
        end = max(0, end - b)
        x, lens, y, tl = collate([(f, encode_raw(it["keys"])) for f, it in chunk])
        lp, ol = model(x.to(device), lens.to(device))
        lp, ol = lp.float().cpu(), ol.cpu()
        loss = ctc(lp.transpose(0, 1), y, ol, tl)
        for j, (f, it) in enumerate(chunk):
            pred = greedy(lp[j], int(ol[j]))
            recs.append({"kind": str(it["kind"]), "band": _len_band(len(f)), "loss": float(loss[j]), "len": len(it["keys"]),
                         "exact": pred == it["keys"], "edit": _edit(pred, it["keys"]), "fit": ctc_fits(len(f), it["keys"])})
    model.train(was_training)

    def cell(rs):
        n_tok = sum(r["len"] for r in rs)
        if not rs or not n_tok:
            return {"n": int(len(rs)), "loss_per_token": None, "exact": None, "cer": None}
        return {"n": int(len(rs)), "loss_per_token": float(sum(r["loss"] for r in rs) / n_tok),
                "exact": float(sum(r["exact"] for r in rs) / len(rs)), "cer": float(sum(r["edit"] for r in rs) / n_tok)}

    kinds = [k for k in DEV_KINDS if any(r["kind"] == k for r in recs)] + sorted({r["kind"] for r in recs} - set(DEV_KINDS))
    return {"n": int(len(recs)), "all": cell(recs),
            "kind": {k: cell([r for r in recs if r["kind"] == k]) for k in kinds},
            "len": {name: cell([r for r in recs if r["band"] == name]) for name, _, _ in LEN_BANDS},
            "ctc_nofit": int(sum(not r["fit"] for r in recs))}


# ---------------------------------------------------------------- 試し画面（一筆の試し入力）の JSON

PILOT_SCHEMA = "nazori-one-stroke-v1"
PILOT_SCHEMA_V2 = "nazori-one-stroke-v2"   # 続けてなぞる収集（webapp の --os_multi。2026-12-15）：1 文に線が何本あってもよい
PILOT_LAYOUT = "qwerty-v1"
PILOT_LAYOUT_IPHONE = "iphone-ja-v1"       # 続けてなぞる収集の配置（2026-12-15）：iPhone の日本語ローマ字キーボード。2 段目を半キーずらさない


def iphone_to_v1(points) -> np.ndarray:
    """iPhone の配置の座標 → 学習の配置（qwerty-v1）の座標。どちらも、キーの中心が整数になる単位（q の中心が (0, 0)、1 段下が y＋1）。

    違うのは 2 段目のずれだけ（iPhone は 0、qwerty-v1 は 0.5。1 段目 0・3 段目 1.5 は同じ）。そこで x に 0.5 × w(y) を足す。
    w は 2 段目の中心（y = 1）で 1、1 段目（y = 0）と 3 段目（y = 2）の中心で 0、その間は直線、その外は 0。
    キーの中心はぴったり移る。段の間を通る線は少しゆがむ（横に最大 0.5 キー）。時刻（3 列目）は変えない。"""
    a = np.array(points, dtype=float, copy=True)
    if a.size:
        w = np.clip(1.0 - np.abs(a[:, 1] - 1.0), 0.0, 1.0)
        a[:, 0] += 0.5 * w
    return a.reshape(0, 3) if a.size == 0 else a
PAUSE_RATIO = 3.0            # 止まりと数える、中央値との比（feats.featurize が点を複製し始める値。floor(比) − 2 ≥ 1）


def _points_array(points) -> np.ndarray:
    a = np.asarray(points, dtype=float)
    return a.reshape(0, 3) if a.size == 0 else a


def _pilot_version(data: dict) -> tuple:
    """同じ session_id のファイルの、どちらが新しいか。v1 は線の数だけ（これまでどおり）。v2 は、線の数が同じでも、消す・確定で中身が変わるので、
    操作のたびに増える rev と、最後まで終えたかも見る（2026-12-15 の検査で、確定の前後に保存した 2 つのファイルを取り違えることが分かった）。"""
    n = len(data["attempts"])
    return (n, int(data.get("rev") or 0), bool(data.get("completed"))) if data.get("schema") == PILOT_SCHEMA_V2 else (n, 0, False)


def load_pilot(paths) -> list[dict]:
    """試し画面（一筆の試し入力）が保存した JSON を読む。場所は必ず引数で受け取る（フォルダを探して読まない）。

    項目の名前は、保存する側のコード（pilot/index.html の begin・finish・decide）に合わせてある。
    schema が "nazori-one-stroke-v1"、layout が "qwerty-v1" でなければ ValueError。
    同じ session_id のファイルが複数あれば（途中の保存と最後の保存）、attempts の多い方だけを使う。練習（phase が practice）は除く。

    返り値は、記録と文（sentence_id）ごとの項目のリスト:
      id、band（length_group）、reading、surface、session_id、pid、file、
      strokes   ：確定した線（status が accepted で、end_type が up）の点 (n, 3) [x, y, t] のリスト。今の形式では 1 本。なければ []。
                  座標は keyboard.key_positions() と同じ。モデルに渡すのは、これだけ。
                  点が 2 つ以上・値が有限・時刻が増えていくことを確かめる（違えば、ファイルと文の名前を付けて ValueError）。
      first_try ：確定した線が 1 回目（attempt が 1）か。
      n_attempts：その文でなぞった回数（確定・やり直し・確定前の保存の合計）。
      retries   ：やり直した線（status が retry）の {"reason", "end_type", "attempt", "n_points", "points"}。
                  点の検査は掛けない。点が 0〜1 個でも落とさずに残す（すぐ離した線や、中断された線）。点が 0 個なら形 (0, 3)。
      n_pending ：確定の前に保存された線（status が pending）の数。strokes にも retries にも入れない。

    続けてなぞる収集の記録（schema が "nazori-one-stroke-v2"。2026-12-15 追加）も読む。v1 の読み方は変えない。v2 では：
      strokes   ：確定した入力の線（status が accepted）を、なぞった順に全部。1 本とは限らない。中断された線（end_type が up でない）も、
                  本人が消さずに確定したので入れる。点は 1 つ以上（タップの線は 1 点のことがある）・値が有限・時刻が増えていく。
      first_try ：確定した入力が、最初からやり直していない入力（entry が 1）か。消した線（undone）があっても、やり直しには数えない。
      retries   ：最初からやり直した入力の線（status が retry。reason は restart、点が記録できなかった線は empty）。項目は v1 と同じに、entry・piece を足す。
      n_pending ：まだ決めていない線（status が piece）の数。
      undone    ：消した線（status が undone）の {"entry", "piece", "end_type", "n_points", "points"}。v1 では空。
      schema    ：v1 か v2（"nazori-one-stroke-v1"・"nazori-one-stroke-v2"）。
      layout    ：記録の配置。v2 は iPhone の配置（"iphone-ja-v1"）でもよい。そのときは、strokes・retries・undone の点を
                  iphone_to_v1 で学習の配置（qwerty-v1）の座標に直して返す（converted が True）。
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    sessions: dict[str, tuple[Path, dict]] = {}
    for path in paths:
        p = Path(path)
        if p.is_dir():
            raise ValueError(f"{p}: フォルダは読まない（ファイルの場所を渡す）")
        data = json.loads(p.read_text(encoding="utf-8"))
        ok_layouts = (PILOT_LAYOUT, PILOT_LAYOUT_IPHONE) if isinstance(data, dict) and data.get("schema") == PILOT_SCHEMA_V2 else (PILOT_LAYOUT,)
        if not isinstance(data, dict) or data.get("schema") not in (PILOT_SCHEMA, PILOT_SCHEMA_V2) or data.get("layout") not in ok_layouts:
            got = (data.get("schema"), data.get("layout")) if isinstance(data, dict) else type(data).__name__
            raise ValueError(f"{p.name}: 形式（schema）か配列（layout）が違う: {got}")
        if not isinstance(data.get("attempts"), list) or "session_id" not in data:
            raise ValueError(f"{p.name}: session_id か attempts がない")
        sid = str(data["session_id"])
        if sid not in sessions or _pilot_version(data) > _pilot_version(sessions[sid][1]):
            sessions[sid] = (p, data)

    out = []
    for sid, (p, data) in sessions.items():
        if data.get("schema") == PILOT_SCHEMA_V2:
            out.extend(_load_pilot_v2(p, sid, data))
            continue
        by_sent: dict[str, dict] = {}
        for k, row in enumerate(data["attempts"], 1):
            if not isinstance(row, dict):
                raise ValueError(f"{p.name}: 記録 {k} 件目が辞書でない")
            try:
                if row["phase"] != "trial":
                    continue
                name = str(row["sentence_id"])
                it = by_sent.setdefault(name, {"id": name, "band": row["length_group"], "reading": row["reading"], "surface": row["surface"],
                                               "session_id": sid, "pid": data.get("pid", ""), "file": p.name,
                                               "strokes": [], "first_try": False, "n_attempts": 0, "retries": [], "n_pending": 0})
                it["n_attempts"] += 1
                status, end_type, points = row["status"], row["end_type"], row["points"]
                if status == "accepted":
                    if end_type != "up":
                        raise ValueError(f"確定した線の end_type が up でない（{end_type!r}）")
                    pts = np.asarray(points, dtype=float)
                    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
                        raise ValueError(f"確定した線の点が 2 つ未満か、形が [x, y, t] でない（形 {pts.shape}）")
                    if not np.all(np.isfinite(pts)):
                        raise ValueError("確定した線の点に、有限でない値がある")
                    if not np.all(np.diff(pts[:, 2]) > 0):
                        raise ValueError("確定した線の時刻が増えていない")
                    it["strokes"].append(pts)
                    it["first_try"] = bool(it["first_try"] or int(row["attempt"]) == 1)
                elif status == "retry":
                    pts = _points_array(points)
                    it["retries"].append({"reason": row["reason"], "end_type": end_type, "attempt": int(row["attempt"]),
                                          "n_points": int(len(pts)), "points": pts})
                elif status == "pending":
                    it["n_pending"] += 1
                else:
                    raise ValueError(f"知らない status: {status!r}")
            except KeyError as e:
                raise ValueError(f"{p.name}: 記録 {k} 件目に項目 {e} がない") from None
            except ValueError as e:
                raise ValueError(f"{p.name}: 記録 {k} 件目（{row.get('sentence_id')}）: {e}") from None
        out.extend(by_sent.values())
    return out


def _load_pilot_v2(p: Path, sid: str, data: dict) -> list[dict]:
    """続けてなぞる収集の記録（v2）を、文ごとの項目にする（load_pilot の説明を見る）。"""
    layout = data["layout"]
    conv = iphone_to_v1 if layout == PILOT_LAYOUT_IPHONE else (lambda a: a)
    by_sent: dict[str, dict] = {}
    for k, row in enumerate(data["attempts"], 1):
        if not isinstance(row, dict):
            raise ValueError(f"{p.name}: 記録 {k} 件目が辞書でない")
        try:
            if row["phase"] != "trial":
                continue
            name = str(row["sentence_id"])
            it = by_sent.setdefault(name, {"id": name, "band": row["length_group"], "reading": row["reading"], "surface": row["surface"],
                                           "session_id": sid, "pid": data.get("pid", ""), "file": p.name, "schema": PILOT_SCHEMA_V2,
                                           "layout": layout, "converted": layout == PILOT_LAYOUT_IPHONE,
                                           "strokes": [], "first_try": False, "n_attempts": 0, "retries": [], "n_pending": 0, "undone": [],
                                           "entries_accepted": []})
            it["n_attempts"] += 1
            status, end_type, points = row["status"], row["end_type"], row["points"]
            entry, piece = int(row["entry"]), int(row["piece"])
            if status == "accepted":
                pts = np.asarray(points, dtype=float)
                if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 1:
                    raise ValueError(f"確定した線の点がないか、形が [x, y, t] でない（形 {pts.shape}）")
                if not np.all(np.isfinite(pts)):
                    raise ValueError("確定した線の点に、有限でない値がある")
                if not np.all(np.diff(pts[:, 2]) > 0):
                    raise ValueError("確定した線の時刻が増えていない")
                it["strokes"].append(conv(pts))
                it["entries_accepted"].append(entry)
            elif status == "retry":
                pts = conv(_points_array(points))
                it["retries"].append({"reason": row["reason"], "end_type": end_type, "attempt": int(row["attempt"]),
                                      "entry": entry, "piece": piece, "n_points": int(len(pts)), "points": pts})
            elif status == "undone":
                pts = conv(_points_array(points))
                it["undone"].append({"entry": entry, "piece": piece, "end_type": end_type, "n_points": int(len(pts)), "points": pts})
            elif status == "piece":
                it["n_pending"] += 1
            else:
                raise ValueError(f"知らない status: {status!r}")
        except KeyError as e:
            raise ValueError(f"{p.name}: 記録 {k} 件目に項目 {e} がない") from None
        except ValueError as e:
            raise ValueError(f"{p.name}: 記録 {k} 件目（{row.get('sentence_id')}）: {e}") from None
    for it in by_sent.values():
        ents = set(it.pop("entries_accepted"))
        if len(ents) > 1:
            raise ValueError(f"{p.name}: {it['id']} の確定した線が、2 つの入力（entry {sorted(ents)}）にまたがっている")
        it["first_try"] = ents == {1}
    return list(by_sent.values())


def _ideal_path(reading: str, sp: str = "hepburn") -> float:
    """読みの綴りのキー（同じキーの連続は 1 つに縮める）の中心を結ぶ折れ線の長さ。"""
    seq = runs(kana_to_romaji(reading, sp))[0]
    pts = np.stack([POS[c] for c in seq])
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def pilot_cut_stats(items: list[dict]) -> list[dict]:
    """試し画面で「途中で離れた」（reason が cut）として、やり直した線の集計。点が 2 つ以上ある線だけを使う。

    線ごとに：end_key・end_dist（終点に最も近いキーと距離）、speed_ratio（終点の速さ ÷ その線の速さの中央値）、
    path（なぞった道のり）、ideal_path（読みの綴り（ヘボン式）のキーを結ぶ折れ線の長さ）、path_ratio（その比。どこまで進んで離れたか）。
    離れた形の作り方（キーの上で離れるか、動いている途中で離れるか）を決め直す材料。
    """
    out = []
    for it in items:
        ideal = _ideal_path(it["reading"])
        for r in it["retries"]:
            if r["reason"] != "cut" or r["n_points"] < 2:
                continue
            pts = np.asarray(r["points"], dtype=float)
            key, dist = _nearest_key(pts[-1, :2])
            path = float(_cum_path(pts)[-1])
            out.append({"id": it["id"], "session_id": it.get("session_id"), "attempt": int(r["attempt"]), "n_points": int(len(pts)),
                        "end_key": key, "end_dist": dist,
                        "speed_ratio": float(_end_speed(pts) / max(_median_speed(pts), 1e-9)),
                        "path": path, "ideal_path": ideal, "path_ratio": float(path / ideal) if ideal > 0 else None})
    return out


def _stay_grid(traj: np.ndarray) -> dict:
    """feats.featurize と同じ式で、道のり SPACING（0.25 キー）ごとの点と、次の点に進むまでの時間を計算し直す（feats.py は変えない）。

    ratio（その線の中央値との比）が PAUSE_RATIO（3）以上の点が、featurize が点を複製する点（＝止まり）。
    """
    traj = np.asarray(traj, dtype=float)
    xy, t = traj[:, :2], traj[:, 2] - traj[0, 2]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    keep = [0]
    for i in range(1, len(cum)):
        if cum[i] - cum[keep[-1]] > 1e-6:
            keep.append(i)
    keep = np.asarray(keep)
    if total > 0 and len(keep) >= 2:
        n = max(3, int(total / SPACING) + 1)
        grid = np.linspace(0.0, total, n)
        gt = np.interp(grid, cum[keep], t[keep])
        stay = np.diff(gt, append=t[-1])
        stay[-1] = max(stay[-1], 0.0)
    else:                                                       # ほとんど動かない線
        grid = np.zeros(3)
        stay = np.full(3, max(t[-1], 1e-3) / 3)
    med = float(np.median(stay[stay > 0])) if np.any(stay > 0) else 1.0
    return {"xy": xy, "t": t, "cum": cum, "keep": keep, "total": total, "grid": grid, "stay": stay, "ratio": stay / max(med, 1e-4), "median": med}


def stroke_pauses(traj: np.ndarray, doubles=()) -> list[dict]:
    """線 1 本の止まり（道のり 0.25 キーごとの点で、次の点までの時間が、その線の中央値の 3 倍以上）のリスト。

    止まりごとに：grid_index（道のり 0.25 キーごとの点の番号）、frac（道のりの割合）、dur（次の点に進むまでの秒）、ratio（中央値との比）、
    near_key・near_dist（止まった場所に最も近いキーと距離）、near_double（最も近いキーが doubles に入っているか）。
    止まった場所は、その 0.25 キーの区間の中で、点の間の時間がいちばん長い所の手前の点（最後の点での止まりは、終点）。
    綴りとの対応づけはしない（近いキーの文字で見るだけの、粗い数え方）。
    """
    g = _stay_grid(traj)
    xy, t, cum, keep, grid, total = g["xy"], g["t"], g["cum"], g["keep"], g["grid"], g["total"]
    out = []
    for k in np.flatnonzero(g["ratio"] >= PAUSE_RATIO):
        k = int(k)
        if total <= 0:
            continue
        if k == len(grid) - 1:                                 # 終点での滞在
            at, frac = xy[-1], 1.0
        else:
            kc, kt = cum[keep], t[keep]
            cand = [s for s in range(len(keep) - 1) if kc[s] < grid[k + 1] and kc[s + 1] > grid[k]]
            s = max(cand, key=lambda s: kt[s + 1] - kt[s]) if cand else int(np.searchsorted(kc, grid[k], side="right") - 1)
            at, frac = xy[keep[s]], float(kc[s] / total)
        key, dist = _nearest_key(at)
        out.append({"grid_index": k, "frac": float(frac), "dur": float(g["stay"][k]), "ratio": float(g["ratio"][k]),
                    "near_key": key, "near_dist": dist, "near_double": bool(key in doubles)})
    return out


def _double_keys(reading: str) -> set[str]:
    """読みの綴り（ヘボン式・訓令式のどちらか）の中で、2 つ続く文字。"""
    out = set()
    for sp in SPELLINGS:
        keys = kana_to_romaji(reading, sp)
        out |= {a for a, b in zip(keys, keys[1:]) if a == b}
    return out


def pilot_pause_stats(items: list[dict]) -> list[dict]:
    """試し画面の確定した線ごとに、止まりを数える（一筆の合成に、ためらいを足すかを決める材料）。

    線ごとに：id、session_id、n_pauses（止まりの数）、n_near_double（最も近いキーが、読みの綴りで 2 つ続く文字である止まりの数）、
    n_other（それ以外の数）、pauses（stroke_pauses の止まりごとの記録）。
    止まりの条件は、feats.featurize が点を複製する条件と同じ（止まりの数 ＝ featurize が点を複製した位置の数）。
    """
    out = []
    for it in items:
        doubles = _double_keys(it["reading"])
        for j, pts in enumerate(it["strokes"]):
            ps = stroke_pauses(pts, doubles)
            nd = sum(p["near_double"] for p in ps)
            out.append({"id": it["id"], "session_id": it.get("session_id"), "stroke": int(j), "n_pauses": int(len(ps)),
                        "n_near_double": int(nd), "n_other": int(len(ps) - nd), "pauses": ps})
    return out
