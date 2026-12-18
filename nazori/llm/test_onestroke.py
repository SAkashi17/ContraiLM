"""一筆入力の実験 1 の自己検査（pytest は使わない、ふつうのスクリプト）。

  python -B test_onestroke.py [--out_dir <書いてよい場所>] [--only T1,T7] [--with_model] [--with_script] [--list]
  → 検査ごとに「合格／不合格」を表示する。1 つでも不合格なら終了コード 1。

モデルなしの検査（CPU。重みは読まない）:
  T0  記録の道具（runlog.py）
  T1  ローマ字の一貫性（保存済みの綴り、文節の境目、綴りの食い違い、境目の重なり）
  T2  合成の再現性（同じ種で同じ軌跡、一筆は合成器を 1 回だけ呼ぶ、指紋）
  T3  離れた形が綴り全体をもれなく覆う
  T4  長さと外した数（埋め込みの数と文脈の長さの式、上限を超えた例の外し方）
  T5  データの流れ（再現性、形の割合が違っても同じ文、縮めると既存と同じ、評価用の文が出ない、混ぜた割合、付け札の型）
  T6  バッチの形（読み取り部：件数 × 長さ²。一体型：長さの記録）
  T7  評価の軌跡と文の分け方
  T8  統計の計算、集計、比較の向き（eval_onestroke.py の compare。作り物の結果で、止まることも確かめる）
  T9  試し画面の JSON
  T10 CTCGuide と入力の形（理想の対数確率で）
  T11 評価だけの加工（cut1・onep）
  T12 設定の照合（eval_onestroke.py の plan・guard と、run の入口の検査）
  T13 学習用の文との近さの印
モデルを使う検査（--with_model を付けたときだけ。CPU）:
  M1  読み取り部の数ステップ（train_encoder_os.py。--real words も）
  M2  一体型の数ステップ（train_llm.py --forms。長さの記録、記録（manifest）、形ごとの開発用データ、同じ名前の出力と --overwrite）
  M3  重みの照合（check_trainable）と、train_llm.py --forms の入口の検査
  M4  3 文の評価（eval_onestroke.py の run・enc・compare。監視用の mon の文で。学習したばかりの重み、読み取り部の差し替えも）
  M5  詰め物への依存（表示が主。合否を付けるのは 1 つだけ）
実行スクリプトの検査（--with_script を付けたときだけ。run_onestroke.sh smoke が、M1〜M5 のあとに通す。CPU で 10 分ほど）:
  M6  run_onestroke.sh の全部の段（DRY=1 の all は表示だけ。MINI=1 の all は 3 更新・3 文で実際に通す。出力は <out_dir>/m6 の下）

出力は --out_dir にだけ書く（既定は、一時フォルダの下の nazori_onestroke/test）。results/ には書かない。
検査では、測る文（m1・m2）を復号しない。モデルを使わない数え上げ（T1・T7・T13）は m1 の文も読む。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True                      # -B を付け忘れても __pycache__ を増やさない

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # transformers を読み込む前に置く（保存済みのモデルだけを使う）
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"         # DataLoader の子プロセスにも伝える

import jaconv  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
import onestroke as osk  # noqa: E402
import runlog  # noqa: E402
from encoder import POS, Corpus  # noqa: E402
from feats import MAX_EXTRA, SYMBOLS, featurize  # noqa: E402
from kana_romaji import kana_to_romaji  # noqa: E402
from synth2 import DwellConfig, random_style, runs, synth_stroke  # noqa: E402

# 指紋の定数（最初に出た値。合成器・特徴量・乱数を引く順番が変わると、ここが変わる）。
# numpy・scipy の版が記録と違うときは、指紋が違っても不合格にせず知らせる。
FP_VERSIONS = {"numpy": "2.5.5", "scipy": "1.18.1"}
T2_FP = {
    "chunk": "17cbf269d33bb0128d84455de0808fb7da87aa40",
    "one": "e306ea05000c7d8dd559b00602d2ab97cdc3b902",
    "lift1": "4b490393d32127553e6a6109a0b88c1f93b2ff5e",
    "lift2": "16cb6633425ac6869539f53722326e6703d5e3bf",
}
T7_FP = {                                            # make_eval_items（種 EVAL_SEED と COND_CODE）の、固定の 20 文の指紋
    "one": "fb5963ea867299a7529b4b6d7e2fc0b882ebcc13",
    "lift1": "96221c3c80a8e290d098f5b3a78401b3b359f7ed",
    "lift2": "40d7ad28ca516f18312e3dfb68f1669d32b27901",
    "lift1r": "9fce3c34195b3f2ac7b1983f1ea472bdb722b0bc",
}
T11_FP = {
    "cut1": "3dd4516dc1a0a5fd9ab882550a0814f56d19e3f6",
    "onep": "6dbcf96e2528b2a42db6539f4af2199e3ea331ff",
}
FP_SENTS = "200:220"                                 # 指紋に使う固定の 20 文（監視用の文の先頭）

# まだない検査（あとの段で足したら、ここから消す）
PLANNED: list = []


class Check:
    """検査 1 つの中の、合否の記録。"""

    def __init__(self, name: str):
        self.name, self.n, self.fails = name, 0, []

    def ok(self, cond, msg: str) -> bool:
        self.n += 1
        if not cond:
            self.fails.append(msg)
            print(f"    不合格: {msg}", flush=True)
        return bool(cond)

    def eq(self, got, want, msg: str) -> bool:
        return self.ok(got == want, f"{msg}: {got!r}（期待 {want!r}）")

    def raises(self, exc, fn, msg: str) -> bool:
        try:
            fn()
        except exc:
            return self.ok(True, msg)
        except Exception as e:                       # noqa: BLE001
            return self.ok(False, f"{msg}: {type(e).__name__} が出た（期待 {exc.__name__}）")
        return self.ok(False, f"{msg}: 例外が出なかった（期待 {exc.__name__}）")

    def note(self, msg: str) -> None:
        print(f"    {msg}", flush=True)


_CACHE: dict = {}


def corpus(split: str) -> Corpus:
    if split not in _CACHE:
        _CACHE[split] = Corpus(split)
    return _CACHE[split]


def same_trajs(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def digest(fps) -> str:
    return hashlib.sha1("".join(fps).encode()).hexdigest()


def check_fp(c: Check, got: dict, want: dict, label: str) -> None:
    """指紋を定数と比べる。版が記録と違うときは、不合格にせず知らせる。"""
    now = {k: metadata.version(k) for k in FP_VERSIONS}
    for k, v in got.items():
        if want.get(k) == v:
            c.ok(True, f"{label} の指紋 {k}")
        elif now != FP_VERSIONS:
            c.note(f"注意: {label} の指紋 {k} が記録と違う（{v}）。numpy・scipy の版が記録（{FP_VERSIONS}）と違う（{now}）ので、不合格にはしない")
        else:
            c.ok(False, f"{label} の指紋 {k} が、プログラムに書いた値と違う: {v}（書いた値 {want.get(k)!r}）")


# ---------------------------------------------------------------- T0 記録の道具

def t0(c: Check, out: Path) -> None:
    d = out / "t0"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "a.bin"
    p.write_bytes(b"nazori" * 1000)
    c.eq(runlog.sha256_file(p), hashlib.sha256(b"nazori" * 1000).hexdigest(), "sha256_file")

    import torch
    sd = {"b": np.arange(6, dtype=np.float32).reshape(2, 3), "a": np.ones(4, dtype=np.float32)}
    h = runlog.state_hash(sd)
    c.eq(runlog.state_hash({"a": torch.ones(4), "b": torch.arange(6, dtype=torch.float32).reshape(2, 3)}), h, "state_hash は、名前の順・テンソルでも同じ")
    sd2 = {k: v.copy() for k, v in sd.items()}; sd2["b"][0, 0] = 1e-6
    c.ok(runlog.state_hash(sd2) != h, "state_hash は、値が 1 つ変わると変わる")
    c.ok(runlog.state_hash({"a": sd["a"], "c": sd["b"]}) != h, "state_hash は、名前が変わると変わる")

    code = runlog.code_hashes()
    c.ok("llm/onestroke.py" in code and "llm/train_llm.py" in code and "common/synth2.py" in code, "code_hashes に llm と common の .py がある")
    c.eq(code["common/synth2.py"], runlog.sha256_file(HERE.parent / "common" / "synth2.py"), "code_hashes の値")

    w = d / "w.pt"
    w.write_bytes(b"weights")
    (d / "os1_plan_x.json").write_text("{}", encoding="utf-8")
    m = runlog.manifest({"seed": np.int64(1), "workers": 6, "lr": np.float32(2e-4), "forms": "one:1", "out_dir": d},
                        {"init": p, "encoder": d / "none.pt", "out": w, "skip": ""}, {"device": "cpu", "counts": {"one": np.int64(3)}, "ok": np.bool_(True)})
    text = json.dumps(m, ensure_ascii=False)
    c.ok(isinstance(text, str), "manifest は JSON に書ける")
    c.ok(all(k in m for k in ("args", "files", "code", "versions", "device", "env", "plan", "extra", "seed", "workers")), "manifest の項目")
    c.ok(m["seed"] == 1 and type(m["args"]["seed"]) is int and type(m["args"]["lr"]) is float and type(m["extra"]["ok"]) is bool, "manifest の数は Python の数")
    c.eq(m["files"]["init"]["sha256"], runlog.sha256_file(p), "manifest の files の sha256")
    c.ok(m["files"]["encoder"]["exists"] is False and "skip" not in m["files"], "ないファイルは exists=False、空の場所は飛ばす")
    c.ok(all(m["files"][k]["sha256"] == runlog.sha256_file(HERE / "data" / k) for k in ("sentences_test.jsonl", "words.jsonl", "futo_dev_meta.json"))
         and m["files"]["sentences_train.jsonl"]["sha256"], "文・単語のデータと FUTO の説明の sha256")
    c.ok(m["files"]["futo_train_points.npy"]["sha256"] is None and m["files"]["futo_train_points.npy"]["size"] > 0, "大きい FUTO の配列は大きさだけ")
    c.ok(m["device"] == "cpu" and m["workers"] == 6, "装置と子プロセスの数")
    c.ok(all(k in m["versions"] for k in ("python", "torch", "transformers", "peft", "numpy", "scipy")), "版の記録")
    c.ok("HF_HUB_OFFLINE" in m["env"], "環境変数の記録")
    c.eq(m["plan"], {"os1_plan_x.json": runlog.sha256_file(d / "os1_plan_x.json")}, "出力と同じフォルダの os1_plan*.json の sha256")
    c.raises(TypeError, lambda: runlog.manifest({"x": torch.ones(1)}, {}), "記録に入れられない型は TypeError")

    j = d / "m.json"
    j.unlink(missing_ok=True)
    runlog.write_json(j, m)
    c.raises(FileExistsError, lambda: runlog.write_json(j, m), "write_json は、同じ名前があれば止まる")
    runlog.write_json(j, {"a": 1}, overwrite=True)
    c.eq(json.loads(j.read_text(encoding="utf-8")), {"a": 1}, "write_json の overwrite")

    s1 = runlog.snapshot_dir(d)
    c.eq(runlog.snapshot_dir(d), s1, "snapshot_dir は、触らなければ同じ")
    time.sleep(0.01)
    j.write_text('{"a": 2}', encoding="utf-8")
    s2 = runlog.snapshot_dir(d, with_hash=True)
    c.ok({k: v["mtime_ns"] for k, v in s2.items()} != {k: v["mtime_ns"] for k, v in s1.items()}, "snapshot_dir は、書き換えると変わる")
    c.ok(s2["a.bin"]["sha256"] == runlog.sha256_file(p) and set(s2) == set(s1), "snapshot_dir の with_hash")
    c.eq(runlog.snapshot_dir(d / "ない"), {}, "ないフォルダは空")


# ---------------------------------------------------------------- T1 ローマ字の一貫性

def t1(c: Check, out: Path) -> None:
    from decode import full_romaji
    train, test, words = corpus("train").sents, corpus("test").sents, corpus("train").words
    m1 = set(osk.parse_idx("m1"))

    # (a) 保存済みの綴り ＝ kana_to_romaji(reading)
    bad = n = 0
    for s in train + test + words:
        for ch in s["chunks"]:
            for sp in osk.SPELLINGS:
                n += 1
                bad += kana_to_romaji(ch["reading"], sp) != ch[sp]
    c.eq(bad, 0, f"(a) 保存済みの綴りが kana_to_romaji と違う文節（学習用・評価用・単語の {n} 件）")

    # (b)(c)(e)(f) 全文・両方式
    for sp in osk.SPELLINGS:
        stat = {"train": {"mis": 0, "ov": 0}, "test": {"mis": 0, "ov": 0}, "m1": {"mis": 0, "ov": 0}}
        bad_bounds = bad_sym = bad_info = 0
        for name, sents in (("train", train), ("test", test)):
            for i, s in enumerate(sents):
                whole = osk.sentence_keys(s, sp)
                try:
                    b = osk.chunk_bounds(s, sp)
                except AssertionError:
                    bad_bounds += 1
                    continue
                full = [0] + b + [len(whole)]
                bad_bounds += len(b) != len(s["chunks"]) - 1 or any(x >= y for x, y in zip(full[:-1], full[1:]))
                bad_sym += any(ch not in SYMBOLS for ch in whole) or any(ch not in SYMBOLS for k in s["chunks"] for ch in k[sp])
                info = osk.sentence_info(s, sp)
                mis = whole != "".join(k[sp] for k in s["chunks"])
                ov = any(whole[x - 1] == whole[x] for x in b)
                bad_info += info["romaji_mismatch"] != mis or info["boundary_overlap"] != ov or info["n_chunks"] != len(s["chunks"])
                stat[name]["mis"] += mis; stat[name]["ov"] += ov
                if name == "test" and i in m1:
                    stat["m1"]["mis"] += mis; stat["m1"]["ov"] += ov
        c.eq(bad_bounds, 0, f"(b) {sp}: 文節の境目が決まらない／増えていかない文")
        c.eq(bad_info, 0, f"{sp}: sentence_info の印が、直接数えた値と違う文")
        c.eq((stat["train"]["mis"], stat["test"]["mis"], stat["m1"]["mis"]), (4399, 22, 7), f"(c) {sp}: 綴りが食い違う文（学習用, 評価用, m1）")
        c.eq(bad_sym, 0, f"(e) {sp}: 綴りに SYMBOLS の外の文字がある文")
        pct = round(100.0 * stat["train"]["ov"] / len(train), 2)
        c.eq((pct, stat["m1"]["ov"]), (16.27, 40), f"(f) {sp}: 境目で同じキーが続く文（学習用の %, m1）")

    # (d) 評価用の全文で sentence_keys ＝ decode.full_romaji(カタカナの読み)
    bad = sum(osk.sentence_keys(s, sp) != full_romaji(jaconv.hira2kata(osk.sentence_reading(s)), sp) for s in test for sp in osk.SPELLINGS)
    c.eq(bad, 0, "(d) sentence_keys が decode.full_romaji と違う文")

    # span_keys と、文の情報（かなの数の帯）
    s = test[1]
    n = len(s["chunks"])
    c.ok(osk.span_keys(s, 0, n, "hepburn") == osk.sentence_keys(s, "hepburn") and osk.span_keys(s, 1, 2, "kunrei") == s["chunks"][1]["kunrei"],
         "span_keys（全部 ＝ 文全体、1 つ ＝ その文節）")
    infos = [osk.sentence_info(test[i], "hepburn") for i in sorted(m1)]
    c.eq((sum(x["kana6_24"] for x in infos), sum(x["n_kana"] <= 5 for x in infos), sum(x["n_kana"] >= 25 for x in infos), sum(x["band"] == "6-10" for x in infos)),
         (169, 1, 30, 5), "m1 のかなの数（6〜24, 5 以下, 25 以上, 6〜10）")
    c.eq(sum(x["pair"] for x in infos), 200, "m1 は全部が最小対の文")
    c.eq(osk.sentence_info(words[0], "hepburn")["pair"], False, "単語の項目（pair_words なし）でも sentence_info が動く")
    c.ok(all(set(x) == {"n_kana", "band", "kana6_24", "n_chunks", "boundary_overlap", "romaji_mismatch", "pair", "inner_double"} for x in infos), "sentence_info の項目")
    kitte = {"chunks": [{"reading": r, "hepburn": kana_to_romaji(r), "kunrei": kana_to_romaji(r, "kunrei")} for r in ("きってを", "かった")]}
    asu = {"chunks": [{"reading": r, "hepburn": kana_to_romaji(r), "kunrei": kana_to_romaji(r, "kunrei")} for r in ("あすは", "あめ")]}
    c.eq((osk.sentence_info(kitte, "hepburn")["inner_double"], osk.sentence_info(kitte, "hepburn")["boundary_overlap"]), (True, False), "inner_double（kitte の tt）")
    c.eq((osk.sentence_info(asu, "hepburn")["inner_double"], osk.sentence_info(asu, "hepburn")["boundary_overlap"]), (False, True), "boundary_overlap（asuha|ame）")


# ---------------------------------------------------------------- T2 合成の再現性

def t2(c: Check, out: Path) -> None:
    import swipe_llm
    test, train = corpus("test").sents, corpus("train").sents
    idxs = osk.parse_idx(FP_SENTS)

    # (a) 同じ種なら同じ、種を変えると違う
    for form in osk.FORMS:
        same = diff = 0
        for i in idxs[:5]:
            a, ma = osk.synth_form(test[i], np.random.default_rng([1, i]), form)
            b, mb = osk.synth_form(test[i], np.random.default_rng([1, i]), form)
            d, _ = osk.synth_form(test[i], np.random.default_rng([2, i]), form)
            same += same_trajs(a, b) and ma == mb
            diff += not same_trajs(a, d)
        c.eq((same, diff), (5, 5), f"(a) {form}: 同じ種で同じ軌跡／種を変えると違う軌跡（5 文）")

    # (b) 合成器を呼ぶ回数（one は 1 回だけ）
    calls = []

    def counting(*a, **k):
        calls.append(a[0])
        return synth_stroke(*a, **k)

    keep = osk.synth_stroke, swipe_llm.synth_stroke
    osk.synth_stroke = swipe_llm.synth_stroke = counting
    try:
        for i in idxs[:5]:
            s = test[i]
            for form in osk.FORMS:
                calls.clear()
                _, meta = osk.synth_form(s, np.random.default_rng([3, i]), form)
                want = 1 if form == "one" else len(s["chunks"]) if form == "chunk" else meta["n_lift"] + 1
                c.eq(len(calls), want, f"(b) {form}: synth_stroke を呼ぶ回数（文 {i}）")
                c.eq(list(calls), meta["keys"], f"(b) {form}: なぞった綴りが記録（keys）と同じ（文 {i}）")
                if form == "one":
                    c.eq(calls[0], osk.sentence_keys(s, meta["sp"]), f"(b) one は文全体の綴りを 1 回でなぞる（文 {i}）")
    finally:
        osk.synth_stroke, swipe_llm.synth_stroke = keep

    # (c) 1 文節の文では one ＝ chunk
    single = [s for s in train if len(s["chunks"]) == 1][:30]
    c.eq(len(single), 30, "(c) 1 文節の文を 30 個とれた")
    ok = sum(same_trajs(osk.synth_form(s, np.random.default_rng([4, k]), "one")[0], osk.synth_form(s, np.random.default_rng([4, k]), "chunk")[0])
             for k, s in enumerate(single))
    c.eq(ok, 30, "(c) 1 文節の文 30 個で、one と chunk が同じ軌跡")

    # (d) 固定した 20 文 × 4 形の指紋
    got = {}
    for form in osk.FORMS:
        fps = []
        for i in idxs:
            trajs, _ = osk.synth_form(test[i], np.random.default_rng([osk.EVAL_SEED, 7, osk.COND_CODE[form], i]), form)
            fps.append(osk.fingerprint([featurize(t) for t in trajs]))
        got[form] = digest(fps)
    check_fp(c, got, T2_FP, "(d) 合成")

    # (e) synth_form(…, "chunk", style, spelling) ＝ 同じ乱数での synth_sentence(…, style=, spelling=)
    ok = ok2 = 0
    for i in idxs:
        st = random_style(np.random.default_rng([5, i]))
        sp = osk.SPELLINGS[i % 2]
        a, meta = osk.synth_form(test[i], np.random.default_rng([6, i]), "chunk", style=st, spelling=sp)
        b = swipe_llm.synth_sentence(test[i], np.random.default_rng([6, i]), DwellConfig(), style=st, spelling=sp)
        ok += same_trajs(a, b) and meta["sp"] == sp and meta["keys"] == [k[sp] for k in test[i]["chunks"]]
        a2, _ = osk.synth_form(test[i], np.random.default_rng([6, i]), "chunk")
        ok2 += same_trajs(a2, swipe_llm.synth_sentence(test[i], np.random.default_rng([6, i])))
    c.eq((ok, ok2), (len(idxs), len(idxs)), "(e) chunk は synth_sentence と同じ軌跡（ばらつき・綴りを渡したとき, 渡さないとき）")
    # (f) 文節をまとめる形（merge）と iPhone の配置（2026-12-15）。どちらも学習だけで選べる
    c.eq((osk.TRAIN_FORMS[:len(osk.FORMS)], "merge" in osk.FORMS), (osk.FORMS, False), "(f) 評価の条件（FORMS）は変えず、merge は学習だけの一覧にある")
    cover = strokes = 0
    for i in range(200):
        s, (trajs, m) = test[i], osk.synth_form(test[i], np.random.default_rng([8, i]), "merge")
        edge = [0] + m["cuts"] + [len(s["chunks"])]                                     # 切れ目は文節の番号（文節の途中では切れない作り）
        want = [osk.span_keys(s, a, b, m["sp"]) for a, b in zip(edge, edge[1:])]           # 「ん」で終わる線は、文節ごとの形と同じく nn で終わる
        cover += edge == sorted(set(edge)) and m["keys"] == want and len(trajs) == len(want) == m["n_lift"] + 1
        strokes += len(trajs)
    c.eq(cover, 200, "(f) merge：文節の切れ目だけで離し、線の綴りは、まとめた文節の読みをつないでからローマ字にしたもの（200 文）")
    part = [(len(osk.synth_form(test[i], np.random.default_rng([8, i]), "merge")[0]) - 1) / (len(test[i]["chunks"]) - 1) for i in range(800) if len(test[i]["chunks"]) > 1]
    c.ok(0.44 < float(np.mean(part)) < 0.56, f"(f) merge：切れ目で離した割合の平均が 0.5 の近く（{float(np.mean(part)):.3f}）")
    ends = [osk.synth_form(test[i], np.random.default_rng([8, i]), "merge", merge=osk.MergeOpts(p, p))[1]["n_lift"] for i in range(50) for p in (0.0, 1.0)]
    c.eq((sum(ends[0::2]), ends[1::2]), (0, [len(test[i]["chunks"]) - 1 for i in range(50)]), "(f) merge：割合 0 なら一筆、1 なら文節ごと")
    mid = {ch: (osk.iphone_to_v1([p])[0] - np.asarray(osk.POS[ch], float)) for ch, p in osk.POS_IPHONE.items()}
    c.ok(max(float(np.abs(v).max()) for v in mid.values()) < 1e-9, "(f) iPhone の配置のキーの中心は、直すと学習の配置の中心になる（全部のキー）")
    far = []
    for i in range(40):
        for lay in osk.LAYOUTS:
            t, m = osk.synth_form(test[i], np.random.default_rng([9, i]), "merge", layout=lay)
            far += [float(np.linalg.norm(tr[0, :2] - np.asarray(osk.POS[g[0]], float))) for tr, g in zip(t, m["keys"])]
    c.ok(float(np.median(far)) < 0.6, f"(f) どちらの配置でも、線は最初のキーの近くから始まる（中央値 {float(np.median(far)):.2f} キー）")
    c.raises(ValueError, lambda: osk.synth_form(test[0], np.random.default_rng(0), "chunk", layout="jis"), "(f) 知らない配置は ValueError")

    # (g) 継ぎ合わせの線（stitch.py。2026-12-15）。部品の表がないときは飛ばす
    if (osk.DATA / "stitch_units.npz").exists():
        good = same = near = nt = 0
        for i in range(60):
            for k, (syn, form, lay) in enumerate((("stitcho", "chunk", "v1"), ("stitcho", "merge", "iphone"), ("stitchod", "one", "v1"), ("stitch", "lift1", "v1"))):
                (a, m), (b, _) = (osk.synth_form(test[i], np.random.default_rng([10, k, i]), form, synth=syn, layout=lay) for _ in range(2))
                good += len(a) == len(m["keys"]) and all(len(x) >= 3 and np.isfinite(x).all() and np.all(np.diff(x[:, 2]) > 0) for x in a)
                same += same_trajs(a, b)
                d = [float(np.linalg.norm(x[j, :2] - np.asarray(osk.POS[g[j]], float))) for x, g in zip(a, m["keys"]) for j in (0, -1)]
                near += sum(v < 1.2 for v in d); nt += len(d)
        c.eq((good, same), (240, 240), "(g) 継ぎ合わせ：線の数が綴りの数と同じで、時刻が増えていき、同じ種なら同じ線（4 種類 × 60 文）")
        c.ok(near / nt > 0.95, f"(g) 継ぎ合わせ：どちらの配置でも、線の始まりと終わりは、最初と最後のキーの近く（1.2 キー以内が {near / nt:.1%}）")
    else:
        c.note("（飛ばした）(g) 継ぎ合わせの線：data/stitch_units.npz がない")

    c.raises(ValueError, lambda: osk.synth_form(test[0], np.random.default_rng(0), "lift1r"), "知らない形は ValueError（lift1r は retouch=True で lift1 を呼ぶ）")


# ---------------------------------------------------------------- T3 離れた形が綴り全体をもれなく覆う

def t3(c: Check, out: Path) -> None:
    train = corpus("train").sents
    pick = np.random.default_rng(5).choice(len(train), size=2000, replace=False)
    sents = [train[int(i)] for i in pick]
    rng = np.random.default_rng(31)
    bad = {k: 0 for k in ("join", "order", "count", "piece", "flag", "time", "finite", "over")}
    cuts_multi = hit_multi = in_double = short = n_run = 0
    for s in sents:
        multi = len(s["chunks"]) >= 2
        for sp in osk.SPELLINGS:
            whole = osk.sentence_keys(s, sp)
            bounds = osk.chunk_bounds(s, sp)
            for form in ("lift1", "lift2"):
                trajs, meta = osk.synth_form(s, rng, form, spelling=sp)
                n_run += 1
                cuts = meta["cuts"]
                bad["join"] += "".join(meta["target_keys"]) != whole or meta["keys"] != meta["target_keys"]
                bad["order"] += any(not 0 < x < len(whole) for x in cuts) or any(a >= b for a, b in zip(cuts[:-1], cuts[1:]))
                bad["count"] += not (len(trajs) == len(meta["keys"]) == meta["n_lift"] + 1 == len(cuts) + 1)
                bad["over"] += meta["n_lift"] > osk.N_LIFT[form]
                bad["piece"] += bool(cuts) and any(len(runs(p)[0]) < 2 for p in meta["target_keys"])
                bad["flag"] += meta["cut_at_boundary"] != [x in bounds for x in cuts] or meta["cut_in_double"] != [whole[x - 1] == whole[x] for x in cuts]
                bad["time"] += any(t.ndim != 2 or t.shape[1] != 3 or not np.all(np.diff(t[:, 2]) > 0) for t in trajs)
                bad["finite"] += any(not np.all(np.isfinite(t)) for t in trajs)
                short += meta["n_lift"] < osk.N_LIFT[form]
                in_double += sum(meta["cut_in_double"])
                if multi:
                    cuts_multi += len(cuts); hit_multi += sum(meta["cut_at_boundary"])
    c.eq(n_run, 8000, "2,000 文 × 2 方式 × 1・2 か所")
    c.eq(bad["join"], 0, "切れ端の綴りをつなぐと文全体の綴りに戻らない例")
    c.eq(bad["order"], 0, "切る位置が 0 < c1 < c2 < len でない例")
    c.eq(bad["count"], 0, "なぞりの本数 ＝ n_lift ＋ 1 でない例")
    c.eq(bad["over"], 0, "頼んだ数より多く切れた例")
    c.eq(bad["piece"], 0, "縮めたキーが 2 個未満の切れ端がある例")
    c.eq(bad["flag"], 0, "cut_at_boundary・cut_in_double が、直接数えた値と違う例")
    c.eq(bad["time"], 0, "時刻が増えていかない軌跡")
    c.eq(bad["finite"], 0, "有限でない値のある軌跡")
    rate = hit_multi / cuts_multi
    c.ok(0.30 <= rate <= 0.45, f"文節が 2 つ以上の文で、切る位置が境目に当たる割合 {rate:.1%}（30〜45% のはず）")
    c.ok(hit_multi < cuts_multi, "境目でない位置も出る")
    c.note(f"切る位置 {cuts_multi} か所（文節 2 つ以上の文）のうち境目 {rate:.1%}。同じキーの連続の中で切れた {in_double} か所。切る数が減った例 {short}/{n_run}")

    # p_cut_boundary = 0 なら、境目に当たるのは偶然だけ（5〜20%）
    rng = np.random.default_rng(32)
    hit = tot = 0
    for s in sents:
        if len(s["chunks"]) < 2:
            continue
        for sp in osk.SPELLINGS:
            whole, bounds = osk.sentence_keys(s, sp), osk.chunk_bounds(s, sp)
            for n in (1, 2):
                cuts = osk.choose_cuts(whole, n, rng, bounds, 0.0)
                tot += len(cuts); hit += sum(x in bounds for x in cuts)
    c.ok(0.05 <= hit / tot <= 0.20, f"p_cut_boundary=0（choose_cuts を直接）で境目に当たる割合 {hit / tot:.1%}（5〜20% のはず）")
    hit = tot = 0
    for s in sents[:300]:
        if len(s["chunks"]) < 2:
            continue
        for form in ("lift1", "lift2"):
            _, meta = osk.synth_form(s, rng, form, lift=osk.LiftOpts(p_cut_boundary=0.0))
            tot += len(meta["cuts"]); hit += sum(meta["cut_at_boundary"])
    c.ok(0.05 <= hit / tot <= 0.20, f"p_cut_boundary=0（synth_form。300 文）で境目に当たる割合 {hit / tot:.1%}（5〜20% のはず）")

    # 短い綴りでも落ちない（切る数が減る）
    def mk(*readings):
        return {"chunks": [{"reading": r, "hepburn": kana_to_romaji(r), "kunrei": kana_to_romaji(r, "kunrei")} for r in readings]}

    for readings, want in ((("あ",), (0, 0)), (("あい",), (0, 0)), (("あ", "い", "う"), (0, 0)), (("ああああ",), (0, 0)),
                           (("あいうえ",), (1, 1)), (("あいうえ", "おかきく", "けこさし"), (1, 2))):
        s = mk(*readings)
        got = []
        for form in ("lift1", "lift2"):
            trajs, meta = osk.synth_form(s, np.random.default_rng(1), form, spelling="hepburn")
            got.append(meta["n_lift"])
            c.ok(len(trajs) == meta["n_lift"] + 1 and "".join(meta["target_keys"]) == osk.sentence_keys(s, "hepburn"), f"短い綴り {''.join(readings)}（{form}）")
        c.eq(tuple(got), want, f"短い綴り {''.join(readings)} で切れた数（lift1, lift2）")
    c.eq(osk.choose_cuts("a", 2, np.random.default_rng(0)), [], "1 文字の綴りは切らない")

    # retouch=True：2 本目以降の keys の頭が、前の keys の最後と同じ。target_keys は変わらない
    bad_head = bad_target = bad_first = bad_form = added = n = 0
    for k, s in enumerate(sents[:300]):
        for form in ("lift1", "lift2"):
            a, ma = osk.synth_form(s, np.random.default_rng([33, k]), form, spelling="hepburn")
            b, mb = osk.synth_form(s, np.random.default_rng([33, k]), form, spelling="hepburn", lift=osk.LiftOpts(retouch=True))
            n += 1
            bad_target += mb["target_keys"] != ma["target_keys"] or mb["cuts"] != ma["cuts"]
            bad_head += any(mb["keys"][j][0] != mb["keys"][j - 1][-1] for j in range(1, len(mb["keys"])))
            bad_form += any(mb["keys"][j] not in (mb["target_keys"][j], mb["target_keys"][j - 1][-1] + mb["target_keys"][j]) for j in range(1, len(mb["keys"])))
            bad_form += mb["keys"][0] != mb["target_keys"][0]
            bad_first += not np.array_equal(a[0], b[0])
            added += sum(x != y for x, y in zip(mb["keys"], mb["target_keys"]))
    c.eq((bad_target, bad_head, bad_form, bad_first), (0, 0, 0, 0), f"retouch=True（{n} 例）：目標の綴りと切る位置は同じ／頭が前の最後と同じ／足すのは 1 キーだけ／1 本目は同じ軌跡")
    c.ok(added > 0, f"retouch=True で、頭にキーを足したなぞりがある（{added} 本）")


# ---------------------------------------------------------------- T4 長さ

def t4(c: Check, out: Path) -> None:
    import torch
    from encoder import GestureEncoder
    from swipe_llm import STACK

    # (a) 埋め込みの数と文脈の長さが式どおり
    table = {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 255: 64, 256: 64, 257: 65, 1023: 256, 1024: 256}
    conv = torch.nn.Conv1d(1, 1, kernel_size=5, stride=2, padding=2)          # 読み取り部の畳み込みと同じ形
    for n, want in table.items():
        ol = GestureEncoder.out_lengths(torch.tensor([n]))
        el = int(torch.div(ol + STACK - 1, STACK, rounding_mode="floor")[0])   # swipe_llm.encode_strokes と同じ式
        c.ok(osk.embed_len(n) == want == el and type(osk.embed_len(n)) is int, f"(a) embed_len({n}) = {osk.embed_len(n)}（期待 {want}、モデルの式 {el}）")
        c.eq(conv(torch.zeros(1, 1, n)).shape[-1], int(ol[0]), f"(a) 畳み込みのあとの長さ（{n} フレーム）")
        c.eq(osk.context_len([n], 7, 3), want + 0 + 3 + 7, f"(a) context_len([{n}], 7, 3)")
    c.eq(osk.context_len([5, 256, 1024], 10, 3), 2 + 64 + 256 + 2 + 3 + 10, "(a) context_len（3 本：埋め込み ＋ 区切り 2 ＋ 印 3 ＋ 目標 10）")
    c.eq(osk.context_len(list(table), osk.MAX_NEW, osk.N_PROMPT), sum(table.values()) + 9 + 3 + 80, "(a) context_len（10 本、評価の数え方）")

    # 上限を超えた理由（先に当たったもの）と、CTC に入るかどうか
    c.eq(osk.length_reason([300, 300], 10, 3, 256, 440, 1024), "stroke", "length_reason：1 本が上限超え（合計も超えているが、先に当たるのは stroke）")
    c.eq(osk.length_reason([200, 200, 200], 10, 3, 256, 440, 1024), "sent", "length_reason：合計が上限超え")
    c.eq(osk.length_reason([1024] * 4, 10, 3, 1024, 10 ** 6, 1024), "ctx", "length_reason：文脈の上限超え")
    c.eq(osk.length_reason([1024], 61, 3, 1024, 1024, 1024), None, "length_reason：上限ちょうどは超えていない")
    c.eq(osk.length_reason([1025], 61, 3, 1024, 2048, 1024), "stroke", "length_reason：1,025 フレームは超え")
    ctc = torch.nn.CTCLoss(blank=0, reduction="sum", zero_infinity=False)
    for n_frames, keys in ((9, "kitte"), (11, "kitte"), (12, "kitte"), (3, "aa"), (5, "aa"), (2, "a"), (1, "ab"), (3, "ab"), (7, "nnnn"), (13, "nnnn")):
        t_out = (n_frames - 1) // 2 + 1
        lp = torch.full((t_out, 1, len(SYMBOLS) + 1), 1.0 / (len(SYMBOLS) + 1)).log()
        loss = ctc(lp, torch.tensor([[SYMBOLS.index(k) + 1 for k in keys]]), torch.tensor([t_out]), torch.tensor([len(keys)]))
        c.eq(osk.ctc_fits(n_frames, keys), bool(torch.isfinite(loss)), f"ctc_fits({n_frames}, {keys!r}) が、torch の CTC 損失が有限かどうかと同じ")

    t4_stream(c)


def tokenizer():
    if "tok" not in _CACHE:
        import swipe_llm
        _CACHE["tok"] = swipe_llm.load_tokenizer("small")
    return _CACHE["tok"]


def arrays_equal(a, b) -> bool:
    """特徴量のリストどうしが完全に同じか（DataLoader を通したテンソルでも、numpy の配列でもよい）。"""
    return len(a) == len(b) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def replay_stream(seed: int, forms: str, p_word: float, n_max: int, w: int = 0) -> dict:
    """MixedFormSamples の流れを、クラスを使わずに、仕様に書いた乱数の順番どおりに作り直す（n → その例）。

    文の流れ default_rng([seed, w, 0])：単語か文か → どの単語・文か → ばらつき → 綴りの方式。
    形と軌跡 default_rng([seed, w, 1, n])：形の抽選（必ず引く）→ 合成。
    一筆は synth_stroke を直接、文節ごと・単語は synth_sentence を直接呼ぶ（離れた形だけ osk.synth_form。T2・T3 で確かめてある）。
    """
    import swipe_llm
    train, tok = corpus("train"), tokenizer()
    pairs = osk.parse_mix(forms, osk.FORMS)
    rs = np.random.default_rng([seed, w, 0])
    out = {}
    for n in range(1, n_max + 1):
        if rs.random() < p_word:
            i = int(rs.choice(len(train.words), p=train.wp) if rs.random() < 0.5 else rs.integers(len(train.words)))
            sent, sid, form = train.words[i], -1 - i, "word"
        else:
            i = int(rs.integers(len(train.sents)))
            sent, sid, form = train.sents[i], i, None
        style = random_style(rs)
        sp = "hepburn" if rs.random() < 0.5 else "kunrei"
        rt = np.random.default_rng([seed, w, 1, n])
        u, acc = rt.random(), 0.0
        if form is None:
            for name, p in pairs:
                acc += p
                if u < acc:
                    form = name
                    break
        if form in ("word", "chunk"):
            trajs, n_lift = swipe_llm.synth_sentence(sent, rt, DwellConfig(), style=style, spelling=sp), 0
        elif form == "one":
            st = dict(style, v0=style["v0"] * float(np.exp(rt.normal(0, 0.1))))
            trajs, n_lift = [synth_stroke(osk.sentence_keys(sent, sp), POS, rt, dwell=DwellConfig(), **st)], 0
        else:
            trajs, meta = osk.synth_form(sent, rt, form, style=style, spelling=sp)
            n_lift = meta["n_lift"]
        out[n] = {"sid": sid, "sp": sp, "form": form, "n_lift": n_lift, "feats": [featurize(t) for t in trajs],
                  "tgt": swipe_llm.target_ids(tok, sent)}
    return out


def why_skipped(ex: dict, max_stroke: int, max_sent: int, max_ctx: int):
    """上限を超えた理由を、検査の側で数え直す（先に当たったもの）。"""
    lens = [len(f) for f in ex["feats"]]
    if max(lens) > max_stroke:
        return "stroke"
    if sum(lens) > max_sent:
        return "sent"
    ctx = sum(((n - 1) // 2 + 1 + 1) // 2 for n in lens) + len(lens) - 1 + 3 + len(ex["tgt"])
    return "ctx" if ctx > max_ctx else None


def t4_stream(c: Check) -> None:
    """T4 の (b)〜(f)：学習データの流れの、長さの上限と外した数。"""
    import itertools

    # (b)(c)(d) 単語なし・one:0.5,lift1:0.25,lift2:0.25 を 300 例（引いた数）。上限 1 本 256 と 1,024
    forms, seed = "one:0.5,lift1:0.25,lift2:0.25", 11
    runs_ = {}
    for cap in (256, 1024):
        got = []
        for feats, tgt, tag in osk.MixedFormSamples(seed=seed, p_word=0.0, forms=forms, max_stroke_frames=cap, max_sent_frames=1024):
            got.append((feats, tgt, tag))
            if tag["n"] >= 300:
                break
        runs_[cap] = got
    ref = replay_stream(seed, forms, 0.0, max(g[-1][2]["n"] for g in runs_.values()))
    for cap, got in runs_.items():
        drawn = got[-1][2]["n"]
        emitted = {f: sum(g[2]["form"] == f for g in got) for f in ("one", "lift1", "lift2")}
        skipped = [tuple(s) for g in got for s in g[2]["skipped"]]
        n_skip = {f: sum(s[0] == f for s in skipped) for f in ("one", "lift1", "lift2")}
        if cap == 256:
            rate = n_skip["one"] / max(1, emitted["one"] + n_skip["one"])
            c.ok(rate >= 0.9, f"(b) 上限 1 本 256：一筆の外れた割合 {rate:.1%}（9 割以上のはず。出した {emitted}、外した {n_skip}）")
        else:
            c.ok(len(skipped) / drawn < 0.02, f"(b) 上限 1 本 1,024：外れた割合 {len(skipped) / drawn:.2%}（2% 未満のはず。外した {n_skip}）")
        c.eq(len(got) + len(skipped), drawn, f"(c) 上限 {cap}：出した数 ＋ 外した数 ＝ 引いた数")
        # 別に数え直す：作り直した流れで、どの例が出て、どの例がどの理由で外れるか
        want_out = [n for n in range(1, drawn + 1) if why_skipped(ref[n], cap, 1024, 1024) is None]
        want_skip = [(ref[n]["form"], why_skipped(ref[n], cap, 1024, 1024)) for n in range(1, drawn + 1) if why_skipped(ref[n], cap, 1024, 1024)]
        c.eq([g[2]["n"] for g in got], want_out, f"(c) 上限 {cap}：出てきた例の番号が、数え直した「外れない例」と同じ")
        c.eq(skipped, want_skip, f"(c) 上限 {cap}：外した印（形, 理由）の並びが、数え直した値と同じ")
        bad_feat = sum(not arrays_equal(g[0], ref[g[2]["n"]]["feats"]) for g in got)
        bad_cap = sum(max(len(f) for f in g[0]) > cap or sum(len(f) for f in g[0]) > 1024 for g in got)
        bad_tag = sum((g[2]["form"], g[2]["sid"], g[2]["sp"], g[2]["n_lift"], g[2]["w"]) !=
                      (ref[g[2]["n"]]["form"], ref[g[2]["n"]]["sid"], ref[g[2]["n"]]["sp"], ref[g[2]["n"]]["n_lift"], 0)
                      or g[1] != ref[g[2]["n"]]["tgt"] or len(g[0]) != g[2]["n_lift"] + 1 for g in got)
        c.eq((bad_feat, bad_cap, bad_tag), (0, 0, 0), f"(d) 上限 {cap}：特徴量が作り直した featurize(軌跡) と違う例／上限を超えた例／付け札・目標が違う例（{len(got)} 例）")

    # 理由の順番（stroke → sent → ctx）。単語あり・文節ごとと離れた形・きつい上限
    forms2, caps = "chunk:0.5,lift2:0.5", (400, 600, 200)
    got = list(itertools.islice(iter(osk.MixedFormSamples(seed=12, forms=forms2, max_stroke_frames=caps[0], max_sent_frames=caps[1], max_ctx=caps[2])), 150))
    drawn = got[-1][2]["n"]
    ref = replay_stream(12, forms2, 0.3, drawn)
    skipped = [tuple(s) for g in got for s in g[2]["skipped"]]
    want_skip = [(ref[n]["form"], why_skipped(ref[n], *caps)) for n in range(1, drawn + 1) if why_skipped(ref[n], *caps)]
    c.eq(skipped, want_skip, "(c) きつい上限（1 本 400・1 文 600・文脈 200）：外した印の並びが、数え直した値と同じ")
    c.ok({"stroke", "sent", "ctx"} <= {s[1] for s in skipped}, f"(c) 3 つの理由がどれも出る（{sorted({s[1] for s in skipped})}）")
    c.eq(len(got) + len(skipped), drawn, "(c) きつい上限：出した数 ＋ 外した数 ＝ 引いた数")
    c.ok(all(arrays_equal(g[0], ref[g[2]["n"]]["feats"]) and g[1] == ref[g[2]["n"]]["tgt"] for g in got), "(d) きつい上限：特徴量と目標が作り直した値と同じ")
    c.ok(any(g[2]["form"] == "word" and g[2]["sid"] < 0 for g in got) and all((g[2]["sid"] < 0) == (g[2]["form"] == "word") for g in got),
         "単語の例は form が word、sid が負（−1−番号）")
    c.raises(ValueError, lambda: osk.MixedFormSamples(forms="one:1", lift=osk.LiftOpts(retouch=True)), "retouch=True は学習データに使えない")
    c.raises(ValueError, lambda: osk.MixedFormSamples(forms="lift1r:1"), "知らない形は ValueError")

    # (e) 上限 256 のまま一筆を混ぜて strip_meta に通すと、RuntimeError で止まる
    stats = osk.new_stats()

    def drain():                                                       # 3,000 例で打ち切る（止まらない誤りがあっても、検査が終わるように）
        ds = osk.MixedFormSamples(seed=13, forms="one:0.5,chunk:0.5", max_stroke_frames=256, max_sent_frames=1024)
        for _ in osk.strip_meta(itertools.islice(iter(ds), 3000), stats):
            pass

    c.raises(RuntimeError, drain, "(e) 上限 256 で一筆を混ぜると、strip_meta が RuntimeError で止まる")
    n_one = stats["emitted"].get("one", 0) + sum(stats["skipped"].get("one", {}).values())
    c.ok(osk.SKIP_CHECK_N <= n_one < osk.SKIP_CHECK_N + 30, f"(e) 止まるのは、一筆を 200 回引いた時点（{n_one} 回）")
    stats = {}                                                         # 空の辞書を渡してもよい
    src = list(itertools.islice(iter(osk.MixedFormSamples(seed=13, forms=osk.DEFAULT_FORMS, max_stroke_frames=1024, max_sent_frames=1024)), 800))
    outp = list(osk.strip_meta(iter(src), stats))
    c.ok(len(outp) == 800 and all(len(o) == 2 and o[0] is s[0] and o[1] is s[1] for o, s in zip(outp, src)), "(e) 上限 1,024 では止まらず、(特徴量, 目標) がそのまま出る（800 例）")
    c.eq(stats["emitted"], {f: sum(s[2]["form"] == f for s in src) for f in {s[2]["form"] for s in src}}, "strip_meta：形ごとの出した数")
    want = {}
    for s in src:
        for form, reason in s[2]["skipped"]:
            want.setdefault(form, {})[reason] = want.setdefault(form, {}).get(reason, 0) + 1
    c.eq(stats["skipped"], want, "strip_meta：形ごと・理由ごとの外した数")
    c.eq(stats["n_lift"], {f: {str(k): sum(s[2]["form"] == f and s[2]["n_lift"] == k for s in src) for k in {s[2]["n_lift"] for s in src if s[2]["form"] == f}}
                           for f in ("lift1", "lift2")}, "strip_meta：離れた形ごとの、実際に切れた数")
    drawn_by = {f: stats["emitted"].get(f, 0) + sum(stats["skipped"].get(f, {}).values()) for f in ("one", "lift1", "lift2")}
    c.eq(sorted(stats["checked"]), sorted(f for f, v in drawn_by.items() if v >= osk.SKIP_CHECK_N), f"strip_meta：200 回引いた形は、外した割合を確かめ終わっている（引いた数 {drawn_by}）")
    c.ok("one" in stats["checked"], "strip_meta：一筆は 200 回を超えている")

    # (f) LongStrokeSamples の short 以外で、ctc_fits がだめな例は出てこない
    got = list(itertools.islice(iter(osk.LongStrokeSamples(seed=14, mix="span:0.4,whole:0.3,piece:0.3", max_frames=1024)), 1200))
    bad = sum(not osk.ctc_fits(len(f), "".join(SYMBOLS[i - 1] for i in y)) for f, y, _ in got)
    c.eq(bad, 0, "(f) span・whole・piece の 1,200 例で、CTC の目標が出力の長さに入らない例")
    c.ok(all(len(f) <= 1024 for f, _, _ in got) and all(tag["sid"] >= 0 and tag["kind"] != "short" for _, _, tag in got), "(f) 上限以内で、文の番号が付いている")
    keep = osk.ctc_fits
    osk.ctc_fits = lambda n_frames, keys: len(keys) % 3 != 0               # わざと厳しい決まりに差し替えて、外す道が通ることを確かめる
    try:
        got2 = list(itertools.islice(iter(osk.LongStrokeSamples(seed=14, mix="short:0.5,whole:0.25,piece:0.25", max_frames=1024)), 300))
    finally:
        osk.ctc_fits = keep
    c.eq(sum(len(y) % 3 == 0 for _, y, tag in got2 if tag["kind"] != "short"), 0, "(f) 決まりを差し替えると、当たる例（short 以外）は出てこない")
    c.ok(sum(len(y) % 3 == 0 for _, y, tag in got2 if tag["kind"] == "short") > 0, "(f) short には、この検査が掛からない")
    reasons = {tuple(s) for _, _, tag in got2 for s in tag["skipped"]}
    c.ok(("whole", "ctc") in reasons and ("piece", "ctc") in reasons and ("short", "ctc") not in reasons, f"(f) 外した印に理由 ctc が付く（{sorted(reasons)}）")


# ---------------------------------------------------------------- T5 データの流れ

def take(ds, n: int, workers: int) -> list:
    """データの流れの先頭 n 件。学習と同じく DataLoader(batch_size=None) を通す（子プロセスなし＝0、あり＝2）。"""
    from torch.utils.data import DataLoader
    it = iter(DataLoader(ds, batch_size=None, num_workers=workers))
    out = [next(it) for _ in range(n)]
    del it
    return out


def same_items(a, b) -> bool:
    """(特徴量, 目標, …) の並びどうしで、特徴量と目標が完全に同じか。特徴量は、配列 1 つでも、配列のリストでもよい。"""
    def feats(x):
        return x if isinstance(x, (list, tuple)) else [x]
    return len(a) == len(b) and all(arrays_equal(feats(x[0]), feats(y[0])) and [int(v) for v in x[1]] == [int(v) for v in y[1]] for x, y in zip(a, b))


def plain_tag(tag) -> bool:
    """付け札の値が、文字列・Python の数・リスト（文字列のリストのリスト）だけか。"""
    def ok(v):
        if type(v) in (str, int):
            return True
        return type(v) is list and all(ok(x) for x in v)
    return type(tag) is dict and all(type(k) is str and ok(v) for k, v in tag.items())


def t5(c: Check, out: Path) -> None:
    import itertools
    import encoder as E
    train, test, tok = corpus("train"), corpus("test"), tokenizer()
    import swipe_llm

    # (a) 同じ設定で 2 回作ると、最初の 50 件が同じ（子プロセスなしと 2 個）。上限をきつくして、外れる例も混ぜる
    mk = {"MixedFormSamples": lambda forms=osk.DEFAULT_FORMS: osk.MixedFormSamples(seed=3, forms=forms, max_stroke_frames=700, max_sent_frames=1024),
          "LongStrokeSamples": lambda: osk.LongStrokeSamples(seed=3, mix=osk.DEFAULT_JA_MIX, max_frames=600),
          "MixLongSamples": lambda: osk.MixLongSamples(seed=3, p_futo=0.5, mix=osk.DEFAULT_JA_MIX, max_frames=600)}
    first = {}
    for name, f in mk.items():
        for w in (0, 2):
            a, b = take(f(), 50, w), take(f(), 50, w)
            first[name, w] = a
            c.ok(same_items(a, b) and [x[2] for x in a] == [x[2] for x in b], f"(a) {name}：同じ設定で 2 回作ると、最初の 50 件が同じ（子プロセス {w} 個）")
        c.ok(not same_items(first[name, 0], first[name, 2]), f"(a) {name}：子プロセス 2 個の並びは、子プロセスなしと違う（子プロセスごとに別の流れ）")
    other = take(osk.MixedFormSamples(seed=4, forms=osk.DEFAULT_FORMS, max_stroke_frames=700, max_sent_frames=1024), 20, 0)
    c.ok(not same_items(other, first["MixedFormSamples", 0][:20]), "(a) 種を変えると違う")

    # (f) 付け札の型：DataLoader(batch_size=None) を通したあとも、文字列・Python の数・リストだけで、JSON に書ける
    keys_want = {"MixedFormSamples": {"form", "n_lift", "n", "w", "sid", "sp", "skipped"}, "LongStrokeSamples": {"kind", "sid", "skipped"},
                 "MixLongSamples": {"kind", "sid", "skipped"}}
    for (name, w), items in first.items():
        tags = [x[2] for x in items]
        bad = sum(not plain_tag(t) or set(t) != keys_want[name] for t in tags)
        try:
            json.dumps(tags)
            dumped = True
        except TypeError:
            dumped = False
        c.ok(bad == 0 and dumped, f"(f) {name}（子プロセス {w} 個）：付け札が文字列・Python の数・リストだけで、json.dumps できる")
        sk = [s for t in tags for s in t["skipped"]]
        c.ok(len(sk) > 0 and all(type(s) is list and len(s) == 2 and all(type(v) is str for v in s) for s in sk),
             f"(f) {name}（子プロセス {w} 個）：外した印 [名前, 理由] も、文字列のリストのまま（{len(sk)} 個）")
    c.eq(sorted({x[2]["w"] for x in first["MixedFormSamples", 2]}), [0, 1], "付け札の w は子プロセスの番号")
    c.eq(sorted({x[2]["w"] for x in first["MixedFormSamples", 0]}), [0], "子プロセスなしの w は 0")

    # (b) chunk:1 と既定の割合：(w, n) が同じ例どうしで、文の番号と綴りの方式が同じ。両方で文節ごと（または単語）なら特徴量も同じ
    for w in (0, 2):
        a = first["MixedFormSamples", w] if w == 2 else take(mk["MixedFormSamples"](), 200, 0)
        b = take(mk["MixedFormSamples"]("chunk:1"), 50 if w == 2 else 200, w)
        by = {(x[2]["w"], x[2]["n"]): x for x in b}
        pairs = [(x, by[x[2]["w"], x[2]["n"]]) for x in a if (x[2]["w"], x[2]["n"]) in by]
        same_sent = sum(x[2]["sid"] == y[2]["sid"] and x[2]["sp"] == y[2]["sp"] and list(x[1]) == list(y[1]) for x, y in pairs)
        both = [(x, y) for x, y in pairs if x[2]["form"] in ("chunk", "word")]
        same_feat = sum(arrays_equal(x[0], y[0]) and x[2]["form"] == y[2]["form"] for x, y in both)
        diff_form = sum(x[2]["form"] != y[2]["form"] for x, y in pairs)
        c.ok(len(pairs) >= 0.6 * len(a) and same_sent == len(pairs),
             f"(b) 子プロセス {w} 個：(w, n) が同じ {len(pairs)} 組のうち、文の番号・綴りの方式・目標が同じ {same_sent} 組")
        c.ok(len(both) > 0 and same_feat == len(both), f"(b) 子プロセス {w} 個：両方で文節ごと・単語の {len(both)} 組は、特徴量も同じ（{same_feat} 組）")
        c.ok(diff_form > 0 and all(y[2]["form"] in ("chunk", "word") for _, y in pairs), f"(b) 子プロセス {w} 個：形だけが違う組がある（{diff_form} 組）")
        if w == 0:                                                      # 外れた例が抜けるだけ：既定の割合の列の番号は、chunk:1 の列の番号の一部
            na, nb = [x[2]["n"] for x in a], [x[2]["n"] for x in b]
            gone = sorted(set(range(1, na[-1] + 1)) - set(na))
            c.ok(na == sorted(na) and nb == sorted(nb) and len(gone) > 0 and len(gone) == sum(len(x[2]["skipped"]) for x in a),
                 f"(b) 子プロセスなし：抜けた番号 {len(gone)} 個 ＝ 付け札が運んだ外した数（外れた例が抜けるだけ）")

    # (c) 縮めると同じ：short だけ・上限 256 なら、既存のクラスと同じ例が同じ順で出る（先頭 300 件。子プロセスなしと 2 個）
    for w in (0, 2):
        c.ok(same_items(take(osk.LongStrokeSamples(seed=1, mix="short:1", max_frames=256), 300, w), take(E.StrokeSamples(seed=1), 300, w)),
             f"(c) LongStrokeSamples（short だけ・256）＝ StrokeSamples（300 件。子プロセス {w} 個）")
        c.ok(same_items(take(osk.MixLongSamples(seed=1, p_futo=0.5, mix="short:1", max_frames=256), 300, w), take(E.MixSamples(seed=1, p_futo=0.5), 300, w)),
             f"(c) MixLongSamples（short だけ・256）＝ MixSamples（300 件。子プロセス {w} 個）")
    c.ok(same_items(list(itertools.islice(iter(osk.LongStrokeSamples(seed=5)), 100)), list(itertools.islice(iter(E.StrokeSamples(seed=5)), 100))),
         "(c) クラスの既定（引数なし）も StrokeSamples と同じ")
    c.ok(same_items(list(itertools.islice(iter(osk.LongStrokeSamples(seed=5, mix="short:1,whole:0")), 100)), list(itertools.islice(iter(E.StrokeSamples(seed=5)), 100))),
         "(c) 割合 0 の種類を書いても、short だけと同じ（種類を選ぶ乱数を引かない）")

    # (d)(e) 学習データの流れ 2,000 件：評価用の文が出ない、混ぜた割合
    test_surf = {s["surface"] for s in test.sents}
    c.ok(not test_surf & {s["surface"] for s in train.sents}, "(d) 学習用の文と評価用の文に、同じ表記の文はない（前提）")
    got = list(itertools.islice(iter(osk.MixedFormSamples(seed=21, forms=osk.DEFAULT_FORMS, max_stroke_frames=1024, max_sent_frames=1024)), 2000))
    hit = wrong = 0
    for feats, tgt, tag in got:
        sent = train.sents[tag["sid"]] if tag["sid"] >= 0 else train.words[-1 - tag["sid"]]
        wrong += list(tgt) != swipe_llm.target_ids(tok, sent)
        hit += tag["sid"] >= 0 and sent["surface"] in test_surf
    c.eq(wrong, 0, "(d) 一体型：付け札の sid で引いた学習用の文（単語）の目標が、出てきた目標と同じ（2,000 件）")
    c.eq(hit, 0, "(d) 一体型：学習データの文の表記が、評価用の 800 文にある件数")
    n_all = {}
    for _, _, tag in got:
        n_all[tag["form"]] = n_all.get(tag["form"], 0) + 1
        for form, _ in tag["skipped"]:
            n_all[form] = n_all.get(form, 0) + 1
    total = sum(n_all.values())
    c.eq(total, got[-1][2]["n"], "(e) 出した数 ＋ 外した数 ＝ 引いた数")
    pw = n_all.get("word", 0) / total
    c.ok(abs(pw - 0.30) <= 0.04, f"(e) 一体型：単語の割合 {pw:.1%}（30±4% のはず）")
    n_sent = total - n_all.get("word", 0)
    for form, p in osk.parse_mix(osk.DEFAULT_FORMS, osk.FORMS):
        r = n_all.get(form, 0) / n_sent
        c.ok(abs(r - p) <= 0.04, f"(e) 一体型：文の中の {form} の割合 {r:.1%}（{p:.0%}±4 ポイントのはず）")

    got = list(itertools.islice(iter(osk.LongStrokeSamples(seed=22, mix=osk.DEFAULT_JA_MIX, max_frames=1024)), 2000))
    hit = wrong = n_long = 0
    for f, y, tag in got:
        if tag["kind"] == "short":
            wrong += tag["sid"] != -1
            continue
        n_long += 1
        sent, keys = train.sents[tag["sid"]], "".join(SYMBOLS[i - 1] for i in y)
        n = len(sent["chunks"])
        if tag["kind"] == "whole":
            ok = keys in {osk.sentence_keys(sent, sp) for sp in osk.SPELLINGS}
        elif tag["kind"] == "span":
            ok = keys in ({osk.sentence_keys(sent, sp) for sp in osk.SPELLINGS} if n <= 2 else
                          {osk.span_keys(sent, i, i + m, sp) for sp in osk.SPELLINGS for m in (2, 3) for i in range(n - m + 1)})
        else:
            ok = any(keys in osk.sentence_keys(sent, sp) for sp in osk.SPELLINGS) and len(runs(keys)[0]) >= 2
        wrong += not ok
        hit += sent["surface"] in test_surf
    c.eq(wrong, 0, f"(d) 読み取り部：付け札の sid で引いた学習用の文から、その種類の綴りが作れる（short 以外の {n_long} 件）")
    c.eq(hit, 0, "(d) 読み取り部：学習データ（short 以外）の文の表記が、評価用の 800 文にある件数")
    n_kind = {}
    for _, _, tag in got:
        n_kind[tag["kind"]] = n_kind.get(tag["kind"], 0) + 1
        for kind, _ in tag["skipped"]:
            n_kind[kind] = n_kind.get(kind, 0) + 1
    total = sum(n_kind.values())
    for kind, p in osk.parse_mix(osk.DEFAULT_JA_MIX, osk.KINDS):
        r = n_kind.get(kind, 0) / total
        c.ok(abs(r - p) <= 0.04, f"(e) 読み取り部：{kind} の割合 {r:.1%}（{p:.0%}±4 ポイントのはず）")
    got = list(itertools.islice(iter(osk.MixLongSamples(seed=23, p_futo=0.5, mix=osk.DEFAULT_JA_MIX, max_frames=1024)), 2000))
    r = sum(tag["kind"] == "futo" for _, _, tag in got) / len(got)
    c.ok(abs(r - 0.5) <= 0.04, f"(e) MixLongSamples：英語の実データの割合 {r:.1%}（50±4% のはず）")
    c.ok(all(tag == {"kind": "futo", "sid": -1, "skipped": []} for _, _, tag in got if tag["kind"] == "futo"), "英語の例の付け札")
    c.ok(all(len(f) <= 256 for f, _, tag in got if tag["kind"] == "futo") and max(len(f) for f, _, tag in got if tag["kind"] != "futo") > 256,
         "英語の上限は 256 のまま、日本語の合成は 256 を超える例がある")

    # parse_mix
    c.eq(osk.parse_mix("one:1,chunk:1", osk.FORMS), [("one", 0.5), ("chunk", 0.5)], "parse_mix：書いた順で、合計 1 に直す")
    c.eq([k for k, _ in osk.parse_mix(osk.DEFAULT_FORMS, osk.FORMS)], ["one", "lift1", "lift2", "chunk"], "parse_mix：既定の割合の順")
    c.ok(abs(sum(v for _, v in osk.parse_mix(osk.DEFAULT_JA_MIX, osk.KINDS)) - 1) < 1e-12, "parse_mix：合計 1")
    for bad in ("zzz:1", "one:-1", "one:0,chunk:0", "one:1,one:1", "one", "one:x", "", "one:1,", "one:nan"):
        c.raises(ValueError, lambda bad=bad: osk.parse_mix(bad, osk.FORMS), f"parse_mix({bad!r}) は ValueError")
    c.raises(ValueError, lambda: osk.parse_mix("short:1", osk.FORMS), "parse_mix：選べる名前の外は ValueError")


# ---------------------------------------------------------------- T6 バッチの形

def check_batch(c: Check, b, cost: int, max_batch: int, label: str) -> tuple:
    x, lens, y, tl = b[:4]
    bsz, t = int(x.shape[0]), int(x.shape[1])
    ok = (tuple(x.shape) == (bsz, t, 32) and t % 32 == 0 and bsz * t * t <= cost and bsz <= max_batch and int(lens.max()) <= t
          and t - int(lens.max()) < 32 and len(y) == int(tl.sum()) and len(lens) == len(tl) == bsz
          and all(float(x[k, int(lens[k]):].abs().sum()) == 0.0 for k in range(bsz)))
    if not ok:
        c.ok(False, f"{label}：バッチの形が決まりどおりでない（B={bsz}, T={t}）")
    return bsz, t


def t6(c: Check, out: Path) -> None:
    import itertools
    import random
    import torch
    import encoder as E
    from train_llm import batches_from

    # 長いなぞりを混ぜたデータ 1,024 例を、1 回の溜めで
    src = list(itertools.islice(iter(osk.MixLongSamples(seed=31, p_futo=0.5, mix=osk.DEFAULT_JA_MIX, max_frames=1024)), 1024))
    random.seed(0)
    bs = list(osk.budget_batches(iter(src), pool_items=1024, with_info=True))
    shapes = [check_batch(c, b, osk.ENC_COST, 128, "budget_batches") for b in bs]
    c.ok(all(len(b) == 5 for b in bs), "with_info=True は (x, lens, y, tl, info)")
    c.eq(sum(s[0] for s in shapes), 1024, "1 回の溜めで、入れた例の数だけ出る")
    c.ok(all(b[4]["B"] == s[0] and b[4]["T"] == s[1] and sum(b[4]["kinds"].values()) == s[0] and b[4]["len_max"] == int(b[1].max())
             and sum(b[4]["frames"].values()) == int(b[1].sum()) for b, s in zip(bs, shapes)), "info の B・T・種類別の件数・フレーム数が、バッチと合う")
    c.ok(max(s[1] for s in shapes) > 512 and len({s[1] for s in shapes}) > 5, f"長いバッチがある（長さ {sorted({s[1] for s in shapes})}）")
    odd = [(b[4]["B"], b[4]["len_min"]) for b in bs if b[4]["B"] != min(128, osk.ENC_COST // b[4]["T"] ** 2)]
    c.ok(len(odd) <= 1 and all(lmin == min(len(s[0]) for s in src) for _, lmin in odd),
         f"端数のバッチは、いちばん短い例の側に 1 つだけ（ほかは、長さで決まる件数ちょうど。端数 {odd}）")
    random.seed(0)
    raw = list(osk.budget_batches(iter(src), pool_items=1024, raw=True))
    ids = [id(f) for pairs, _ in raw for f, _ in pairs]
    c.ok(len(ids) == 1024 and set(ids) == {id(s[0]) for s in src}, "raw=True：入れた例がちょうど 1 回ずつ出る")
    c.ok(all(len(p) == 2 for pairs, _ in raw for p in pairs) and [i["B"] for _, i in raw] == [s[0] for s in shapes], "raw=True は、詰める前の (特徴量, 目標) のリストと info（with_info と同じ区切り）")
    n_skip = sum(len(s[2]["skipped"]) for s in src)
    c.eq(sum(v for b in bs for d in b[4]["skipped"].values() for v in d.values()), n_skip, "info の skipped の合計 ＝ 例が運んできた外した数")
    random.seed(0)
    plain = list(osk.budget_batches(iter([(s[0], s[1]) for s in src]), pool_items=1024))
    c.ok(len(plain) == len(bs) and all(len(p) == 4 and all(torch.equal(a, b) for a, b in zip(p, q[:4])) for p, q in zip(plain, bs)),
         "付け札のない例 (特徴量, 目標) でも同じバッチ。既定は (x, lens, y, tl)")

    # 長さごとの件数（作り物の例）：384 まで 128、448 で 94、512 で 72、640 で 46、768 で 32、896 で 23、1,024 で 18
    table = {32: 128, 256: 128, 384: 128, 448: 94, 512: 72, 640: 46, 768: 32, 896: 23, 1024: 18}
    for t, want in table.items():
        fake = [(np.zeros((t, 32), np.float32), [1, 2]) for _ in range(300)]
        got = [int(b[0].shape[0]) for b in osk.budget_batches(iter(fake), pool_items=300)]
        c.ok(sorted(got, reverse=True)[:-1] == [want] * (len(got) - 1) and sum(got) == 300 and want == min(128, osk.ENC_COST // (t * t)),
             f"{t} フレームのバッチは {want} 件（出た件数 {sorted(set(got), reverse=True)}）")
    fake = [(np.zeros((n, 32), np.float32), [1]) for n in (1024, 1000, 993, 990, 40, 30)]
    got = [(int(b[0].shape[0]), int(b[0].shape[1])) for b in osk.budget_batches(iter(fake), cost=2 * 1024 ** 2, max_batch=128, pool_items=6)]
    c.eq(sorted(got), [(2, 64), (2, 1024), (2, 1024)], "cost を変えられる（2×1,024² なら、1,024 フレームは 2 件ずつ）")
    c.eq([int(b[0].shape[0]) for b in osk.budget_batches(iter(fake), max_batch=1, pool_items=6)], [1] * 6, "max_batch を変えられる")
    got = [int(b[0].shape[0]) for b in osk.budget_batches(iter(fake * 3), max_batch=4, pool_items=6)]
    c.ok(sum(got) == 18 and max(got) <= 4 and len(got) == 6, f"溜めより多い例は、溜めごとに区切る（{got}）")
    c.eq([int(b[0].shape[0]) for b in osk.budget_batches(iter([(np.zeros((2000, 32), np.float32), [1])] * 3), cost=100, pool_items=3)], [1, 1, 1],
         "cost より大きい例も、1 件のバッチで出る（落とさない）")

    # 256 フレーム以下のデータでは、既存の bucketed_batches(…, 128) と同じバッチが同じ順（最初の 40 バッチ ＝ 溜め 2 回分）
    short = list(itertools.islice(iter(E.MixSamples(seed=1)), 8192))
    random.seed(0)
    a = list(itertools.islice(E.bucketed_batches(iter(short), 128), 40))
    random.seed(0)
    b = list(itertools.islice(osk.budget_batches(iter(short)), 40))
    c.ok(len(a) == len(b) == 40 and all(all(torch.equal(p, q) for p, q in zip(x, y)) for x, y in zip(a, b)),
         "256 フレーム以下のデータで、random.seed(0) のとき bucketed_batches(…, 128) と最初の 40 バッチが同じ")

    # 実データを混ぜるバッチ（--real words の道。作り物の実データで）
    rng = np.random.default_rng(5)
    real = [{"traj": synth_stroke(k, POS, rng, **random_style(rng)), "target": k} for k in ("kitte", "gakkou", "ame", "nihongo", "a" * 3 + "shita")]
    random.seed(0)
    replay = osk.budget_batches(iter(src), cost=int(osk.ENC_COST * 0.75), max_batch=round(128 * 0.75), pool_items=1024, raw=True)
    mixed = list(osk.real_mix_batches(replay, real, np.random.default_rng(0), 0.25))
    ok = n_real = 0
    for b in mixed:
        bsz, t = check_batch(c, b, osk.ENC_COST, 128, "real_mix_batches")
        i = b[4]
        ok += (i["n_real_drawn"] == max(1, round(i["n_replay"] / 3)) and i["n_real"] == i["n_real_drawn"] >= 1 and i["B"] == bsz == i["n_replay"] + i["n_real"]
               and i["T"] == t and i["kinds"]["real"] == i["n_real"] and sum(i["kinds"].values()) == bsz and i["n_replay"] <= 96)
        n_real += i["n_real"]
    c.eq(ok, len(mixed), f"real_mix_batches：どのバッチにも実データが入り、引いた件数が max(1, round(復習の件数 / 3))（{len(mixed)} バッチ、実データ {n_real} 件）")
    c.eq(sum(b[4]["n_replay"] for b in mixed), 1024, "real_mix_batches：復習の例は、ちょうど 1 回ずつ")
    c.ok(any(b[4]["n_replay"] == 96 and b[4]["n_real"] == 32 for b in mixed), "real_mix_batches：復習 96 件のとき実データ 32 件（finetune_real.py と同じ割合）")
    random.seed(0)
    replay = osk.budget_batches(iter(src), cost=int(osk.ENC_COST * 0.75), max_batch=96, pool_items=1024, raw=True)
    first = next(osk.real_mix_batches(replay, real, np.random.default_rng(0), 0.25, max_frames=1))
    c.ok(first[4]["n_real"] == 0 and first[4]["n_real_drawn"] >= 1 and "real" not in first[4]["kinds"], "real_mix_batches：上限を超えた実データは除く（引いた数は記録に残る）")
    r2 = np.random.default_rng(9)
    want = [real[int(i)] for i in r2.integers(len(real), size=mixed[0][4]["n_real_drawn"])]
    f0 = featurize(E.augment(want[0]["traj"], r2))
    random.seed(0)
    replay = osk.budget_batches(iter(src), cost=int(osk.ENC_COST * 0.75), max_batch=96, pool_items=1024, raw=True)
    b0 = next(osk.real_mix_batches(replay, real, np.random.default_rng(9), 0.25))
    c.ok(torch.equal(b0[0][0, : len(f0)], torch.as_tensor(f0)) and int(b0[1][0]) == len(f0) and b0[2][: len(want[0]["target"])].tolist() == [SYMBOLS.index(ch) + 1 for ch in want[0]["target"]],
         "real_mix_batches：実データは復習の例の前に入り、引き方と揺らし方が finetune_real.py と同じ式（rng.integers → augment → featurize）")
    c.raises(ValueError, lambda: next(osk.real_mix_batches(iter([]), [], np.random.default_rng(0))), "real_mix_batches：実データが空なら ValueError")

    # 一体型：batches_from(strip_meta(…), 8) を log_lengths で包んだ 20 バッチ
    d = out / "t6"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "lengths.jsonl"
    path.unlink(missing_ok=True)

    def stream():
        return iter(osk.MixedFormSamples(seed=41, forms=osk.DEFAULT_FORMS, max_stroke_frames=1024, max_sent_frames=1024))

    stats = osk.new_stats()
    random.seed(0)
    gen = osk.log_lengths(batches_from(osk.strip_meta(stream(), stats), 8), stats, path, 3, 1024)
    got = [next(gen) for _ in range(20)]
    snap = osk.stats_snapshot(stats)
    gen.close()
    random.seed(0)
    ref = list(itertools.islice(batches_from(osk.strip_meta(stream(), {}), 8), 20))
    c.ok(all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2] and a[3] == b[3] for a, b in zip(got, ref)),
         "log_lengths は、バッチの中身を変えない（包まないときと同じ 20 バッチ）")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    c.eq(len(rows), 20, "JSONL が 20 行")
    need = {"i", "t", "wait_s", "since_prev_s", "n_sent", "n_strokes", "max_stroke", "max_sent", "T", "max_ctx", "emitted", "skipped", "mps_mem"}
    c.ok(all(need <= set(r) for r in rows), f"JSONL に必要な項目がある（足りない: {sorted(need - set(rows[0]))}）")
    bad = 0
    for r, (x, lens, counts, targets) in zip(rows, got):
        ls, a, ctx, tot = [int(v) for v in lens], 0, [], []
        for cnt, tgt in zip(counts, targets):
            fl = ls[a:a + cnt]
            a += cnt
            tot.append(sum(fl))
            ctx.append(sum(((n - 1) // 2 + 1 + 1) // 2 for n in fl) + cnt - 1 + 3 + len(tgt))
        bad += (r["n_sent"], r["n_strokes"], r["max_stroke"], r["max_sent"], r["T"], r["max_ctx"]) != (len(counts), len(ls), max(ls), max(tot), int(x.shape[1]), max(ctx))
    c.eq(bad, 0, "JSONL の文の数・本数・最長の 1 本・1 文の合計の最大・詰めたあとの長さ・文脈の長さの最大が、バッチから数え直した値と同じ")
    c.ok(max(r["max_ctx"] for r in rows) <= 1024 and all(r["n_sent"] == 8 for r in rows), f"文脈の長さの最大 {max(r['max_ctx'] for r in rows)} ≤ 1,024。1 回 8 文")
    c.ok([r["i"] for r in rows] == list(range(1, 21)) and rows[0]["since_prev_s"] is None and all(r["since_prev_s"] is not None and r["wait_s"] >= 0 for r in rows[1:])
         and all(r["mps_mem"] is None for r in rows), "番号・時間の項目（MPS を使っていないので、メモリは null）")
    c.ok(sum(rows[-1]["emitted"].values()) >= 160 and set(rows[-1]["emitted"]) <= {"word", "chunk", "one", "lift1", "lift2"}, "形ごとの出した数（ここまでの合計）が入っている")
    c.eq((snap["os_max_stroke"], snap["os_max_ctx"], snap["os_batches"]), (max(r["max_stroke"] for r in rows), max(r["max_ctx"] for r in rows), 20),
         "stats_snapshot：この間の最長の 1 本・最長の文脈・バッチの数")
    c.eq(snap["os_emitted"], rows[-1]["emitted"], "stats_snapshot：形ごとの出した数")
    snap2 = osk.stats_snapshot(stats)
    c.ok(snap2["os_max_stroke"] == 0 and snap2["os_max_ctx"] == 0 and snap2["os_emitted"] == snap["os_emitted"] and stats["max_stroke_all"] == snap["os_max_stroke"],
         "stats_snapshot：区間の最大は 0 に戻り、合計は残る")
    line = osk.stats_line(snap)
    c.ok(isinstance(line, str) and "one" in line and str(snap["os_max_stroke"]) in line and "step" not in snap, f"stats_line（{line}）")
    c.ok(isinstance(json.dumps({"step": 1, **snap}), str), "stats_snapshot の控えは、そのまま JSON に書ける")
    stats = {}
    gen = osk.log_lengths(batches_from(osk.strip_meta(stream(), stats), 8), stats, d / "lengths_small.jsonl", 3, 60)
    c.raises(AssertionError, lambda: [next(gen) for _ in range(20)], "文脈の長さが上限を超えたバッチは、計算に渡す前に AssertionError")
    c.eq(osk.out_dir_of(argparse.Namespace(out_dir=""), HERE), HERE / "results", "out_dir_of：--out_dir が空なら results/")
    c.eq(osk.out_dir_of(argparse.Namespace(out_dir=str(d)), HERE), d, "out_dir_of：--out_dir があればそれ")
    c.eq(osk.out_dir_of(argparse.Namespace(), HERE), HERE / "results", "out_dir_of：引数に out_dir がなくても動く")

    # 長いなぞりの開発用データ
    items = osk.long_dev_items(n_sent=12)
    full_first = osk.long_dev_items(n_sent=6)
    c.ok(len(items) == 48 and [it["kind"] for it in items[:4]] == list(osk.DEV_KINDS) and [it["sid"] for it in items[::4]] == osk.parse_idx("mon")[:12],
         "long_dev_items：監視用の文の前から、文ごとに 4 種類")
    c.ok(all(np.array_equal(a["traj"], b["traj"]) and a["keys"] == b["keys"] for a, b in zip(items, full_first)), "long_dev_items：文の数を小さくすると、前から同じ項目")
    c.ok(all(it["frames"] == len(featurize(it["traj"])) and set(it) == {"keys", "traj", "kind", "frames", "sid", "sp"} for it in items), "long_dev_items の項目")
    test = corpus("test").sents
    c.ok(all(it["keys"] == osk.sentence_keys(test[it["sid"]], it["sp"]) for it in items if it["kind"] == "whole")
         and all(it["keys"] in [ch[it["sp"]] for ch in test[it["sid"]]["chunks"]] for it in items if it["kind"] == "chunk"), "long_dev_items：whole は文全体の綴り、chunk は文節 1 つ")
    c.ok(not set(osk.parse_idx("mon")) & set(osk.parse_idx("m1+m2")), "監視用の文は、測る文（m1・m2）と重ならない")
    c.eq(osk._edit("kitte", "kite"), 1, "編集の数（kitte → kite）")
    c.eq((osk._edit("", "abc"), osk._edit("abc", "abc"), osk._edit("abcd", "badc")), (3, 0, 3), "編集の数")

    def slow_edit(a: str, b: str, memo: dict) -> int:                   # 定義どおりの、遅い数え方
        if not a or not b:
            return len(a) + len(b)
        if (a, b) not in memo:
            memo[a, b] = min(slow_edit(a[1:], b, memo) + 1, slow_edit(a, b[1:], memo) + 1, slow_edit(a[1:], b[1:], memo) + (a[0] != b[0]))
        return memo[a, b]

    r = np.random.default_rng(3)
    words = ["".join("abn"[int(v)] for v in r.integers(3, size=int(r.integers(0, 9)))) for _ in range(120)]
    c.eq(sum(osk._edit(a, b) != slow_edit(a, b, {}) for a, b in zip(words[::2], words[1::2])), 0, "編集の数が、定義どおりの数え方と同じ（60 組）")
    c.eq([osk._len_band(n) for n in (1, 256, 257, 512, 513, 768, 769, 1024, 1025, 3000)],
         ["<=256", "<=256", "257-512", "257-512", "513-768", "513-768", "769-1024", "769-1024", ">1024", ">1024"], "長さの帯")


# ---------------------------------------------------------------- T7 評価の軌跡と文の分け方

def t7(c: Check, out: Path) -> None:
    from swipe_llm import synth_sentence
    test = corpus("test").sents

    # (a) 5 組が重ならず、合わせて 800
    parts = {k: osk.parse_idx(k) for k in osk.SPLITS}
    allidx = [i for v in parts.values() for i in v]
    c.ok(len(allidx) == len(set(allidx)) == 800 == len(test) and set(allidx) == set(range(800)), "(a) SPLITS の 5 組が重ならず、合わせて 800")
    c.eq({k: len(v) for k, v in parts.items()}, {"m1": 200, "m2": 200, "alpha": 100, "mon": 200, "spare": 100}, "(a) 組ごとの文の数")
    c.eq(osk.parse_idx("0:3,10:12"), [0, 1, 2, 10, 11], "parse_idx の範囲")
    c.eq(osk.parse_idx("m1+m2"), list(range(200)) + list(range(400, 600)), "parse_idx の m1+m2")
    c.eq(osk.parse_idx("mon")[:2] + osk.parse_idx("mon")[-2:], [200, 201, 698, 699], "parse_idx の mon")
    c.eq(osk.parse_idx("7"), [7], "parse_idx の 1 文")
    for bad in ("0:200,100:300", "m1+0:10", "abc", "5:5", ""):
        c.raises(ValueError, lambda bad=bad: osk.parse_idx(bad), f"parse_idx({bad!r}) は ValueError")

    # (b) chunk の先頭 30 文と末尾 5 文が、eval_decode.py と同じ手順の軌跡と同じ
    rng = np.random.default_rng(99)
    ref = [synth_sentence(s, rng, dwell=DwellConfig()) for s in test]               # eval_decode.py 81〜85 行目と同じ
    idxs = list(range(30)) + list(range(795, 800))
    conds = ["chunk", "one", "lift1", "lift2", "lift1r", "cut1", "onep"]
    items = osk.make_eval_items(idxs, conds, keep_traj=True)
    c.eq(list(items), conds, "条件ごとの項目")
    ok = 0
    for it in items["chunk"]:
        s, i = test[it["idx"]], it["idx"]
        ok += (same_trajs(it["trajs"], ref[i]) and all(np.array_equal(f, featurize(t)) for f, t in zip(it["feats"], ref[i]))
               and it["gold_r"] == jaconv.hira2kata("".join(k["reading"] for k in s["chunks"])) and it["gold_s"] == s["surface"])
    c.eq(ok, 35, "(b) chunk の先頭 30 文と末尾 5 文が、eval_decode.py と同じ軌跡・同じ正解")

    # 項目の中身（外さない、印、数は Python の数）
    need = {"idx", "cond", "feats", "gold_r", "gold_s", "sp", "meta", "info", "frames", "max_frames", "over_cap", "ctx_over", "fp", "trajs"}
    bad = 0
    for cond in conds:
        c.eq([it["idx"] for it in items[cond]], idxs, f"{cond}: 文を外さず、渡した順に出る")
        for it in items[cond]:
            fr = [len(f) for f in it["feats"]]
            bad += (set(it) != need or it["frames"] != fr or it["max_frames"] != max(fr) or it["fp"] != osk.fingerprint(it["feats"])
                    or it["over_cap"] != (max(fr) > 1024 or sum(fr) > 1024) or it["ctx_over"] != (osk.context_len(fr, 80, 3) > 1024)
                    or it["info"] != osk.sentence_info(test[it["idx"]], it["sp"]) or it["cond"] != cond
                    or len(it["feats"]) != (len(test[it["idx"]]["chunks"]) if cond == "chunk" else it["meta"]["n_lift"] + 1)
                    or any(f.dtype != np.float32 or f.shape[1] != 32 for f in it["feats"]))
            json.dumps({k: v for k, v in it.items() if k not in ("feats", "trajs")}, ensure_ascii=False)     # 記録に書ける型か
    c.eq(bad, 0, "項目の中身（フレーム数・最長の 1 本・印・指紋・文の情報・なぞりの本数）が合わない項目")
    c.eq(sum(it["ctx_over"] for cond in conds for it in items[cond]), 0, "合成では、文脈の上限を超える項目はない")
    c.note("1 本か合計が 1,024 フレームを超える項目（外さない。印だけ）: " + "、".join(f"{cond} {sum(it['over_cap'] for it in items[cond])}" for cond in conds))

    # (c) 文を絞っても、条件を減らしても、残りの項目の指紋が変わらない
    fp = {(cond, it["idx"]): it["fp"] for cond in conds for it in items[cond]}
    few = osk.make_eval_items([797, 3, 17], ["lift1", "one"])
    c.ok(all(it["fp"] == fp[(cond, it["idx"])] for cond in few for it in few[cond]) and [it["idx"] for it in few["one"]] == [797, 3, 17],
         "(c) 3 文に絞り、条件を one・lift1 だけにしても、指紋が同じ")
    few2 = osk.make_eval_items([3, 17, 797], ["onep", "cut1", "lift1r", "lift2", "chunk"])
    c.ok(all(it["fp"] == fp[(cond, it["idx"])] for cond in few2 for it in few2[cond]), "(c) 条件の組と順番を変えても、指紋が同じ")
    other = osk.make_eval_items([3, 17, 797], ["chunk", "one", "lift1"], seed=osk.EVAL_SEED + 1)
    c.ok(all(it["fp"] == fp[("chunk", it["idx"])] for it in other["chunk"]) and all(it["fp"] != fp[(cond, it["idx"])] for cond in ("one", "lift1") for it in other[cond]),
         "種を変えると one・lift1 の軌跡は変わり、chunk は変わらない")

    # (d) one・lift1 の sp が、同じ文の chunk と同じ（ほかの条件も）
    sp = {it["idx"]: it["sp"] for it in items["chunk"]}
    c.ok(all(it["sp"] == sp[it["idx"]] == it["meta"]["sp"] for cond in conds for it in items[cond]), "(d) どの条件も、綴りの方式が同じ文の chunk と同じ")
    c.ok(len(set(sp.values())) == 2, "綴りの方式は、文によってヘボン式と訓令式の両方が出る")
    for a, b, o in zip(items["lift1"], items["lift1r"], items["one"]):
        whole = osk.sentence_keys(test[a["idx"]], a["sp"])
        if not (a["meta"]["cuts"] == b["meta"]["cuts"] and a["meta"]["target_keys"] == b["meta"]["target_keys"] and b["meta"]["retouch"]
                and np.array_equal(a["trajs"][0], b["trajs"][0]) and "".join(a["meta"]["target_keys"]) == whole == o["meta"]["keys"][0]):
            c.ok(False, f"lift1r は lift1 と同じ位置で切れ、1 本目は同じ軌跡（文 {a['idx']}）")
            break
    else:
        c.ok(True, "lift1r は lift1 と同じ位置で切れ、1 本目は同じ軌跡")
    # 手順どおりに作り直した軌跡と同じ（ばらつきと綴りは chunk の流れから、乱数は文ごと・条件ごと）
    rng = np.random.default_rng(99)
    styles, sps = [], []
    for s in test:
        st = random_style(rng)
        sp1 = "hepburn" if rng.random() < 0.5 else "kunrei"
        synth_sentence(s, rng, dwell=DwellConfig(), style=st, spelling=sp1)
        styles.append(st); sps.append(sp1)
    c.ok(all(sps[i] == sp[i] for i in idxs), "ばらつきと綴りを先に引く手順の綴りの方式が、項目の sp と同じ")
    bad = 0
    for cond, form, opts in (("one", "one", osk.LiftOpts()), ("lift1", "lift1", osk.LiftOpts()), ("lift2", "lift2", osk.LiftOpts()),
                             ("lift1r", "lift1", osk.LiftOpts(retouch=True))):
        for it in items[cond]:
            i = it["idx"]
            trajs, meta = osk.synth_form(test[i], np.random.default_rng([osk.EVAL_SEED, osk.COND_CODE[cond], i]), form, style=styles[i], spelling=sps[i], lift=opts)
            bad += not same_trajs(trajs, it["trajs"]) or meta != it["meta"]
    c.eq(bad, 0, "one・lift1・lift2・lift1r が、default_rng([種, 条件の番号, 文の番号]) と、その文のばらつき・綴りで作り直した軌跡と違う項目")
    c.eq((osk.EVAL_SEED, osk.COND_CODE), (20261213, {"chunk": 0, "one": 1, "lift1": 2, "lift2": 3, "lift1r": 2, "cut1": 4, "onep": 5}), "評価の種と条件の番号")

    # 固定した 20 文の指紋（評価の種 EVAL_SEED か、条件の番号 COND_CODE が変わると、ここが変わる）
    fixed = osk.make_eval_items(osk.parse_idx(FP_SENTS), list(T7_FP))
    check_fp(c, {cond: digest([it["fp"] for it in fixed[cond]]) for cond in T7_FP}, T7_FP, "評価の軌跡")
    c.raises(ValueError, lambda: osk.make_eval_items([0], ["chunk", "lift3"]), "知らない条件は ValueError")
    c.raises(ValueError, lambda: osk.make_eval_items([800], ["chunk"]), "範囲の外の文の番号は ValueError")


# ---------------------------------------------------------------- T9 試し画面の JSON

def line_through(keys: str, speed: float = 3.0, gaps: dict | None = None, upto: int | None = None) -> list[list[float]]:
    """綴りのキーの中心を、一定の速さ（キー幅/秒）で結ぶ線。1/60 秒ごとの点（試し画面と同じ丸め：座標 1e-4、時刻 1e-6）。

    gaps：{縮めたキーの番号: 秒}。そのキーの中心の点のあとに、時間のすき間（止まり）を入れる。upto：そのキーの中心で線を終える。
    """
    seq = runs(keys)[0]
    seq = seq if upto is None else seq[: upto + 1]
    pts, t = [[float(POS[seq[0]][0]), float(POS[seq[0]][1]), 0.0]], 0.0
    t += (gaps or {}).get(0, 0.0)
    for k in range(1, len(seq)):
        a, b = POS[seq[k - 1]], POS[seq[k]]
        dist = float(np.linalg.norm(b - a))
        m = max(1, int(np.ceil(dist / (speed / 60.0))))
        for q in range(1, m + 1):
            p = a + (b - a) * q / m
            t += dist / m / speed
            pts.append([round(float(p[0]), 4), round(float(p[1]), 4), round(t, 6)])
        t += (gaps or {}).get(k, 0.0)
    return pts


def pilot_session(session_id: str, rows: list[dict]) -> dict:
    """試し画面の保存の形（pilot/index.html の session と、begin・finish・decide が作る 1 本の記録）。"""
    canvas = {"layout": "qwerty-v1", "cols": 10.5, "aspect": 1.35, "cssW": 420.0, "cssH": 162.0, "keyW": 40.0, "keyH": 54.0}
    attempts, clock, count = [], 1.0, {}
    for r in rows:
        count[r["sentence_id"]] = count.get(r["sentence_id"], 0) + 1
        pts = r["points"]
        dur = pts[-1][2] if pts else 0.0
        row = {"sentence_id": r["sentence_id"], "phase": "practice" if r["length_group"] == "practice" else "trial",
               "length_group": r["length_group"], "surface": r["surface"], "reading": r["reading"], "attempt": count[r["sentence_id"]],
               "pointer_type": "touch", "points": pts, "canvas": canvas, "start_s": round(clock, 6), "end_s": round(clock + dur, 6),
               "decision_s": None if r["status"] == "pending" else round(clock + dur + (0.0 if r["reason"] not in ("", "cut", "manual") else 0.8), 6),
               "end_type": r.get("end_type", "up"), "status": r["status"], "reason": r["reason"]}
        attempts.append(row)
        clock += dur + 2.0
    return {"schema": "nazori-one-stroke-v1", "session_id": session_id, "pid": "P99", "layout": "qwerty-v1", "completed": False, "attempts": attempts}


def dup_positions(f: np.ndarray) -> int:
    """特徴量の中で、featurize が点を複製した位置の数（複製の行＝向きが 0 で、位置が前の行と同じ）。"""
    n, prev = 0, False
    for k in range(1, len(f)):
        dup = bool(np.all(f[k, 2:4] == 0) and np.array_equal(f[k, :2], f[k - 1, :2]))
        n += dup and not prev
        prev = dup
    return n


def t9(c: Check, out: Path) -> None:
    d = out / "t9"
    d.mkdir(parents=True, exist_ok=True)
    S = {"P01": ("practice", "手を洗う", "てをあらう"), "S01": ("short", "窓を開けた", "まどをあけた"),
         "M01": ("medium", "庭の花に水をやる", "にわのはなにみずをやる"), "M02": ("medium", "切手を二枚買ってきた", "きってをにまいかってきた"),
         "L01": ("long", "帰り道に駅前でパンを買った", "かえりみちにえきまえでぱんをかった"), "S02": ("short", "鳥が鳴いた", "とりがないた")}

    def row(sid, points, status, reason="", end_type="up"):
        g, surf, read = S[sid]
        return {"sentence_id": sid, "length_group": g, "surface": surf, "reading": read, "points": points, "status": status, "reason": reason, "end_type": end_type}

    def keys(sid):
        return kana_to_romaji(S[sid][2])

    m02 = runs(keys("M02"))[0]                                    # kitewonimaikatekita（縮めたキー）。重なる文字は t だけ
    c.eq((m02[2], m02[6]), ("t", "n"), "作り物の線の、止まりを入れるキー")
    cut_line = line_through(keys("M01"), upto=4)                 # niwanohana… の 5 つ目のキー（n）の上で離れた線
    rows = [
        row("P01", line_through(keys("P01")), "accepted"),                                   # 練習（数えない）
        row("S01", line_through(keys("S01")), "accepted"),                                   # 確定 1 件
        row("M01", cut_line, "retry", "cut"),                                                # 「途中で離れた」のあと確定
        row("M01", [[3.0, 1.0, 0.0]], "retry", "cut"),                                       # （集計の検査用）cut だが点が 1 つ
        row("M01", line_through(keys("M01")), "retry", "manual"),                            # ほかの理由のやり直し（cut の集計に入れない）
        row("M01", line_through(keys("M01")), "accepted"),
        row("M02", [[7.4, 1.1, 0.0]], "retry", "too_short"),                                 # 点が 1 つの too_short のあと確定
        row("M02", line_through(keys("M02"), gaps={2: 0.5, 6: 0.4}), "accepted"),            # 止まりを 2 つ入れた線（t の上と n の上）
        row("L01", [[7.5, 1.0, 0.0]], "retry", "cancel", "cancel"),                          # 点が 1 つの cancel のあと確定
        row("L01", line_through(keys("L01")), "accepted"),
        row("S02", [], "retry", "multitouch", "multitouch"),                                 # 点が 0 個のやり直しの線
        row("S02", line_through(keys("S02")), "pending"),                                    # 確定前の保存
    ]
    full = pilot_session("0123456789abcdef", rows)
    part = pilot_session("0123456789abcdef", rows[:6])
    (d / "full.json").write_text(json.dumps(full, ensure_ascii=False), encoding="utf-8")
    (d / "part.json").write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")

    items = osk.load_pilot([d / "part.json", d / "full.json"])
    by = {it["id"]: it for it in items}
    c.eq([it["id"] for it in items], ["S01", "M01", "M02", "L01", "S02"], "練習を除いた文ごとの項目（同じ session_id は attempts の多い方）")
    c.eq([it["id"] for it in osk.load_pilot([d / "full.json", d / "part.json"])], ["S01", "M01", "M02", "L01", "S02"], "ファイルの順を変えても同じ")
    c.eq([it["id"] for it in osk.load_pilot(d / "part.json")], ["S01", "M01"], "ファイル 1 つ（場所を 1 つだけ渡す）")
    other = pilot_session("fedcba9876543210", rows[:2])
    (d / "other.json").write_text(json.dumps(other, ensure_ascii=False), encoding="utf-8")
    c.eq([(it["session_id"][:4], it["id"]) for it in osk.load_pilot([d / "other.json", d / "part.json", d / "full.json"])],
         [("fedc", "S01")] + [("0123", k) for k in ("S01", "M01", "M02", "L01", "S02")], "別の session_id の記録は、別の項目として読む")
    c.eq({k: (len(v["strokes"]), v["first_try"], v["n_attempts"], len(v["retries"]), v["n_pending"]) for k, v in by.items()},
         {"S01": (1, True, 1, 0, 0), "M01": (1, False, 4, 3, 0), "M02": (1, False, 2, 1, 0), "L01": (1, False, 2, 1, 0), "S02": (0, False, 2, 1, 1)},
         "strokes の数・first_try・n_attempts・retries の数・n_pending")
    c.eq((by["M01"]["band"], by["M01"]["reading"], by["M01"]["surface"], by["M01"]["session_id"], by["M01"]["file"]),
         ("medium", S["M01"][2], S["M01"][1], "0123456789abcdef", "full.json"), "band・reading・surface・session_id・file")
    c.ok(all(np.array_equal(v["strokes"][0], np.asarray(rows[k]["points"], dtype=float)) for v, k in ((by["S01"], 1), (by["M02"], 7))), "strokes の点は、保存された points そのまま")
    c.eq([(r["reason"], r["end_type"], r["attempt"], r["n_points"], r["points"].shape) for r in by["M01"]["retries"]],
         [("cut", "up", 1, len(cut_line), (len(cut_line), 3)), ("cut", "up", 2, 1, (1, 3)), ("manual", "up", 3, len(rows[4]["points"]), (len(rows[4]["points"]), 3))],
         "やり直した線の記録")
    c.eq([(r["reason"], r["end_type"], r["n_points"], r["points"].shape) for k in ("M02", "L01", "S02") for r in by[k]["retries"]],
         [("too_short", "up", 1, (1, 3)), ("cancel", "cancel", 1, (1, 3)), ("multitouch", "multitouch", 0, (0, 3))],
         "点が 0〜1 個のやり直しの線も、落とさずに残る")

    # 形式の違い・確定した線の誤りは ValueError
    def write(name, session):
        (d / name).write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")
        return d / name

    def changed(fn):
        s = json.loads(json.dumps(full))
        fn(s)
        return s

    acc = next(k for k, r in enumerate(full["attempts"]) if r["sentence_id"] == "S01")
    cases = {
        "schema が違う": changed(lambda s: s.update(schema="nazori-one-stroke-v9")),
        "layout が違う": changed(lambda s: s.update(layout="qwerty-v2")),
        "確定した線の時刻が増えない": changed(lambda s: s["attempts"][acc]["points"].__setitem__(5, s["attempts"][acc]["points"][4])),
        "確定した線の点が 1 つ": changed(lambda s: s["attempts"][acc].update(points=s["attempts"][acc]["points"][:1])),
        "確定した線に有限でない値": changed(lambda s: s["attempts"][acc]["points"][3].__setitem__(0, float("nan"))),
        "項目（status）がない": changed(lambda s: s["attempts"][acc].pop("status")),
        "知らない status": changed(lambda s: s["attempts"][acc].update(status="done")),
    }
    for k, (name, session) in enumerate(cases.items()):
        path = write(f"bad{k}.json", session)
        c.raises(ValueError, lambda path=path: osk.load_pilot([path]), f"{name} → ValueError")
    try:
        osk.load_pilot([write("bad_msg.json", cases["確定した線の点が 1 つ"])])
    except ValueError as e:
        c.ok("bad_msg.json" in str(e) and "S01" in str(e), f"誤りの知らせに、ファイルと文の名前がある（{e}）")
    c.raises(ValueError, lambda: osk.load_pilot([d]), "フォルダを渡すと ValueError（探して読まない）")
    retry_bad = changed(lambda s: s["attempts"][2]["points"].__setitem__(5, s["attempts"][2]["points"][4]))       # やり直しの線の時刻が増えない
    c.eq(len(osk.load_pilot([write("retry_bad.json", retry_bad)])), 5, "やり直しの線には点の検査を掛けない（時刻が増えなくても読める）")

    # 続けてなぞる収集（v2、iPhone の配置。2026-12-15）：1 文に線が何本あってもよい。消した線・やり直した入力・タップ・中断・ファイルの選び方・座標の直し方
    c.ok(all(np.allclose(osk.iphone_to_v1([[x - (0.5 if abs(y - 1) < 1e-9 else 0.0), y]])[0], (x, y)) for x, y in osk.KEY_XY.astype(float)),
         "iphone_to_v1：iPhone の配置のキーの中心（27 キー全部）が、学習の配置の中心にぴったり移る")
    z = osk.iphone_to_v1([[3.0, 1.5, 0.2], [3.0, 0.0, 0.3], [3.0, 2.0, 0.4], [3.0, -0.7, 0.5]])
    c.eq(z.round(6).tolist(), [[3.25, 1.5, 0.2], [3.0, 0.0, 0.3], [3.0, 2.0, 0.4], [3.0, -0.7, 0.5]], "iphone_to_v1：段の間は直線で、上下の外は動かさず、時刻は変えない")

    def vrow(sid, pts, status, entry, piece, attempt, reason="", end_type="up", **kw):
        return {**row(sid, pts, status, reason, end_type), "phase": "practice" if sid == "P01" else "trial", "attempt": attempt, "entry": entry, "piece": piece, **kw}
    a0, a1, tap = [[3.0, 1.0, 0.0], [3.2, 1.0, 0.05]], [[4.0, 0.0, 0.0], [4.2, 0.0, 0.05]], [[5.0, 2.0, 0.0]]
    vrows = [vrow("P01", a0, "accepted", 1, 1, 1),
             vrow("S01", a0, "undone", 1, 1, 1, "undo"), vrow("S01", a1, "accepted", 1, 1, 2), vrow("S01", tap, "accepted", 1, 2, 3),         # 1 本目を消し、最後はタップ（1 点）
             vrow("M01", a0, "retry", 1, 1, 1, "restart"), vrow("M01", a0, "accepted", 2, 1, 2), vrow("M01", a1, "accepted", 2, 2, 3, end_type="resize"),  # 最初からやり直し、最後は中断
             vrow("M02", a0, "piece", 1, 1, 1)]                                                                                                 # まだ決めていない
    v2 = {"schema": osk.PILOT_SCHEMA_V2, "session_id": "00112233445566aa", "pid": "P99", "layout": osk.PILOT_LAYOUT_IPHONE, "completed": False, "rev": 9, "attempts": vrows}
    vi = {it["id"]: it for it in osk.load_pilot([write("v2.json", v2)])}
    c.eq({k: (len(v["strokes"]), v["first_try"], v["n_attempts"], len(v["retries"]), len(v["undone"]), v["n_pending"], v["converted"]) for k, v in vi.items()},
         {"S01": (2, True, 3, 0, 1, 0, True), "M01": (2, False, 3, 1, 0, 0, True), "M02": (0, False, 1, 0, 0, 1, True)},
         "v2：線の数・やり直し・消した線・未確定の数（練習は除く）")
    c.ok(np.allclose(vi["S01"]["strokes"][0], a1) and np.allclose(vi["S01"]["strokes"][1], tap), "v2：1 段目・3 段目の点はそのまま、線はなぞった順")
    c.ok(np.allclose(vi["M01"]["strokes"][0][:, 0], [3.5, 3.7]), "v2：2 段目の点は、学習の配置に直して右へ 0.5")
    older = json.loads(json.dumps(v2))
    older["rev"], older["attempts"][3]["status"] = 8, "piece"                                                                                     # 線の数は同じで、最後の確定だけが前
    c.eq([len(osk.load_pilot([write("v2_old.json", older), d / "v2.json"])[0]["strokes"]), len(osk.load_pilot([d / "v2.json", d / "v2_old.json"])[0]["strokes"])],
         [2, 2], "v2：線の数が同じ 2 つのファイルは、rev の大きい方を使う（渡す順によらない）")
    mixed = json.loads(json.dumps(v2))
    mixed["attempts"][6]["entry"] = 1                                                                                                              # 確定した線が 2 つの入力にまたがる
    c.raises(ValueError, lambda: osk.load_pilot([write("v2_mixed.json", mixed)]), "v2：確定した線が 2 つの入力にまたがると ValueError")
    c.raises(ValueError, lambda: osk.load_pilot([write("v1_iphone.json", changed(lambda s: s.update(layout=osk.PILOT_LAYOUT_IPHONE)))]), "v1 の記録で iPhone の配置は ValueError")

    # pilot_cut_stats：cut で 2 点以上の線だけ
    cuts = osk.pilot_cut_stats(items)
    c.eq([(x["id"], x["attempt"], x["n_points"]) for x in cuts], [("M01", 1, len(cut_line))], "pilot_cut_stats は、cut で 2 点以上の線だけを使う")
    x = cuts[0]
    seq = runs(keys("M01"))[0]
    ideal = sum(float(np.linalg.norm(POS[b] - POS[a])) for a, b in zip(seq[:-1], seq[1:]))
    part_len = sum(float(np.linalg.norm(POS[b] - POS[a])) for a, b in zip(seq[:4], seq[1:5]))
    c.ok(x["end_key"] == seq[4] and x["end_dist"] < 1e-3, f"終点に最も近いキー {x['end_key']}（距離 {x['end_dist']:.4f}）")
    c.ok(abs(x["ideal_path"] - ideal) < 1e-9 and abs(x["path"] - part_len) < 1e-2 and abs(x["path_ratio"] - part_len / ideal) < 1e-3,
         f"なぞった道のり {x['path']:.2f} ÷ 綴りの折れ線 {x['ideal_path']:.2f} = {x['path_ratio']:.3f}")
    c.ok(abs(x["speed_ratio"] - 1.0) < 0.05, f"終点の速さ ÷ 速さの中央値 {x['speed_ratio']:.3f}（一定の速さの線なので 1）")

    # pilot_pause_stats：止まりを 2 つ入れた線（t の上＝綴りで重なる文字、n の上＝それ以外）
    stats = {x["id"]: x for x in osk.pilot_pause_stats(items)}
    c.eq(sorted(stats), ["L01", "M01", "M02", "S01"], "pilot_pause_stats は、確定した線ごと")
    x = stats["M02"]
    c.eq((x["n_pauses"], x["n_near_double"], x["n_other"]), (2, 1, 1), "止まりの数と near_double の数")
    c.eq([(p["near_key"], p["near_double"]) for p in x["pauses"]], [("t", True), ("n", False)], "止まりごとの最も近いキー")
    c.ok(all(p["near_dist"] < 0.06 for p in x["pauses"]) and abs(x["pauses"][0]["dur"] - 0.5) < 0.1 and abs(x["pauses"][1]["dur"] - 0.4) < 0.1,
         "止まった場所はキーの中心の近く。長さは入れた止まり＋その区間を動く時間")
    c.eq([stats[k]["n_pauses"] for k in ("S01", "M01", "L01")], [0, 0, 0], "止まりを入れていない線では 0")
    bad = sum(stats[it["id"]]["n_pauses"] != dup_positions(featurize(it["strokes"][0])) for it in items if it["strokes"])
    c.eq(bad, 0, "止まりの数が、同じ線の featurize が点を複製した位置の数と違う線")
    # 合成の線でも同じ数になる（終点での滞在や、重なる文字の止まりを含む）
    test = corpus("test").sents
    bad = n = total = 0
    for i in osk.parse_idx(FP_SENTS):
        for form in ("chunk", "one"):
            for tr in osk.synth_form(test[i], np.random.default_rng([9, i]), form)[0]:
                ps = osk.stroke_pauses(tr)
                n += 1; total += len(ps)
                bad += len(ps) != dup_positions(featurize(tr))
    c.eq(bad, 0, f"合成の線 {n} 本（止まり {total} 個）でも、止まりの数 ＝ featurize が点を複製した位置の数")


# ---------------------------------------------------------------- T10 CTCGuide と入力の形

def t10(c: Check, out: Path) -> None:
    from decode import SYM_ID, CTCGuide
    V = len(SYMBOLS) + 1

    def ideal(keys, p=0.9, blanks=2):
        """綴りどおりの対数確率：文字ごとに 1 フレーム（確率 p）、前後に blank のフレーム（checks/guide_forms_check.py と同じ作り方）。"""
        def row(k):
            r = np.full(V, (1 - p) / (V - 1)); r[k] = p
            return np.log(r)
        rows = [row(0)] * blanks
        for ch in keys:
            rows.append(row(SYM_ID[ch])); rows += [row(0)] * blanks
        return np.stack(rows)

    def score(pieces, kata):
        return CTCGuide([ideal(p) for p in pieces]).score(kata, True)

    def mk(*readings):
        return {"chunks": [{"reading": r, "hepburn": kana_to_romaji(r), "kunrei": kana_to_romaji(r, "kunrei")} for r in readings]}

    s1 = mk("あすは", "あめかしら")
    whole, b = osk.sentence_keys(s1, "hepburn"), osk.chunk_bounds(s1, "hepburn")[0]
    kata = jaconv.hira2kata(osk.sentence_reading(s1))
    c.eq((whole, b), ("asuhaamekashira", 5), "例 1 の綴りと境目")
    one = score([whole], kata)
    c.ok(np.isfinite(one) and one > -20.0, f"なぞり 1 本でも動く（正解の読みの点数 {one:.2f}。直せない読みなら -1000）")
    for label, cut in (("境目で切る（asuha|amekashira）", b), ("ほかの位置（asuhaame|kashira）", 8)):
        v = score([whole[:cut], whole[cut:]], kata)
        c.ok(abs(v - one) <= 1.0, f"離れた形・{label}: {v:.2f}（一筆 {one:.2f} との差 1.0 以内）")
    wrong = score([whole], "アスハメカシラ")
    c.ok(one - wrong >= 4.0, f"境目の母音を 1 つ落とした読みは 4 以上下がる（{wrong:.2f}、差 {one - wrong:.2f}）")

    s2 = mk("きってを", "かった")
    w2, k2 = osk.sentence_keys(s2, "hepburn"), jaconv.hira2kata(osk.sentence_reading(s2))
    one2 = score([w2], k2)
    v = score([w2[:3], w2[3:]], k2)
    c.eq((w2[:3], w2[3:]), ("kit", "tewokatta"), "例 2 の切れ端")
    c.ok(abs(v - one2) <= 1.0, f"離れた形・同じキーの連続の中（kit|tewokatta）: {v:.2f}（一筆 {one2:.2f} との差 1.0 以内）")
    c.ok(v - score([w2[:3], w2[3:]], "キテヲカッタ") >= 4.0, "同じ形で、促音を落とした読み（キテヲカッタ）は 4 以上下がる")

    # synth_form が実際に作る切れ端（切る位置は choose_cuts）でも、一筆との差 1.0 以内
    test = corpus("test").sents
    worst = n = 0
    for i in osk.parse_idx(FP_SENTS):
        s = test[i]
        kata = jaconv.hira2kata(osk.sentence_reading(s))
        for sp in osk.SPELLINGS:
            base = score([osk.sentence_keys(s, sp)], kata)
            for form in ("lift1", "lift2"):
                cuts = osk.choose_cuts(osk.sentence_keys(s, sp), osk.N_LIFT[form], np.random.default_rng([10, i]), osk.chunk_bounds(s, sp))
                w = osk.sentence_keys(s, sp)
                pieces = [w[x:y] for x, y in zip([0] + cuts, cuts + [len(w)])]
                worst = max(worst, abs(score(pieces, kata) - base)); n += 1
    c.ok(worst <= 1.0, f"監視用の 20 文 × 2 方式 × 1・2 か所（{n} 例）で、離れた形と一筆の点数の差の最大 {worst:.2f}（1.0 以内）")

    # 置き直し（前の切れ端の最後のキーから始める）は、値を表示するだけ
    r1 = score([whole[:b], whole[b - 1:]], jaconv.hira2kata(osk.sentence_reading(s1)))
    r2 = score([whole[:3], whole[2:]], jaconv.hira2kata(osk.sentence_reading(s1)))
    c.note(f"（表示だけ）置き直しの点数: 一筆 {one:.2f} → 重なる所（asuha|aamekashira）{r1:.2f}、重ならない所（asu|uhaamekashira）{r2:.2f}")


# ---------------------------------------------------------------- T11 評価だけの加工（cut1・onep）

def grid_rows(f: np.ndarray) -> list[int]:
    """特徴量の中の、複製でない行（道のり 0.25 キーごとの点）の番号。"""
    return [0] + [k for k in range(1, len(f)) if not (np.all(f[k, 2:4] == 0) and np.array_equal(f[k, :2], f[k - 1, :2]))]


def path_of(traj: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))])


def dedup_xy(traj: np.ndarray) -> np.ndarray:
    xy = traj[:, :2]
    keep = np.concatenate([[True], np.any(xy[1:] != xy[:-1], axis=1)])
    return xy[keep]


def join_cut(parts: list[np.ndarray]) -> np.ndarray:
    """cut_traj の 2 本をつなぐ（2 本目の頭の 1 点を除き、時刻を戻す）。"""
    if len(parts) == 1:
        return parts[0]
    second = parts[1][1:].copy()
    second[:, 2] += parts[0][-1, 2]
    return np.concatenate([parts[0], second])


def remove_pauses(out_traj: np.ndarray, rec: dict, n: int) -> np.ndarray:
    """add_pauses が足した点を除き、時刻を戻す（n はもとの点の数）。"""
    dups = {}
    for p in rec["pauses"]:
        dups.setdefault(p["index"], []).append(p["n_dup"])
    rows, k, shift = [], 0, 0
    for j in range(n):
        rows.append([out_traj[k, 0], out_traj[k, 1], out_traj[k, 2] - shift / 60.0])
        k += 1 + sum(dups.get(j, []))
        shift += sum(dups.get(j, []))
    if k != len(out_traj):
        raise ValueError(f"止まりの記録と点の数が合わない: {k} / {len(out_traj)}")
    return np.asarray(rows)


def same_traj_time(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a[:, :2], b[:, :2]) and bool(np.all(np.abs(a[:, 2] - b[:, 2]) <= 1e-9))


def t11(c: Check, out: Path) -> None:
    idxs = osk.parse_idx(FP_SENTS)
    items = osk.make_eval_items(idxs, ["one", "cut1", "onep"], keep_traj=True)
    ones = {it["idx"]: it["trajs"][0] for it in items["one"]}

    # (a) cut_traj
    bad_join = bad_path = bad_same = bad_meta = n_cut = 0
    pos_a, pos_b = [], []
    for i in idxs:
        tr = ones[i]
        parts, rec = osk.cut_traj(tr, np.random.default_rng([11, i]))
        parts2, rec2 = osk.cut_traj(tr, np.random.default_rng([11, i]))
        _, rec3 = osk.cut_traj(tr, np.random.default_rng([12, i]))
        pos_a.append(rec["cut_index"]); pos_b.append(rec3["cut_index"])
        bad_same += rec != rec2 or not same_trajs(parts, parts2)
        n_cut += rec["n_lift"]
        if rec["n_lift"]:
            bad_join += not (len(parts) == 2 and same_traj_time(join_cut(parts), tr) and parts[1][0, 2] == 0.0 and np.array_equal(parts[0][-1, :2], parts[1][0, :2]))
            bad_path += path_of(parts[0])[-1] < 1.0 or path_of(parts[1])[-1] < 1.0
            cum = path_of(tr)
            frac = cum[rec["cut_index"]] / cum[-1]
            bad_meta += not (abs(rec["cut_frac"] - frac) < 1e-12 and rec["drawn_frac"] <= frac + 1e-12 and cum[rec["cut_index"] - 1] / cum[-1] <= rec["drawn_frac"] + 1e-12
                             and 0.15 <= rec["drawn_frac"] <= 0.85 and rec["near_key"] in SYMBOLS and rec["near_dist"] >= 0 and rec["speed_ratio"] > 0
                             and abs(sum(rec["paths"]) - cum[-1]) < 1e-9)
        else:
            bad_join += not (len(parts) == 1 and np.array_equal(parts[0], tr))
    c.eq(n_cut, len(idxs), "(a) 20 文とも 1 か所で切れた")
    c.eq(bad_join, 0, "(a) 2 本をつないでも、もとの one の配列に戻らない文（座標は完全に同じ、時刻は 1e-9 以内）")
    c.eq(bad_path, 0, "(a) 道のりが 1.0 キーより短い切れ端のある文")
    c.eq(bad_meta, 0, "(a) 記録（切った点・道のりの割合・最も近いキー・速さの比）が合わない文")
    c.eq(bad_same, 0, "(a) 同じ種で、切る位置か軌跡が違う文")
    c.ok(pos_a != pos_b, "(a) 種を変えると、切る位置が変わる")
    parts, rec = osk.cut_traj(ones[idxs[0]], np.random.default_rng(0), osk.CutOpts(min_path=1e9))
    c.ok(rec["n_lift"] == 0 and len(parts) == 1 and np.array_equal(parts[0], ones[idxs[0]]), "(a) 切れ端が下限より短くなるときは切らない（n_lift = 0）")

    # (b) add_pauses（評価の条件 onep と同じ乱数で）
    bad_xy = bad_time = bad_frames = bad_r = bad_grid = n_p = near_ok = 0
    for i in idxs:
        tr = ones[i]
        out_tr, rec = osk.add_pauses(tr, np.random.default_rng([osk.EVAL_SEED, osk.COND_CODE["onep"], i]))
        n_p += rec["n_pauses"]
        bad_xy += not np.array_equal(dedup_xy(out_tr), dedup_xy(tr)) or not np.all(np.diff(out_tr[:, 2]) > 0)
        added = sum(p["n_dup"] for p in rec["pauses"]) / 60.0
        bad_time += not (abs((out_tr[-1, 2] - tr[-1, 2]) - added) < 1e-9 and abs(added - rec["added_s"]) < 1e-12
                         and abs(added - sum(p["dur"] for p in rec["pauses"])) <= rec["n_pauses"] * (0.5 / 60.0) + 1e-9
                         and len(out_tr) == len(tr) + sum(p["n_dup"] for p in rec["pauses"])
                         and 1 <= rec["n_pauses"] <= 3 and all(0.2 <= p["dur"] <= 0.8 and 0.1 <= p["drawn_frac"] <= 0.9 for p in rec["pauses"]))
        f0, f1 = featurize(tr), featurize(out_tr)
        g0, g1 = grid_rows(f0), grid_rows(f1)
        bad_frames += not len(f1) > len(f0)
        if len(g0) != len(g1):
            bad_grid += 1
            continue
        cum = path_of(tr)
        step = cum[-1] / (len(g0) - 1)
        for p in rec["pauses"]:
            k = min(int(cum[p["index"]] // step), len(g0) - 1)        # 止まりを入れた点を含む区間の、手前の 0.25 キーごとの点（止まりの値は「次の点までの時間」）
            bad_r += not f1[g1[k], -1] > f0[g0[k], -1]
            kn = min(int(round(cum[p["index"]] / step)), len(g0) - 1)
            near_ok += bool(f1[g1[kn], -1] > f0[g0[kn], -1])
    c.eq(bad_xy, 0, "(b) 続いて重なる座標を除いても、座標の列がもとと違う文")
    c.eq(bad_time, 0, "(b) 全体の時間の延びが、入れた止まりの長さの合計（1/60 秒の丸め以内）と違う文")
    c.eq(bad_grid, 0, "(b) 道のり 0.25 キーごとの点の数が、もとと違う文")
    c.eq(bad_frames, 0, "(b) 特徴量のフレーム数が、もとより増えていない文")
    c.eq(bad_r, 0, f"(b) 止まりを入れた位置の止まりの値（最後の次元）が、もとより大きくない止まり（{n_p} 個のうち）")
    c.note(f"（表示だけ）止まりを入れた点に「道のりで最も近い」0.25 キーごとの点で見ると、止まりの値が増えたのは {near_ok}/{n_p}"
           "（止まりの時間は、止まった点の手前の点の値に入る。次の点の方が近いときは、そこには出ない）")

    # (b') ほかの種でも：フレーム数は減らない。増えないのは、止まりが「すでに複製が上限（MAX_EXTRA 個）の点」に重なったときだけ
    bad = sat = 0
    for i in idxs:
        tr = ones[i]
        out_tr, rec = osk.add_pauses(tr, np.random.default_rng([11, i]))
        f0, f1 = featurize(tr), featurize(out_tr)
        g0 = grid_rows(f0) + [len(f0)]
        cum = path_of(tr)
        step = cum[-1] / (len(g0) - 2)
        full = all(g0[k + 1] - g0[k] - 1 == MAX_EXTRA for k in (min(int(cum[p["index"]] // step), len(g0) - 2) for p in rec["pauses"]))
        sat += len(f1) == len(f0)
        bad += len(f1) < len(f0) or (len(f1) == len(f0) and not full)
    c.eq(bad, 0, "(b') 別の種で：フレーム数が減った文、または、複製が上限でない点に止まりを入れたのに増えなかった文")
    c.note(f"（表示だけ）別の種では、止まりが複製の上限（{MAX_EXTRA} 個）の点に重なって、フレーム数が増えなかった文が {sat}/{len(idxs)}")

    # (c) 入力の配列は書き換わらない
    tr = ones[idxs[0]]
    keep = tr.copy()
    p1, _ = osk.cut_traj(tr, np.random.default_rng(1))
    p2, _ = osk.add_pauses(tr, np.random.default_rng(1))
    p1[0][0, 0] += 1.0; p2[0, 0] += 1.0
    c.ok(np.array_equal(tr, keep), "(c) cut_traj・add_pauses は入力の配列を書き換えない（返すのは写し）")

    # (d) make_eval_items の cut1・onep が、同じ文の one の軌跡から作られている
    bad_cut = bad_pause = 0
    for o, a, b in zip(items["one"], items["cut1"], items["onep"]):
        tr = o["trajs"][0]
        whole = o["meta"]["keys"]
        bad_cut += not (same_traj_time(join_cut(a["trajs"]), tr) and a["meta"]["target_keys"] is None and a["meta"]["keys"] == whole
                        and a["meta"]["n_lift"] == a["meta"]["cut"]["n_lift"] == len(a["trajs"]) - 1 and len(whole) == 1)
        bad_pause += not (len(b["trajs"]) == 1 and same_traj_time(remove_pauses(b["trajs"][0], b["meta"]["pause"], len(tr)), tr)
                          and {k: v for k, v in b["meta"].items() if k != "pause"} == o["meta"] and b["meta"]["pause"]["n_pauses"] >= 1)
    c.eq(bad_cut, 0, "(d) cut1 の 2 本をつないだ軌跡が、同じ文の one の軌跡と違う文")
    c.eq(bad_pause, 0, "(d) onep から止まりを除いた軌跡が、同じ文の one の軌跡と違う文")
    check_fp(c, {cond: digest([it["fp"] for it in items[cond]]) for cond in ("cut1", "onep")}, T11_FP, "(d) 加工")


# ---------------------------------------------------------------- T13 学習用の文との近さの印

def t13(c: Check, out: Path) -> None:
    train, test = corpus("train").sents, corpus("test").sents
    flags = osk.overlap_flags(test, train)
    c.eq(len(flags), 800, "評価用の文ごとの印")
    near = {k: sum(flags[i]["near_train"] for i in osk.parse_idx(k)) for k in ("m1", "m2", "alpha", "mon")}
    c.eq(near, {"m1": 42, "m2": 41, "alpha": 20, "mon": 39}, "near_train の数（文節 1 つだけ違う学習用の文がある）")
    c.eq((sum(f["read_in_train"] for f in flags), sum(flags[i]["read_in_train"] for i in osk.parse_idx("m1"))), (4, 1), "read_in_train の数（800 文中, m1）")
    c.ok(all(set(f) == {"read_in_train", "near_train"} and type(f["near_train"]) is bool and type(f["read_in_train"]) is bool for f in flags), "印の型")
    # 小さな作り物で、定義を確かめる
    def mk(*r):
        return {"chunks": [{"reading": x} for x in r]}
    tr = [mk("あ", "い", "う"), mk("か", "き"), mk("さし", "す")]
    te = [mk("あ", "え", "う"), mk("あ", "い", "う"), mk("あ", "い"), mk("か", "く"), mk("かき",), mk("さ", "しす"), mk("あ", "え", "お")]
    got = [(f["read_in_train"], f["near_train"]) for f in osk.overlap_flags(te, tr)]
    c.eq(got, [(False, True), (True, True), (False, False), (False, False), (True, False), (True, False), (False, False)],
         "作り物：文節 1 つ違い（3 文節以上だけ）と、読みが同じ文")


# ---------------------------------------------------------------- M1 読み取り部の数ステップ（--with_model）

def run_script(script: str, args: list, timeout: int = 3600) -> subprocess.CompletedProcess:
    """llm/ のスクリプトを、別のプロセスで動かす（-B と PYTHONDONTWRITEBYTECODE で、__pycache__ を増やさない。保存済みのモデルだけを使う）。"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return subprocess.run([sys.executable, "-B", str(HERE / script), *[str(a) for a in args]], cwd=str(HERE), env=env,
                          capture_output=True, text=True, timeout=timeout)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def m1(c: Check, out: Path) -> None:
    import torch
    from encoder import load_encoder
    d = out / "m1"
    if d.exists():
        shutil.rmtree(d)                                               # 前の検査の出力（同じ名前があると、学習は止まる）
    init = HERE / "results" / "enc_en_mix.pt"
    traces = HERE.parent / "webapp" / "data" / "traces"
    res_before, tr_before = runlog.snapshot_dir(HERE / "results"), runlog.snapshot_dir(traces, with_hash=True)
    base = ["--init", init, "--steps", 3, "--eval_every", 3, "--max_batch", 16, "--pool_items", 64, "--dev_n", 50, "--long_dev_n", 8,
            "--workers", 0, "--device", "cpu", "--out_dir", d]
    math_ok = lambda v: isinstance(v, float) and np.isfinite(v)        # noqa: E731

    # (a) 3 ステップ
    r = run_script("train_encoder_os.py", base + ["--name", "t_enc"])
    if not c.ok(r.returncode == 0, f"(a) train_encoder_os.py が終了コード 0 で終わる（{r.returncode}）\n{r.stderr[-2000:]}"):
        return
    names = ["t_enc.pt", "t_enc.log", "t_enc_history.json", "t_enc_lengths.jsonl", "t_enc_manifest.json"]
    c.ok(all((d / n).is_file() for n in names) and sorted(p.name for p in d.iterdir()) == sorted(names), "(a) 出力は 5 つ（.pt・.log・_history.json・_lengths.jsonl・_manifest.json）")
    rows = read_jsonl(d / "t_enc_lengths.jsonl")
    c.eq(len(rows), 3, "(a) _lengths.jsonl が 3 行")
    c.ok(all(math_ok(x["loss"]) for x in rows), f"(a) 損失が有限（{[round(x['loss'], 3) for x in rows]}）")
    need = {"i", "t", "wait_s", "step_s", "loss", "lr", "B", "T", "len_min", "len_max", "kinds", "frames", "skipped", "mps_mem"}
    c.ok(all(need <= set(x) for x in rows), f"(a) JSONL に、件数・長さ・種類別の件数・外した数・データを待った秒・MPS のメモリがある（足りない: {sorted(need - set(rows[0]))}）")
    c.ok(all(x["B"] <= 16 and x["B"] * x["T"] ** 2 <= osk.ENC_COST and sum(x["kinds"].values()) == x["B"] and x["T"] % 32 == 0 for x in rows),
         "(a) バッチは、件数 ≤ 16、件数 × 長さ² ≤ 上限")
    hist = json.loads((d / "t_enc_history.json").read_text(encoding="utf-8"))
    c.ok(len(hist) == 1 and hist[0]["step"] == 3 and math_ok(hist[0]["train_loss"])
         and all(math_ok(hist[0][k]) for k in ("dev_loss_per_token", "dev_greedy_exact", "en_dev_loss_per_token", "en_dev_greedy_exact")),
         "(a) _history.json に、これまでと同じ 2 つの開発用の値（キーの名前も同じ）")
    lg = hist[0]["long"]
    c.eq((lg["n"], sum(v["n"] for v in lg["len"].values()), {k: v["n"] for k, v in lg["kind"].items()}), (32, 32, {k: 8 for k in osk.DEV_KINDS}),
         "(a) 長いなぞりの開発用の成績：件数、長さ別の件数の合計、種類別の件数（8 文 × 4 種類 ＝ 32）")
    c.ok(set(lg["len"]) == {b[0] for b in osk.LEN_BANDS} and all(math_ok(v["cer"]) and math_ok(v["loss_per_token"]) and 0 <= v["exact"] <= 1 for v in lg["kind"].values()),
         "(a) 長さ別（5 つの帯）・種類別に、損失・完全一致・文字誤り率がある")
    ck = torch.load(d / "t_enc.pt", map_location="cpu")
    ck0 = torch.load(init, map_location="cpu")
    c.ok(set(ck) == {"model", "arch", "args", "step"} and ck["step"] == 3 and ck["arch"] == ck0["arch"], "(a) 保存の形式は {model, arch, args, step}。step は 3、arch は --init から引き継ぐ")
    c.ok(all(v is None or type(v) in (str, int, float, bool) for v in ck["args"].values()) and ck["args"]["ja_mix"] == osk.DEFAULT_JA_MIX
         and ck["args"]["max_frames"] == 1024 and ck["args"]["seed"] == 1 and ck["args"]["lr"] == 2e-4 and ck["args"]["warmup"] == 200,
         "(a) args は文字列・数・真偽だけ。既定は ja_mix・上限 1,024・種 1・学習率 2e-4・ウォームアップ 200")
    enc = load_encoder(d / "t_enc.pt")
    moved = max(float((ck["model"][k].float() - ck0["model"][k].float()).abs().max()) for k in ck0["model"])
    c.ok(not enc.training and set(ck["model"]) == set(ck0["model"]) and 0 < moved < 1e-2, f"(a) encoder.load_encoder で読める。重みは --init から少し動いている（最大 {moved:.1e}）")
    log = (d / "t_enc.log").read_text(encoding="utf-8")
    c.ok(all(w in log for w in ("件数", "長さ", "更新の重み", "外した", "長いなぞり", "*saved")) and log.count("\n") >= 5, "(a) ログに、件数・長さ・種類別の重み・外した数・長いなぞりの成績がある")
    man = json.loads((d / "t_enc_manifest.json").read_text(encoding="utf-8"))
    ex = man["extra"]
    c.eq(man["files"]["init"]["sha256"], runlog.sha256_file(init), "(a) manifest に --init の sha256")
    c.eq(man["files"]["out"]["sha256"], runlog.sha256_file(d / "t_enc.pt"), "(a) manifest に出力の重みの sha256")
    c.ok(math_ok(ex["futo_over_rate"]) and 0 <= ex["futo_over_rate"] < 0.05, f"(a) manifest に、英語で 256 フレームを超える割合（{ex['futo_over_rate']}）")
    c.ok(ex["step"] == 3 and ex["device"] == "cpu" and man["args"]["name"] == "t_enc" and ex["cost"] == osk.ENC_COST and ex["mps_mem_max"] is None
         and sum(ex["count"].values()) == sum(x["B"] for x in rows) and abs(sum(ex["weight"].values()) - 3) < 1e-9 and "real" not in ex,
         "(a) manifest に、更新数・装置・種類別の件数と更新の重み（重みの合計 ＝ バッチの数）")
    stamp = {n: (d / n).stat().st_mtime_ns for n in names}
    r2 = run_script("train_encoder_os.py", base + ["--name", "t_enc"])
    c.ok(r2.returncode != 0 and "同じ名前の出力がある" in r2.stderr and stamp == {n: (d / n).stat().st_mtime_ns for n in names},
         f"(a) 同じ名前でもう一度動かすと、何も書かずに止まる（終了コード {r2.returncode}）")
    r3 = run_script("train_encoder_os.py", base + ["--name", "t_bad", "--ja_mix", "short:1,long:1"])
    c.ok(r3.returncode != 0 and not (d / "t_bad.log").exists(), "(a) --ja_mix の書式の誤りは、始める前に止まる")

    # (b) 代わりの手段：P01 の単語モードの実データを各バッチに混ぜる
    r = run_script("train_encoder_os.py", base + ["--real", "words", "--p_real", 0.25, "--sched", "const", "--lr", 2e-4, "--seed", 0, "--name", "t_enc_rwl"])
    if not c.ok(r.returncode == 0, f"(b) --real words が終了コード 0 で終わる（{r.returncode}）\n{r.stderr[-2000:]}"):
        return
    rows = read_jsonl(d / "t_enc_rwl_lengths.jsonl")
    c.ok(len(rows) == 3 and all(math_ok(x["loss"]) for x in rows), f"(b) 3 ステップで、損失が有限（{[round(x['loss'], 3) for x in rows]}）")
    c.ok(all(x["n_real"] >= 1 and x["n_real_drawn"] == max(1, round(x["n_replay"] / 3)) and x["kinds"].get("real") == x["n_real"]
             and x["B"] == x["n_replay"] + x["n_real"] for x in rows),
         f"(b) どのバッチにも実データが入り、引いた件数が max(1, round(復習の件数 / 3))（復習／引いた／入った {[(x['n_replay'], x['n_real_drawn'], x['n_real']) for x in rows]}）")
    c.ok(all(x["B"] * x["T"] ** 2 <= osk.ENC_COST and x["n_replay"] <= 12 for x in rows), "(b) バッチの 件数 × 長さ² が上限以内（復習は 16 × 0.75 ＝ 12 件まで）")
    c.ok(all(abs(x["lr"] - 2e-4 * min(1.0, x["i"] / 20)) < 1e-12 for x in rows), f"(b) --sched const の学習率は lr × min(1, step / 20)（{[x['lr'] for x in rows]}）")
    man = json.loads((d / "t_enc_rwl_manifest.json").read_text(encoding="utf-8"))
    real = man["extra"]["real"]
    n_words = 0
    for p in sorted(traces.glob("*.jsonl")):                           # 単語モードの本番・確定の記録を、検査の側で数え直す（読むだけ）
        for line in p.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            n_words += row.get("task", "words") != "sentences" and row["phase"] == "trial" and row["status"] == "accepted" and len(row["points"]) >= 2
    c.eq(real["n_items"], n_words, "(b) manifest の実データの件数 ＝ 単語モードの記録の数")
    c.eq({k: v["sha256"] for k, v in real["traces"].items()}, {p.name: runlog.sha256_file(p) for p in sorted(traces.glob("*.jsonl"))}, "(b) manifest に traces の sha256")
    c.ok(real["n_drawn"] == sum(x["n_real_drawn"] for x in rows) and real["n_used"] == sum(x["n_real"] for x in rows) and man["args"]["real"] == "words"
         and man["extra"]["data_seed"] == 50, "(b) manifest に、引いた数・入った数。復習の流れの種は seed ＋ 50")
    if n_words != 217:
        c.note(f"注意: 単語モードの実データが 217 件でない（{n_words} 件）。enc_en_mix_rw を作ったときと違う")
    load_encoder(d / "t_enc_rwl.pt")

    # (c) 長いなぞり用の成績の計算（dev_eval_long）が、短いなぞりでは、これまでの計算（train_encoder.dev_eval）と同じ値になる
    from encoder import dev_items
    from train_encoder import dev_eval
    model = load_encoder(init)
    items = dev_items(100)
    loss, exact = dev_eval(model, items, "cpu")
    model.eval()
    res = osk.dev_eval_long(model, [dict(it, kind="chunk") for it in items], "cpu")
    c.ok(abs(res["all"]["loss_per_token"] - loss) < 1e-4 and abs(res["all"]["exact"] - exact) <= 0.02 and res["n"] == 100 and not model.training,
         f"(c) dev_eval_long ＝ dev_eval（短いなぞり 100 件。損失 {res['all']['loss_per_token']:.6f}／{loss:.6f}、完全一致 {res['all']['exact']:.3f}／{exact:.3f}）")
    long_items = osk.long_dev_items(n_sent=6)
    res = osk.dev_eval_long(model, long_items, "cpu")
    by_hand = {}
    with torch.no_grad():                                               # 1 本ずつ入れて数え直す（区切り方によらないこと）
        ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="sum")
        from encoder import collate, greedy
        from feats import encode_raw
        for it in long_items:
            x, lens, y, tl = collate([(featurize(it["traj"]), encode_raw(it["keys"]))])
            lp, ol = model(x, lens)
            rec = by_hand.setdefault(it["kind"], [0.0, 0, 0, 0, 0])
            pred = greedy(lp[0], int(ol[0]))
            rec[0] += float(ctc(lp.transpose(0, 1), y, ol, tl)); rec[1] += len(it["keys"]); rec[2] += pred == it["keys"]; rec[3] += osk._edit(pred, it["keys"]); rec[4] += 1
    worst = max(abs(res["kind"][k]["loss_per_token"] - v[0] / v[1]) for k, v in by_hand.items())
    c.ok(worst < 2e-3 and all(res["kind"][k]["n"] == v[4] and abs(res["kind"][k]["cer"] - v[3] / v[1]) < 0.02 for k, v in by_hand.items()),
         f"(c) dev_eval_long の種類別の値が、1 本ずつ入れて数え直した値と合う（損失の差の最大 {worst:.1e}）")
    c.eq(runlog.snapshot_dir(traces, with_hash=True), tr_before, "(b) traces は読むだけ（前後で同じ）")
    c.eq(runlog.snapshot_dir(HERE / "results"), res_before, "llm/results は、前後で名前・大きさ・更新時刻が同じ")


# ---------------------------------------------------------------- M2 一体型の数ステップ（--with_model）

FIX = HERE / "results" / "llm_s3_small_en_mix_rw_fix.pt"          # 今の主のモデル（段階③。学習する重み 101 個）
S2 = HERE / "results" / "llm_s2_small_en_mix_rw.pt"               # 段階②の重み（学習する重み 5 個）
ENC_RW = HERE / "results" / "enc_en_mix_rw.pt"                    # 今の読み取り部
M2_FORMS = "one:0.5,lift1:0.15,lift2:0.1,chunk:0.25"
LLM_FILES = [".pt", ".log", "_history.json", "_lengths.jsonl", "_manifest.json"]
CKPT_KEYS = {"trainable", "args", "step", "size", "lora", "lora_r", "encoder", "hybrid"}        # 重みのファイルの形式（これまでと同じ）
NEW_ARGS = {"forms": "", "max_stroke_frames": 256, "save": "best", "out_dir": "", "overwrite": False}   # train_llm.py に足した引数と既定


def finite(v) -> bool:
    return isinstance(v, float) and bool(np.isfinite(v))


def dev_forms_check(c: Check) -> None:
    """dev_set_forms（形ごとの開発用データ）を、仕様に書いた乱数の順番どおりに作り直したものと比べる。"""
    import swipe_llm
    tok, test = tokenizer(), corpus("test")
    c.eq(osk.dev_form_idxs(100), list(range(200, 250)) + list(range(600, 650)), "開発用の文は、監視用の 200〜249 と 600〜649")
    c.eq((osk.dev_form_idxs(4), osk.dev_form_idxs(5), osk.dev_form_idxs(0)), ([200, 201, 600, 601], [200, 201, 202, 600, 601], []),
         "文の数を小さくすると、前半と後半の前から半々（奇数なら前半が 1 文多い）")
    c.raises(ValueError, lambda: osk.dev_form_idxs(201), "監視用の文の数（200）を超える数は ValueError")
    c.ok(not set(osk.dev_form_idxs(200)) & set(osk.parse_idx("m1+m2+alpha")), "測る文（m1・m2）と α の文は入っていない")
    parts = osk.dev_set_forms(tok, n_sent=4, n_word=2)
    c.eq({k: len(v) for k, v in parts.items()}, {"word": 2, "chunk": 4, "one": 4, "lift1": 4}, "4 文・2 語：名前ごとの件数")
    again = osk.dev_set_forms(tok, n_sent=4, n_word=2)
    c.ok(all(len(parts[k]) == len(again[k]) and all(arrays_equal(a[0], b[0]) and a[1] == b[1] for a, b in zip(parts[k], again[k])) for k in parts),
         "2 回作ると同じ（固定のデータ）")
    ok_chunk = ok_one = ok_lift = ok_tgt = True
    for k, i in enumerate([200, 201, 600, 601]):
        s = test.sents[i]
        rs = np.random.default_rng([7, 0, i])
        style = random_style(rs)
        sp = "hepburn" if rs.random() < 0.5 else "kunrei"
        r1 = np.random.default_rng([7, 1, i])
        ok_chunk &= arrays_equal(parts["chunk"][k][0], [featurize(t) for t in swipe_llm.synth_sentence(s, r1, DwellConfig(), style=style, spelling=sp)])
        r2 = np.random.default_rng([7, 2, i])
        st = dict(style, v0=style["v0"] * float(np.exp(r2.normal(0, 0.1))))
        ok_one &= arrays_equal(parts["one"][k][0], [featurize(synth_stroke(osk.sentence_keys(s, sp), POS, r2, dwell=DwellConfig(), **st))])
        trajs, meta = osk.synth_form(s, np.random.default_rng([7, 3, i]), "lift1", style=style, spelling=sp)
        ok_lift &= arrays_equal(parts["lift1"][k][0], [featurize(t) for t in trajs]) and len(trajs) == meta["n_lift"] + 1
        ok_tgt &= all(parts[f][k][1] == swipe_llm.target_ids(tok, s) for f in ("chunk", "one", "lift1"))
    c.ok(ok_chunk, "chunk ＝ default_rng([7, 0, 文]) のばらつき・綴りと、default_rng([7, 1, 文]) の synth_sentence")
    c.ok(ok_one, "one ＝ 同じばらつき・綴りと、default_rng([7, 2, 文]) の synth_stroke 1 回（文全体の綴り）")
    c.ok(ok_lift, "lift1 ＝ 同じばらつき・綴りと、default_rng([7, 3, 文]) の synth_form")
    c.ok(ok_tgt, "目標は、どの形でも同じ文の target_ids")
    rng = np.random.default_rng([7, 9])
    idx = rng.choice(len(test.words), 2, replace=False)
    c.ok(all(arrays_equal(parts["word"][k][0], [featurize(t) for t in swipe_llm.synth_sentence(test.words[int(i)], rng)])
             and parts["word"][k][1] == swipe_llm.target_ids(tok, test.words[int(i)]) for k, i in enumerate(idx)),
         "word ＝ default_rng([7, 9]) で選んだ単語を、同じ乱数で synth_sentence")
    big = osk.dev_set_forms(tok, n_sent=6, n_word=3, forms=("one", "lift2"))
    c.eq({k: len(v) for k, v in big.items()}, {"word": 3, "one": 6, "lift2": 6}, "形を選ぶと、その形と word だけが出る")
    c.ok(arrays_equal(big["one"][0][0], parts["one"][0][0]) and arrays_equal(big["one"][3][0], parts["one"][2][0]),
         "文の数・形の並びを変えても、同じ文の one は同じ軌跡（文 200 と 600）")
    full_ctx = {f: [osk.context_len([len(x) for x in fs], len(tg), 3) for fs, tg in parts[f]] for f in parts}
    cut_s = sorted(full_ctx["one"])[1]                                 # 一筆の 4 文のうち 2 文が残る上限
    cut_w = min(full_ctx["word"])                                      # 単語 2 つのうち 1 つが残る上限
    tight = osk.dev_set_forms(tok, n_sent=4, n_word=2, max_ctx=cut_s)
    c.eq({f: len(v) for f, v in tight.items()}, {f: sum(v <= cut_s for v in full_ctx[f]) for f in full_ctx},
         f"文脈の上限を超える項目だけ除く（上限 {cut_s} の作り物。文脈の長さ {full_ctx}）")
    c.ok(len(tight["one"]) == 2 and len(tight["word"]) == 2 and all(arrays_equal(a[0], b[0]) for a, b in zip(tight["one"], [x for x, v in zip(parts["one"], full_ctx["one"]) if v <= cut_s])),
         "残るのは、上限以内の項目（一筆は 4 文のうち 2 文。単語は 2 つとも）")
    c.eq(len(osk.dev_set_forms(tok, n_sent=0, n_word=2, max_ctx=cut_w)["word"]), 1 + (full_ctx["word"][0] == full_ctx["word"][1]), f"単語も、文脈の上限を超える項目だけ除く（上限 {cut_w}）")
    c.raises(ValueError, lambda: osk.dev_set_forms(tok, forms=("chunk", "lift1r")), "知らない形は ValueError")


def m2(c: Check, out: Path) -> None:
    import torch
    import swipe_llm
    from encoder import load_encoder
    from eval_llm import load
    d = out / "m2_new"
    if d.exists():
        shutil.rmtree(d)                                               # 出力先は、まだないフォルダにする（学習の側がフォルダを作ること）
    res_before = runlog.snapshot_dir(HERE / "results")
    args = ["--stage", 3, "--init", FIX, "--encoder", ENC_RW, "--forms", M2_FORMS, "--max_stroke_frames", 1024, "--max_sent_frames", 1024,
            "--steps", 3, "--batch", 2, "--lr", "2e-4", "--workers", 0, "--device", "cpu", "--dev_sent", 4, "--dev_word", 2, "--eval_every", 3,
            "--save", "last", "--out_dir", d, "--name", "t_llm"]
    t_run = time.time()
    r = run_script("train_llm.py", args)
    if not c.ok(r.returncode == 0, f"train_llm.py --forms が終了コード 0 で終わる（{r.returncode}）\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}"):
        return
    c.note(f"学習（3 ステップ・CPU）{time.time() - t_run:.0f} 秒")
    names = ["t_llm" + s for s in LLM_FILES]
    c.ok(all((d / n).is_file() for n in names) and sorted(p.name for p in d.iterdir()) == sorted(names),
         f"出力は 5 つ（.pt・.log・_history.json・_lengths.jsonl・_manifest.json）。まだなかった出力先が作られる（{sorted(p.name for p in d.iterdir())}）")
    c.ok("一筆入力の実験 1: 形の割合 one 0.5, lift1 0.15, lift2 0.1, chunk 0.25" in r.stdout and "init from" in r.stdout, "始めに、形の割合・上限・開発用データの件数を表示する")

    # 重みのファイル
    ck = torch.load(d / "t_llm.pt", map_location="cpu")
    ck0 = torch.load(FIX, map_location="cpu")
    c.eq(set(ck), CKPT_KEYS, "重みのファイルのキーは、これまでと同じ")
    c.eq(ck["step"], 3, "t_llm.pt の step（--save last。最後の更新）")
    c.ok(set(ck0["args"]) | set(NEW_ARGS) == set(ck["args"]) and all(v is None or type(v) in (str, int, float, bool) for v in ck["args"].values()),
         f"args は、これまでのキー ＋ 新しい引数 5 つ。値は文字列・数・真偽だけ（増えたキー {sorted(set(ck['args']) - set(ck0['args']))}）")
    a = ck["args"]
    c.eq((a["forms"], a["max_stroke_frames"], a["max_sent_frames"], a["save"], a["out_dir"], a["overwrite"], a["steps"], a["seed"]),
         (M2_FORMS, 1024, 1024, "last", str(d), False, 3, 0), "args に、形の割合・上限・保存の形・出力先が入っている")
    c.ok((ck["size"], ck["lora"], ck["lora_r"], ck["encoder"], ck["hybrid"]) == ("small", True, 16, str(ENC_RW), False), "size・lora・lora_r・encoder・hybrid")
    c.eq(sorted(ck["trainable"]), sorted(ck0["trainable"]), "学習した重みの名前は、_fix と同じ 101 個")
    c.ok(all(bool(torch.isfinite(v).all()) for v in ck["trainable"].values()), "重みはすべて有限")
    moved = {k: float((ck["trainable"][k].double() - ck0["trainable"][k].double()).abs().max()) for k in ck0["trainable"]}
    m_proj = max(v for k, v in moved.items() if k.startswith("proj."))
    m_lora = max(v for k, v in moved.items() if "lora_" in k)
    c.ok(max(m_proj, m_lora) > 0, f"つなぎ部か LoRA の重みが、_fix から動いている（つなぎ部 最大 {m_proj:.1e}、LoRA 最大 {m_lora:.1e}、区切り {moved['sep']:.1e}）")
    c.ok(0 < max(moved.values()) < 1e-2, f"動きは 3 ステップぶん（最大 {max(moved.values()):.1e}。学習率 2e-4 × ウォームアップ）")

    # ログと履歴
    log = (d / "t_llm.log").read_text(encoding="utf-8")
    lines = log.splitlines()
    c.ok(lines[0].startswith("t_llm device=cpu") and "lr=0.0002" in lines[0] and f"'forms': '{M2_FORMS}'" in lines[0], "ログの 1 行目に、名前・装置・学習率・引数")
    c.ok(all(any(x.startswith(f"  dev[{f}] step 3 loss ") for x in lines) for f in ("chunk", "one", "lift1")), "形ごとの dev の行（chunk・one・lift1）がログにある")
    c.ok(any(x.startswith("  dev step 3 loss ") for x in lines) and "  最後の重みを保存: step 3" in lines, "これまでの dev の行と、「最後の重みを保存」の行がある")
    hist = json.loads((d / "t_llm_history.json").read_text(encoding="utf-8"))
    devs = [h for h in hist if "dev_loss" in h]
    forms = {h["dev_form"]: h for h in hist if "dev_form" in h}
    c.ok(len(devs) == 1 and devs[0]["step"] == 3 and all(finite(devs[0][k]) for k in ("dev_loss", "dev_acc", "dev_read_acc")), f"損失が有限（dev {devs[0]['dev_loss']:.3f}）")
    c.ok(sorted(forms) == ["chunk", "lift1", "one"] and all(h["step"] == 3 and finite(h["form_loss"]) and 0 <= h["form_acc"] <= 1 and 0 <= h["form_read_acc"] <= 1 for h in forms.values()),
         f"_history.json に、形ごとの成績（損失 {', '.join(f'{k} {forms[k]['form_loss']:.3f}' for k in sorted(forms))}）")
    c.eq(len(hist), 4, "_history.json は、dev 1 件 ＋ 形ごと 3 件（50 ステップごとの行は、3 ステップでは出ない）")

    # 既存の eval_llm.load で読める
    model, tok = load(d / "t_llm.pt", "cpu")
    sd = dict(model.named_parameters())
    c.ok(not model.training and all(k in sd and torch.equal(sd[k].detach(), v) for k, v in ck["trainable"].items()),
         "既存の eval_llm.load で読める（保存した 101 個の重みが、そのままモデルに入る）")
    osk.check_trainable(model, d / "t_llm.pt", mode="eval")
    c.ok(True, "check_trainable（mode=eval）が通る")

    # 長さの記録：文脈の長さの最大 ＝ そのバッチを model.build に入れたときの lab.shape[1]
    rows = read_jsonl(d / "t_llm_lengths.jsonl")
    c.eq(len(rows), 3, "_lengths.jsonl が 3 行")
    need = {"i", "t", "wait_s", "since_prev_s", "n_sent", "n_strokes", "max_stroke", "max_sent", "T", "max_ctx", "emitted", "skipped", "mps_mem"}
    c.ok(all(need <= set(x) for x in rows) and [x["i"] for x in rows] == [1, 2, 3] and all(x["n_sent"] == 2 and x["mps_mem"] is None for x in rows),
         f"JSONL に必要な項目がある（足りない: {sorted(need - set(rows[0]))}）。1 バッチ 2 文、CPU なので MPS のメモリは null")
    st = osk.new_stats()
    ds = osk.MixedFormSamples("small", seed=a["seed"], forms=M2_FORMS, max_stroke_frames=1024, max_sent_frames=1024,
                              max_ctx=model.lm.config.n_positions, n_prompt=len(model.prompt_ids))
    it = osk.strip_meta(iter(ds), st)
    pool = [next(it) for _ in range(2 * 16)]                           # batches_from の最初の溜め（バッチ 2 × 16）
    pool.sort(key=lambda s: sum(len(f) for f in s[0]))
    cands = []
    for k in range(0, len(pool), 2):
        x, lens, counts, targets = swipe_llm.collate_sents(pool[k:k + 2])
        with torch.no_grad():
            _, _, lab = model.build(x, lens, counts, targets)
        ls, p0 = [int(v) for v in lens], 0
        sent = []
        for n in counts:
            sent.append(sum(ls[p0:p0 + n])); p0 += n
        cands.append({"sig": (len(counts), len(ls), max(ls), max(sent), int(x.shape[1])), "ctx": int(lab.shape[1])})
    hit = [[q for q in cands if q["sig"] == (x["n_sent"], x["n_strokes"], x["max_stroke"], x["max_sent"], x["T"])] for x in rows]
    c.ok(all(len(h) >= 1 for h in hit), f"3 行とも、同じ種で作り直した最初の溜め（32 例 → 16 バッチ）のどれかと、本数・長さが合う（合った数 {[len(h) for h in hit]}）")
    c.ok(all(h and {q["ctx"] for q in h} == {x["max_ctx"]} for h, x in zip(hit, rows)),
         f"文脈の長さの最大 ＝ そのバッチを model.build に入れたときの lab.shape[1]（記録 {[x['max_ctx'] for x in rows]}、build {[sorted({q['ctx'] for q in h}) for h in hit]}）")
    c.ok(len({(x["n_strokes"], x["max_stroke"], x["max_sent"]) for x in rows}) == 3 and max(x["max_ctx"] for x in rows) <= 1024, "3 行は別のバッチで、文脈は上限以内")
    c.ok(rows[0]["since_prev_s"] is None and all(x["since_prev_s"] > 0 for x in rows[1:]), "計算の秒（since_prev_s）は、2 行目から入る")

    # 記録（manifest）
    man = json.loads((d / "t_llm_manifest.json").read_text(encoding="utf-8"))
    ex, fl = man["extra"], man["files"]
    enc_hash = runlog.state_hash(load_encoder(ENC_RW).state_dict())
    c.ok(ex["encoder_hash_before"] == ex["encoder_hash_after"] == enc_hash, "manifest の読み取り部のハッシュが前後で同じ（読み取り部のファイルの重みのハッシュとも同じ）")
    c.eq(runlog.state_hash(model.encoder.state_dict()), enc_hash, "読み込み直したモデルの読み取り部も、同じハッシュ")
    c.eq((fl["init"]["sha256"], fl["encoder"]["sha256"], fl["out"]["sha256"]),
         (runlog.sha256_file(FIX), runlog.sha256_file(ENC_RW), runlog.sha256_file(d / "t_llm.pt")), "manifest に --init・--encoder・出力の重みの sha256")
    c.ok(all(fl[k]["exists"] and fl[k]["sha256"] == runlog.sha256_file(d / ("t_llm" + s)) for k, s in (("log", ".log"), ("history", "_history.json"), ("lengths", "_lengths.jsonl"))),
         "manifest に、ログ・履歴・長さの記録の sha256（書き終わったあとの中身）")
    c.eq(man["args"], ck["args"], "manifest の引数の全部 ＝ 重みのファイルの args")
    c.ok(ex["step"] == 3 and ex["steps"] == 3 and ex["save"] == "last" and ex["device"] == "cpu" and man["device"] == "cpu" and finite(float(ex["seconds"])),
         "manifest に、保存された更新数・予定の更新数・保存の形・装置・かかった秒")
    c.eq(ex["forms"], [[k, v] for k, v in osk.parse_mix(M2_FORMS, osk.FORMS)], "manifest に、形の割合（書いた順）")
    c.eq((ex["emitted"], ex["skipped"], ex["n_lift"], ex["batches"]), (st["emitted"], st["skipped"], st["n_lift"], 3),
         f"manifest の形ごとの出した数・外した数・離れた回数 ＝ 同じ種で作り直した最初の 32 例（{st['emitted']}）")
    c.ok(sum(ex["emitted"].values()) == 32 and ex["max_stroke_all"] == max(x["max_stroke"] for x in rows) and ex["max_ctx_all"] == max(x["max_ctx"] for x in rows),
         "出した数の合計は 32（最初の溜め）。最長の 1 本・最長の文脈は、3 行の最大")
    c.eq((ex["trainable_hash"], ex["n_trainable"]), (runlog.state_hash(ck["trainable"]), 101), "manifest に、保存した重みのハッシュ")
    c.eq(ex["dev"], {"seed": 7, "n_sent": 4, "n_word": 2, "sents": [200, 201, 600, 601], "items": {"word": 2, "chunk": 4, "one": 4, "lift1": 4}}, "manifest に、開発用データの中身")
    c.ok((ex["max_stroke_frames"], ex["max_sent_frames"], ex["max_ctx"], ex["n_prompt"], ex["p_word"]) == (1024, 1024, 1024, 3, 0.3)
         and ex["lift"] == {"p_cut_boundary": 0.3, "min_piece_keys": 2, "retouch": False}, "manifest に、上限・単語の割合・離れた形の決まり")
    c.ok(man["seed"] == 0 and man["workers"] == 0 and "llm/train_llm.py" in man["code"] and "llm/onestroke.py" in man["code"] and "common/synth2.py" in man["code"]
         and man["files"]["sentences_train.jsonl"]["sha256"] and man["versions"]["torch"], "manifest に、種・子プロセスの数・コードとデータの sha256・版")

    # 同じ名前の 2 回目は、モデルを読み込む前に止まる
    stamp = {n: (d / n).stat().st_mtime_ns for n in names}
    r2 = run_script("train_llm.py", args)
    c.ok(r2.returncode == 2 and "同じ名前の出力がある" in r2.stderr and "init from" not in r2.stdout and stamp == {n: (d / n).stat().st_mtime_ns for n in names},
         f"同じ名前でもう一度動かすと、何も書かずに止まる（終了コード {r2.returncode}）")

    # (追加) --overwrite を付けると、同じ名前の出力を上書きして、最後（記録を書く所）まで動く。長さの記録は書き足さずに作り直す
    r3 = run_script("train_llm.py", args + ["--overwrite"])
    if c.ok(r3.returncode == 0, f"同じ名前でも、--overwrite を付ければ最後まで動く（終了コード {r3.returncode}）\n{r3.stderr[-1500:] if r3.returncode else ''}"):
        rows3 = read_jsonl(d / "t_llm_lengths.jsonl")
        man3 = json.loads((d / "t_llm_manifest.json").read_text(encoding="utf-8"))
        ck3 = torch.load(d / "t_llm.pt", map_location="cpu")
        c.ok(all((d / n).stat().st_mtime_ns > stamp[n] for n in names) and sorted(p.name for p in d.iterdir()) == sorted(names),
             "--overwrite：5 つとも書き直される（ほかのファイルは増えない）")
        c.eq([x["i"] for x in rows3], [1, 2, 3], "--overwrite：_lengths.jsonl は 3 行のまま（前の実行の行に書き足さない）")
        c.ok(man3["args"]["overwrite"] is True and ck3["args"]["overwrite"] is True and ck3["step"] == man3["extra"]["step"] == 3
             and man3["files"]["out"]["sha256"] == runlog.sha256_file(d / "t_llm.pt") and man3["created"] >= man["created"],
             "--overwrite：記録（manifest）も書き直される（書き直した重みの sha256 が入る）")
        sig = lambda rs: [(x["n_sent"], x["n_strokes"], x["max_stroke"], x["max_sent"], x["T"], x["max_ctx"]) for x in rs]   # noqa: E731
        c.ok((man3["extra"]["emitted"], man3["extra"]["skipped"], man3["extra"]["n_lift"]) == (ex["emitted"], ex["skipped"], ex["n_lift"]) and sig(rows3) == sig(rows),
             "同じ種・同じ引数の 2 回目は、データの流れ（形ごとの数）と 3 つのバッチ（本数・長さ・文脈）が 1 回目と同じ")
        again = max(float((ck3["trainable"][k].double() - ck["trainable"][k].double()).abs().max()) for k in ck["trainable"])
        c.note(f"（表示だけ）同じ引数の 2 回の学習の、重みの差の最大 {again:.1e}（CPU・子プロセスなし）")

    # (追加) setup_train_llm・finish_train_llm を直接呼ぶ：出力先のフォルダは、呼ばれた時点で作る（train_llm.py が出力先を作る行より前に呼ばれる）。
    # 読み取り部の重みが学習の前後で変わっていたら、終わりの記録を書かずに止まる
    import argparse
    from train_llm import batches_from
    d2 = d / "setup_new"
    ns = argparse.Namespace(size="small", seed=0, forms=M2_FORMS, max_stroke_frames=1024, max_sent_frames=1024, workers=0, batch=2, dev_sent=4, dev_word=2,
                            init=str(FIX), encoder=str(ENC_RW), out_dir=str(d2), overwrite=False, steps=3, save="last", name="t_setup")
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        items, dev_parts, dl, batches, st2 = osk.setup_train_llm(ns, tok, model, batches_from, "t_setup", HERE)
    c.ok(d2.is_dir() and not list(d2.iterdir()), "setup_train_llm は、呼ばれた時点で出力先のフォルダを作る（まだ何も書かない）")
    c.ok(buf.getvalue().startswith("一筆入力の実験 1: 形の割合 ") and buf.getvalue().count("\n") == 1, "setup_train_llm は、設定を 1 行で表示する")
    parts = osk.dev_set_forms(tok, n_sent=4, n_word=2)
    c.ok(len(items) == 6 and all(arrays_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(items, parts["word"] + parts["chunk"])),
         "items（これまでの dev の行に使うデータ）＝ 単語 2 ＋ 文節ごとの 4 文")
    c.ok(list(dev_parts) == ["chunk", "one", "lift1"] and all(len(v) == 4 and all(arrays_equal(x[0], y[0]) for x, y in zip(v, parts[k])) for k, v in dev_parts.items()),
         "dev_parts ＝ 形ごとの開発用データ（chunk・one・lift1 の順）")
    c.ok(isinstance(dl.dataset, osk.MixedFormSamples) and dl.batch_size is None and dl.num_workers == 0
         and (dl.dataset.seed, dl.dataset.forms, dl.dataset.max_stroke_frames, dl.dataset.max_sent_frames, dl.dataset.max_ctx, dl.dataset.n_prompt)
         == (0, osk.parse_mix(M2_FORMS, osk.FORMS), 1024, 1024, model.lm.config.n_positions, len(model.prompt_ids)),
         "dl は MixedFormSamples（種・形の割合・上限は引数から、文脈の上限と印の長さはモデルから）")
    first = next(batches)
    rows2 = read_jsonl(d2 / "t_setup_lengths.jsonl")
    c.ok(len(rows2) == 1 and rows2[0]["n_sent"] == len(first[2]) == 2 and st2["batches"] == 1 and sum(st2["emitted"].values()) == 32
         and st2["run"]["encoder_hash_before"] == enc_hash and st2["run"]["device"] == "cpu",
         "最初のバッチを取り出すと、長さの記録が 1 行。stats に、出した数と、読み取り部のハッシュ・装置が入っている")
    w = next(model.encoder.parameters())
    w_before = w.view(-1)[0].clone()
    with torch.no_grad():
        w.view(-1)[0] += 1e-3                                           # 読み取り部の重みを 1 つだけ変える（固定のはずの重みが動いた、という作り物）
    c.raises(RuntimeError, lambda: osk.finish_train_llm(ns, "t_setup", d2, model, st2), "読み取り部の重みが学習の前後で変わっていたら、finish_train_llm は RuntimeError")
    c.eq(sorted(q.name for q in d2.iterdir()), ["t_setup_lengths.jsonl"], "止まったときは、記録（manifest）を書かない")
    # 重みを戻して、通る場合：記録の「保存された更新数」は、重みのファイルの step（予定の更新数 --steps とは別に入る）
    with torch.no_grad():
        w.view(-1)[0] = w_before
    torch.save(dict(ck, step=2), d2 / "t_setup.pt")                     # 「最も良い時点」が最後の更新でなかった、という作り物（step 2。予定は 3）
    with contextlib.redirect_stdout(io.StringIO()):
        osk.finish_train_llm(ns, "t_setup", d2, model, st2)
    man2 = json.loads((d2 / "t_setup_manifest.json").read_text(encoding="utf-8"))
    c.ok(man2["extra"]["step"] == 2 and man2["extra"]["steps"] == 3 and man2["extra"]["save"] == "last" and man2["extra"]["batches"] == 1
         and man2["extra"]["encoder_hash_before"] == man2["extra"]["encoder_hash_after"] == enc_hash
         and man2["files"]["out"]["sha256"] == runlog.sha256_file(d2 / "t_setup.pt") and man2["files"]["lengths"]["exists"] and not man2["files"]["log"]["exists"],
         f"finish_train_llm の記録：保存された更新数は重みのファイルの step（2）、予定の更新数は 3（記録の step {man2['extra']['step']}、steps {man2['extra']['steps']}）")
    c.raises(FileExistsError, lambda: osk.finish_train_llm(ns, "t_setup", d2, model, st2), "記録（manifest）が残っていると、--overwrite なしでは書き直さない（FileExistsError）")
    del model

    # (追加) 50 ステップ：50 ステップごとの記録（形ごとの出した数・外した数）が、ログと履歴に出る。対照の形（文節ごとだけ）で、--save は既定の best
    args50 = ["--stage", 3, "--init", FIX, "--encoder", ENC_RW, "--forms", "chunk:1", "--max_stroke_frames", 1024, "--max_sent_frames", 1024,
              "--steps", 50, "--batch", 2, "--lr", "2e-4", "--warmup", 50, "--workers", 0, "--device", "cpu", "--dev_sent", 2, "--dev_word", 1, "--eval_every", 25,
              "--seed", 1, "--out_dir", d, "--name", "t_llm50"]
    t_run = time.time()
    r = run_script("train_llm.py", args50)
    if not c.ok(r.returncode == 0, f"50 ステップ（--forms chunk:1）が終了コード 0 で終わる（{r.returncode}）\n{r.stderr[-2500:]}"):
        return
    c.note(f"学習（50 ステップ・CPU）{time.time() - t_run:.0f} 秒")
    lines = (d / "t_llm50.log").read_text(encoding="utf-8").splitlines()
    k = [i for i, x in enumerate(lines) if x.startswith("step 50 loss ")]
    c.ok(len(k) == 1 and lines[k[0] + 1].startswith("  形ごとの出した数／外した数: word ") and "chunk" in lines[k[0] + 1] and "one" not in lines[k[0] + 1],
         f"ログの step 50 の行の次に、形ごとの数の行がある（{lines[k[0] + 1].strip()[:70] if k else 'なし'}）")
    c.ok("  最後の重みを保存" not in "\n".join(lines) and sum(x.startswith("  dev[chunk] step ") for x in lines) == 2, "--save best（既定）では「最後の重みを保存」の行はない。形ごとの dev の行は確認のたび（2 回）")
    hist = json.loads((d / "t_llm50_history.json").read_text(encoding="utf-8"))
    tr = [h for h in hist if "loss" in h]
    c.ok(len(tr) == 1 and tr[0]["step"] == 50 and all(finite(float(tr[0][k])) for k in ("loss", "acc", "read_acc")) and tr[0]["loss"] > 0,
         f"学習の損失（step 50 の行。移動平均）が有限（{tr[0]['loss'] if tr else None}）")
    snaps = [h for h in hist if "os_emitted" in h]
    c.ok(len(snaps) == 1 and snaps[0]["step"] == 50 and snaps[0]["os_batches"] == 50 and set(snaps[0]["os_emitted"]) == {"word", "chunk"}
         and sum(snaps[0]["os_emitted"].values()) + sum(v for d2 in snaps[0]["os_skipped"].values() for v in d2.values()) >= 100
         and 0 < snaps[0]["os_max_stroke"] <= 1024 and 0 < snaps[0]["os_max_ctx"] <= 1024,
         f"_history.json に、step 50 の控え（バッチ 50、出した数 {snaps[0]['os_emitted'] if snaps else None}）")
    c.ok(sum(snaps[0]["os_emitted"].values()) == 128, "出した数の合計は 128（溜め 32 例 × 4 回。50 バッチぶん）")
    man50 = json.loads((d / "t_llm50_manifest.json").read_text(encoding="utf-8"))
    ck50 = torch.load(d / "t_llm50.pt", map_location="cpu")
    saved = [int(x.split()[2]) for x in lines if x.startswith("  dev step ") and x.endswith("*saved")]
    c.ok(ck50["step"] == man50["extra"]["step"] == saved[-1] and man50["extra"]["steps"] == 50 and man50["extra"]["save"] == "best" and man50["extra"]["batches"] == 50
         and man50["extra"]["emitted"] == snaps[0]["os_emitted"] and len(read_jsonl(d / "t_llm50_lengths.jsonl")) == 50,
         f"--save best では、保存された更新数（{ck50['step']}）＝ 最も良かった確認の時点。manifest の step も同じ。_lengths.jsonl は 50 行")
    dev_forms_check(c)
    c.eq(runlog.snapshot_dir(HERE / "results"), res_before, "llm/results は、前後で名前・大きさ・更新時刻が同じ")


# ---------------------------------------------------------------- M3 重みの照合（--with_model）

class FakeParser:
    """precheck_train_llm を直接呼ぶための、argparse の代わり（error は例外にする）。"""

    def __init__(self, defaults: dict):
        self.defaults = defaults

    def get_default(self, name):
        return self.defaults[name]

    def error(self, msg):
        raise SystemExit(f"error: {msg}")


def m3(c: Check, out: Path) -> None:
    import contextlib
    import io
    import torch
    from eval_llm import load
    d = out / "m3"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    res_before = runlog.snapshot_dir(HERE / "results")
    model, _ = load(FIX, "cpu")                                        # 段階③のモデル（LoRA あり）
    ck = torch.load(FIX, map_location="cpu")
    want = {k for k, v in model.named_parameters() if v.requires_grad}
    c.ok(len(ck["trainable"]) == 101 and want == set(ck["trainable"]) and sum("lora_" in k for k in want) == 96, "_fix の重みは 101 個（うち LoRA 96 個）で、モデルの学習する重みの名前と同じ")

    def passes(path, mode) -> tuple:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                osk.check_trainable(model, path, mode=mode)
        except RuntimeError as e:
            return False, str(e)
        return True, buf.getvalue()

    for mode in ("eval", "init"):
        ok, msg = passes(FIX, mode)
        c.ok(ok and msg == "", f"_fix の 101 個の名前で、mode={mode} が通る（何も表示しない）{'' if ok else '：' + msg}")
    c.ok(passes(ck, "eval")[0], "読み込み済みの辞書を渡しても通る")
    c.raises(ValueError, lambda: osk.check_trainable(model, FIX, mode="train"), "知らない mode は ValueError")

    lora_name = sorted(k for k in ck["trainable"] if "lora_" in k)[5]
    variants = {
        "LoRA の重みを 1 つ抜いたファイル": {k: v for k, v in ck["trainable"].items() if k != lora_name},
        "知らない名前を 1 つ足したファイル": dict(ck["trainable"], **{"proj.9.weight": torch.zeros(2, 2)}),
        "つなぎ部の重みを 1 つ抜いたファイル": {k: v for k, v in ck["trainable"].items() if k != "proj.0.weight"},
        "区切りの名前が違うファイル": {("sep2" if k == "sep" else k): v for k, v in ck["trainable"].items()},
    }
    shown = {"LoRA の重みを 1 つ抜いたファイル": lora_name, "知らない名前を 1 つ足したファイル": "proj.9.weight",
             "つなぎ部の重みを 1 つ抜いたファイル": "proj.0.weight", "区切りの名前が違うファイル": "sep2"}
    for k, (label, tr) in enumerate(variants.items()):
        path = d / f"bad_{k}.pt"
        torch.save(dict(ck, trainable=tr), path)
        for mode in ("eval", "init"):
            ok, msg = passes(path, mode)
            c.ok(not ok and "重みの名前が合わない" in msg and shown[label] in msg, f"{label}：mode={mode} で RuntimeError（合わない名前を表示する）{'' if not ok else '：止まらなかった'}")

    # 段階②の重みを、段階③のモデルに当てる
    ck2 = torch.load(S2, map_location="cpu")
    c.ok(len(ck2["trainable"]) == 5 and not ck2["lora"] and all("lora_" in k for k in want - set(ck2["trainable"])) and len(want - set(ck2["trainable"])) == 96,
         "段階②の重みは 5 個。段階③のモデルに足りない 96 個は、すべて lora_ を含む")
    ok, msg = passes(S2, "init")
    c.ok(ok and "注意" in msg and "96" in msg, f"段階②の重みを、段階③のモデルに mode=init で当てると、注意を表示して通る（{msg.strip()[:60]}）")
    ok, msg = passes(S2, "eval")
    c.ok(not ok, "同じ重みを mode=eval で当てると RuntimeError（評価の側は完全一致）")
    torch.save(dict(ck2, lora=True), d / "s2_lora_true.pt")
    c.ok(not passes(d / "s2_lora_true.pt", "init")[0], "足りないのが lora_ だけでも、重みが段階③のもの（lora が真）なら mode=init で RuntimeError")
    torch.save(dict(ck2, trainable={k: v for k, v in ck2["trainable"].items() if k != "proj.2.bias"}), d / "s2_minus_proj.pt")
    c.ok(not passes(d / "s2_minus_proj.pt", "init")[0], "段階②の重みでも、足りない名前に lora_ 以外があれば mode=init で RuntimeError")
    del model

    # 入口の検査：モデルを読み込む前に止まる（--init を付けてあるので、モデルを読み込んだら「init from」と表示される）
    pre = d / "pre"
    base = ["--stage", 3, "--init", FIX, "--max_stroke_frames", 1024, "--max_sent_frames", 1024, "--steps", 3, "--batch", 2, "--workers", 0,
            "--device", "cpu", "--dev_sent", 4, "--dev_word", 2, "--out_dir", pre]
    good = {"--encoder": ENC_RW, "--name": "t_pre", "--lr": "2e-4", "--forms": "one:0.5,chunk:0.5"}

    def stopped(label: str, word: str, drop: str | None = None, **change) -> None:
        opts = {k: v for k, v in good.items() if k != drop}
        opts.update({"--" + k: v for k, v in change.items()})
        extra = [x for k, v in opts.items() for x in ((k,) if v is True else (k, v))]
        t = time.time()
        r = run_script("train_llm.py", base + extra)
        c.ok(r.returncode == 2 and word in r.stderr and "init from" not in r.stdout and not pre.exists(),
             f"{label}：モデルを読み込む前に止まる（終了コード {r.returncode}、{time.time() - t:.1f} 秒。何も書かない）\n{r.stderr[-300:] if r.returncode != 2 else ''}")

    stopped("--encoder なし", "--encoder", drop="--encoder")
    stopped("--name なし", "--name", drop="--name")
    stopped("--lr なし", "--lr", drop="--lr")
    stopped("--forms の書式の誤り（知らない名前）", "--forms", forms="one:0.5,long:0.5")
    stopped("--forms の書式の誤り（名前:割合 でない）", "--forms", forms="one")
    stopped("--forms の書式の誤り（合計 0）", "--forms", forms="one:0,chunk:0")
    stopped("--hybrid 付き", "--hybrid", hybrid=True)
    stopped("--encoder のファイルがない", "--encoder", encoder=d / "no_such_encoder.pt")
    r = run_script("train_llm.py", ["--stage", 3, "--init", FIX, "--encoder", ENC_RW, "--max_stroke_frames", 1024, "--steps", 3, "--device", "cpu", "--name", "t_pre", "--out_dir", pre])
    c.ok(r.returncode == 2 and "--forms と一緒に使う" in r.stderr and "init from" not in r.stdout and not pre.exists(),
         f"--forms なしで --max_stroke_frames を変えると、モデルを読み込む前に止まる（終了コード {r.returncode}）")
    pre2 = d / "pre2"
    pre2.mkdir()
    (pre2 / "t_pre_lengths.jsonl").write_text("前の実行の記録\n", encoding="utf-8")
    r = run_script("train_llm.py", [x if x != pre else pre2 for x in base] + [x for k, v in good.items() for x in (k, v)])
    c.ok(r.returncode == 2 and "同じ名前の出力がある" in r.stderr and "t_pre_lengths.jsonl" in r.stderr and "init from" not in r.stdout
         and (pre2 / "t_pre_lengths.jsonl").read_text(encoding="utf-8") == "前の実行の記録\n" and len(list(pre2.iterdir())) == 1,
         f"出力先に <名前>_lengths.jsonl が残っていると、--overwrite なしでは止まる（終了コード {r.returncode}。残っていたファイルは変えない）")

    # 入口の検査を直接呼ぶ：注意は表示するだけ、--overwrite で通る
    import argparse
    ns = argparse.Namespace(name="t_pre", lr=2e-4, encoder=str(ENC_RW), hybrid=False, forms="one:0.5,chunk:0.5", max_stroke_frames=256, max_sent_frames=440,
                            seed=1, dev_sent=4, dev_word=2, init=str(FIX), out_dir=str(pre2), overwrite=True)
    fake = FakeParser({"encoder": str(HERE / "results" / "encoder.pt")})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        osk.precheck_train_llm(ns, fake, HERE)
    c.ok("注意" in buf.getvalue() and "1024" in buf.getvalue(), "一筆を含むのに上限が 1,024 未満なら、注意を表示する（止めない）。--overwrite があれば、同じ名前の出力があっても通る")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        osk.precheck_train_llm(argparse.Namespace(**dict(vars(ns), forms="chunk:1")), fake, HERE)
        osk.precheck_train_llm(argparse.Namespace(**dict(vars(ns), max_stroke_frames=1024, max_sent_frames=1024)), fake, HERE)
    c.eq(buf.getvalue(), "", "文節ごとだけ（chunk:1）なら、また上限が 1,024 なら、注意は出ない")
    for label, change in (("既定の --encoder のまま", {"encoder": str(HERE / "results" / "encoder.pt")}), ("種が負", {"seed": -1}),
                          ("開発用データが 0 件", {"dev_sent": 0, "dev_word": 0}), ("--overwrite なし", {"overwrite": False}),
                          ("--init のファイルがない", {"init": str(d / "no_such_init.pt")}), ("--lr が 0", {"lr": 0.0})):
        c.raises(SystemExit, lambda ch=change: osk.precheck_train_llm(argparse.Namespace(**dict(vars(ns), **ch)), fake, HERE), f"入口の検査（直接）：{label} は止まる")
    c.eq(osk.out_dir_of(argparse.Namespace(out_dir=""), HERE), HERE / "results", "出力先の既定は results/（--out_dir が空のとき）")
    c.eq(runlog.snapshot_dir(HERE / "results"), res_before, "llm/results は、前後で名前・大きさ・更新時刻が同じ")


# ---------------------------------------------------------------- T8 統計の計算、集計、比較の向き（eval_onestroke.py。モデルなし）

PLAN_VARS = ["--K", 4000, "--N", 2500, "--lr_enc", "2e-4", "--lr_llm", "2e-4", "--forms", osk.DEFAULT_FORMS, "--ja_mix", osk.DEFAULT_JA_MIX, "--seed", 1]
NEW_SHA = "n" * 64                                    # 作り物の「選ばれた新しい読み取り部」の sha256


def call_eo(argv: list) -> tuple:
    """eval_onestroke.main を、同じプロセスで呼ぶ。(終了コード, 画面への出力, 知らせ（stderr）) を返す。"""
    import contextlib
    import io
    import eval_onestroke as eo
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = eo.main([str(a) for a in argv])
        except SystemExit as e:                        # argparse が止めたとき
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def fake_info(n_kana=12, boundary_overlap=False, near_train=False, read_in_train=False, romaji_mismatch=False, pair=True) -> dict:
    return {"n_kana": n_kana, "band": osk.kana_band(n_kana), "kana6_24": bool(6 <= n_kana <= 24), "n_chunks": 3, "boundary_overlap": boundary_overlap,
            "romaji_mismatch": romaji_mismatch, "pair": pair, "inner_double": False, "near_train": near_train, "read_in_train": read_in_train}


def fake_row(set_name: str, cond: str, idx: int, read: bool, *, edit=None, n_gold=10, max_frames=300, n_lift=0, cut_at_boundary=(), cut_in_double=(),
             over_cap=False, ctx_over=False, fp=None, alpha=0.5, kind="main", enc_edit=1, enc_keys=20, **info) -> dict:
    """作り物の、文ごとの記録（eval_onestroke.py の run が書く形）。"""
    edit = (0 if read else 2) if edit is None else edit
    return {"set": set_name, "cond": cond, "idx": int(idx), "info": fake_info(**info), "sp": "hepburn", "n_strokes": 1 + n_lift, "frames": [max_frames],
            "max_frames": max_frames, "over_cap": over_cap, "ctx_over": ctx_over, "fp": fp or f"fp-{cond}-{idx}", "n_lift": n_lift,
            "cut_at_boundary": list(cut_at_boundary), "cut_in_double": list(cut_in_double), "proc": None, "gold_r": "ア" * n_gold, "gold_s": "あ",
            "pred_r": "", "pred_s": "", "cands": [], "read": bool(read), "surf": bool(read), "surf_nfc": bool(read), "read3": bool(read), "surf3": bool(read),
            "edit": int(edit), "n_gold": int(n_gold), "cer": edit / n_gold, "runaway": False, "decoded": True, "alpha": alpha, "alpha_kind": kind,
            "enc": {"greedy": [], "edit": enc_edit, "n_keys": enc_keys, "all_exact": enc_edit == 0, "edit_joined": enc_edit, "n_keys_joined": enc_keys,
                    "ctc_score": -1.0 * enc_edit}}


def fake_manifest(plan: dict, role: str, enc_sha: str, name: str) -> dict:
    """作り物の、一体型の学習の記録（train_llm.py --forms が書く <名前>_manifest.json の、照合に使う所）。plan のその役の設定どおり。"""
    e = plan["train"]["llm"]
    args = {"stage": e["stage"], "size": e["size"], "encoder": "/fake/enc.pt", "init": "/fake/fix.pt", "steps": e["N"], "batch": e["batch"], "lr": e["lr"],
            "warmup": e["warmup"], "workers": e["workers"], "eval_every": 250, "lora_r": 16, "name": name, "seed": e["seed"], "device": "",
            "max_sent_frames": e["max_sent_frames"], "hybrid": False, "dev_sent": 300, "dev_word": 200, "amp": "auto", "grad_ckpt": "auto",
            "forms": plan["roles"][role]["forms"], "max_stroke_frames": e["max_stroke_frames"], "save": "last", "out_dir": "/fake/out", "overwrite": False}
    return {"args": args, "extra": {"step": e["N"], "steps": e["N"], "save": "last"},
            "files": {"init": {"path": "/fake/fix.pt", "exists": True, "size": 1, "sha256": plan["inputs"]["fix"]["sha256"]},
                      "encoder": {"path": "/fake/enc.pt", "exists": True, "size": 1, "sha256": enc_sha},
                      "out": {"path": f"/fake/out/{name}.pt", "exists": True, "size": 1, "sha256": "f" * 64}}}


def fake_plan_rec(plan: dict):
    """作り物の結果の plan の欄（測ったときの plan の sha256）。plan["_sha256"]（検査が、plan のファイルから入れておく）がなければ None。"""
    if not plan.get("_sha256"):
        return None
    return {"path": "/fake/os1_plan.json", "sha256": plan["_sha256"], "tag": plan.get("tag", ""), "mini": bool(plan.get("mini")), "core": bool(plan.get("core"))}


def fake_result(plan: dict, tag: str, rows: list, *, ckpt_sha: str, enc_sha: str, train=None) -> dict:
    """作り物の、評価の結果（os1_eval_<名前>.json の形）。評価の設定は plan と同じ。plan の欄は、その plan の sha256（plan["_sha256"]）。"""
    sets: dict = {}
    for r in rows:
        if r["alpha_kind"] == "main":
            s = sets.setdefault(r["set"], {"idxs": [], "conds": []})
            if r["idx"] not in s["idxs"]:
                s["idxs"].append(r["idx"])
            if r["cond"] not in s["conds"]:
                s["conds"].append(r["cond"])
    a = {"chosen": 0.5, "table": {}, "candidates": [], "extended": False, "edge": False}
    return {"schema": "os1-eval-v1", "kind": "run", "tag": tag, "created": "", "argv": [], "ckpt": {"path": f"/fake/{tag}.pt", "sha256": ckpt_sha},
            "encoder": {"path": "/fake/enc.pt", "sha256": enc_sha, "swapped": False}, "ckpt_step": 0, "train": train, "plan": fake_plan_rec(plan), "offplan": False,
            "offplan_diffs": [], "mismatch": False, "settings": dict(plan["eval"], also_alpha=None),
            "sets": {k: {"n": len(v["idxs"]), "idxs": v["idxs"], "conds": v["conds"]} for k, v in sets.items()},
            "alpha": {"mode": "per_mode", "n": 100, "chunk": dict(a), "one": dict(a)}, "summary": {}, "also_alpha": None, "check_against": None, "pilot": None,
            "rows": rows}


def t8_scenario(plan: dict, d: Path) -> dict:
    """作り物の実験 1 つ（6 つの役の結果、読み取り部だけの評価、選んだ記録、読み取り部の学習の記録）。設定は全部 plan どおり。

    返り値：{"runs": 役 → 結果, "enc_res", "choice", "enc_manifest", "finetune", "expect": 手で決めた数}。ファイルは write_scenario が書く。
    """
    import eval_onestroke as eo
    fix, old = plan["inputs"]["fix"]["sha256"], plan["inputs"]["enc_rw"]["sha256"]
    m1, m2 = osk.parse_idx("m1"), osk.parse_idx("m2")
    U = m1 + m2

    def flip(base_ok: set, to_ok: list, to_ng: list) -> set:
        assert not set(to_ok) & base_ok and set(to_ng) <= base_ok
        return (base_ok | set(to_ok)) - set(to_ng)

    # chunk（m1＋m2 の 400 文）。H4 の 3 通りの判定になるように、正解の文を決める
    a_ok = set(U[:250])
    a_ng, a_okl = [i for i in U if i not in a_ok], [i for i in U if i in a_ok]
    bllm_ok = flip(a_ok, a_ng[:6], a_okl[:6])                    # Bllm 対 A：+6／−6 → 落ちていない
    bboth_ok = flip(a_ok, a_ng[10:12], a_okl[10:40])             # Bboth 対 A：+2／−30 → 落ちた
    b_ng, b_okl = [i for i in U if i not in bllm_ok], [i for i in U if i in bllm_ok]
    ctrl_ok = flip(bllm_ok, b_ng[:52], b_okl[:40])               # Bllm 対 ctrl：+40／−52 → どちらとも言えない
    chunk_ok = {"A": a_ok, "B0": a_ok, "Bllm": bllm_ok, "ctrl": ctrl_ok, "Bboth": bboth_ok, "ctlnew": set(bboth_ok)}   # Bboth 対 ctlnew：+0／−0 → 区間なし
    # one（m1 の先頭 20 文。Bllm と ctrl は、片方にしかない文を 1 つずつ持つ）
    c20 = m1[:20]
    ctrl_one = set(c20[:8])
    one_ok = {"A": set(c20[:4]), "B0": set(c20[:4]), "ctrl": ctrl_one, "Bllm": flip(ctrl_one, c20[10:15], c20[:2]),      # Bllm 対 ctrl：+5／−2
              "Bboth": set(c20[:12]), "ctlnew": set(c20[:10])}                                                            # Bboth 対 A：+8／−0、対 ctlnew：+2／−0
    one_idx = {r: list(c20) for r in one_ok}
    one_idx["Bllm"] = c20 + [m1[150]]
    one_idx["ctrl"] = c20 + [m1[151]]

    runs = {}
    for role in ("A", "B0", "Bllm", "ctrl", "Bboth", "ctlnew"):
        spec = plan["roles"][role]
        enc_sha = old if spec["encoder"] == "old" else NEW_SHA
        rows = [fake_row("m1" if i in set(m1) else "m2", "chunk", i, i in chunk_ok[role]) for i in U]
        rows += [fake_row("m1", "one", i, i in one_ok[role], max_frames=600) for i in one_idx[role]]
        train = eo.train_record(fake_manifest(plan, role, enc_sha, f"os1_llm_{role}_s1")) if spec["forms"] is not None else None
        runs[role] = fake_result(plan, role, rows, ckpt_sha=fix if train is None else "c" * 63 + role[-1], enc_sha=enc_sha, train=train)

    # 読み取り部だけの評価（H3）：m1 の one の 20 文。新しい読み取り部は、6 文で文字誤り率が下がり、1 文で上がる
    def enc_rows(edits: dict) -> list:
        return [fake_row("m1", "one", i, False, enc_edit=edits.get(i, 2), max_frames=600) for i in c20]
    new_edits = {**{i: 1 for i in c20[:6]}, c20[6]: 3}
    enc_res = {"schema": "os1-enceval-v1", "kind": "enc", "tag": "m1", "plan": fake_plan_rec(plan), "offplan": False, "offplan_diffs": [],
               "settings": {"sets": ["m1"], **{k: plan["eval"][k] for k in ("conds", "seed", "limit", "lift", "cut", "pause")}},
               "sets": {"m1": {"n": 20, "idxs": c20, "conds": ["one"]}},
               "encoders": [{"path": "/fake/enc_rw.pt", "name": "enc_en_mix_rw", "sha256": old, "summary": {}, "rows": enc_rows({})},
                            {"path": "/fake/os1_enc_rw.pt", "name": "os1_enc_rw", "sha256": NEW_SHA, "summary": {}, "rows": enc_rows(new_edits)}]}
    # 新しい読み取り部の記録：追加学習の前の重み（作り物のファイル）、その学習の記録、P01 の追加学習の記録、選んだ記録
    before = d / "os1_enc.pt"
    e = plan["train"]["encoder"]
    enc_manifest = {"args": {"init": "/fake/enc_en_mix.pt", "name": "os1_enc", "steps": e["K"], "lr": e["lr"], "warmup": e["warmup"], "sched": e["sched"],
                             "p_futo": e["p_futo"], "ja_mix": e["ja_mix"], "max_frames": e["max_frames"], "cost": 0, "max_batch": e["max_batch"],
                             "pool_items": e["pool_items"], "seed": e["seed"], "workers": e["workers"], "real": None, "p_real": 0.25},
                    "extra": {"step": e["K"], "cost": e["cost"]},
                    "files": {"init": {"sha256": plan["inputs"]["enc0"]["sha256"]}, "out": {"sha256": None}}}      # out の sha256 は、ファイルを書いてから入れる
    w = plan["train"]["rw"]
    finetune = {"args": {"init": str(before), "train": w["train"], "replay": w["replay"], "name": "os1_enc_rw", "p_real": w["p_real"], "batch": w["batch"],
                         "lr": w["lr"], "folds": 3, "steps": w["steps"], "workers": w["workers"], "seed": w["seed"]},
                "n_train": w["n_train"], "n_test": 157, "steps": w["steps"]}
    choice = {"schema": "os1-enc-choice-v1", "plan": fake_plan_rec(plan), "forgot": False, "chosen": "after", "chosen_path": str(d / "os1_enc_rw.pt"), "chosen_sha256": NEW_SHA,
              "before": {"path": str(before), "sha256": None}, "after": {"path": str(d / "os1_enc_rw.pt"), "sha256": NEW_SHA},
              "fallback": {"path": str(d / "os1_enc_rwl.pt"), "sha256": None}}
    expect = {"H1": (8, 0), "H2": (5, 2), "H5": (2, 0), "H3": (6, 1),
              "H4a_Bllm": (6, 6, "落ちていない"), "H4a_Bboth": (2, 30, "落ちた"), "H4b_Bllm": (40, 52, "どちらとも言えない"), "H4b_Bboth": (0, 0, "区間なし")}
    return {"runs": runs, "enc_res": enc_res, "choice": choice, "enc_manifest": enc_manifest, "finetune": finetune, "expect": expect,
            "chunk_ok": chunk_ok, "one_ok": one_ok, "one_idx": one_idx, "m1": m1, "m2": m2}


def write_scenario(sc: dict, d: Path, change=None) -> list:
    """作り物の実験を d に書いて、compare の引数（--runs …）を返す。change(写し) で、書く前に 1 か所変えられる。"""
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    s = json.loads(json.dumps({k: sc[k] for k in ("runs", "enc_res", "choice", "enc_manifest", "finetune")}))
    for k in ("choice", "finetune"):                              # 場所を、この検査のフォルダに直す
        s[k] = json.loads(json.dumps(s[k]).replace(json.dumps(str(sc["_dir"]))[1:-1], json.dumps(str(d))[1:-1]))
    (d / "os1_enc.pt").write_bytes(b"fake encoder before the P01 finetune")
    sha = runlog.sha256_file(d / "os1_enc.pt")
    s["choice"]["before"]["sha256"] = sha
    s["enc_manifest"]["files"]["out"]["sha256"] = sha
    names = {r: f"os1_eval_{r}.json" for r in s["runs"]}
    if change:
        change(s, names)
    for r, res in s["runs"].items():
        (d / names[r]).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    (d / "os1_enceval_m1.json").write_text(json.dumps(s["enc_res"], ensure_ascii=False), encoding="utf-8")
    (d / "os1_enc_choice.json").write_text(json.dumps(s["choice"], ensure_ascii=False), encoding="utf-8")
    (d / "os1_enc_manifest.json").write_text(json.dumps(s["enc_manifest"], ensure_ascii=False), encoding="utf-8")
    (d / "os1_enc_rw_finetune.json").write_text(json.dumps(s["finetune"], ensure_ascii=False), encoding="utf-8")
    return ["--runs", ",".join(f"{r}={d / names[r]}" for r in s["runs"]), "--enc_runs", d / "os1_enceval_m1.json", "--enc_choice", d / "os1_enc_choice.json"]


def t8(c: Check, out: Path) -> None:
    import math
    import eval_onestroke as eo
    from compare_encoders import mcnemar
    d = out / "t8"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    res_before = runlog.snapshot_dir(HERE / "results")

    # (a) 統計の計算（手で計算した小さな例と合う）
    a, b = [True] * 7 + [False] * 29 + [True] * 10, [False] * 7 + [True] * 29 + [True] * 10
    v = mcnemar(a, b)
    c.ok((v["only_new"], v["only_base"]) == (29, 7) and round(v["p"], 5) == 0.00031, f"(a) mcnemar：+29／−7 → p=0.00031（{v}）")
    c.eq(eo.light().mcnemar(a, b), v, "(a) 読み込まずに取り出した mcnemar も、同じ値")
    c.ok(abs(mcnemar([True] * 2 + [False] * 5, [False] * 2 + [True] * 5)["p"] - 2 * 29 / 128) < 1e-12, "(a) mcnemar：+5／−2 → p = 2×(1+7+21)/2⁷")
    h = eo.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    c.ok(all(abs(h[k] - w) < 1e-12 for k, w in {"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06}.items()), f"(a) Holm の補正：0.005×4、0.01×3、0.03×2、0.04×1 → 前の値より小さくしない（{h}）")
    c.ok(eo.holm({"x": 0.5, "y": 0.6}) == {"x": 1.0, "y": 1.0} and eo.holm({}) == {}, "(a) Holm の補正：1 を超えない。空なら空")
    ci = eo.diff_ci(29, 7, 200)
    se = math.sqrt(29 + 7 - (29 - 7) ** 2 / 200) / 200
    c.ok(abs(ci["diff"] - 0.11) < 1e-12 and abs(ci["lo"] - (0.11 - 1.959963984540054 * se)) < 1e-12 and abs(ci["hi"] - (0.11 + 1.959963984540054 * se)) < 1e-12
         and abs(se - 0.0289741) < 1e-6, f"(a) 対応のある差の区間：d = 22/200、標準誤差 = sqrt(36 − 22²/200)/200 = 0.02897（{ci}）")
    ci = eo.diff_ci(5, 4, 200)
    c.ok(abs(ci["diff"] - 0.005) < 1e-12 and ci["lo"] is None and ci["hi"] is None, "(a) 入れ替わる文が 10 未満なら、差の区間は出さない")
    c.ok(eo.diff_ci(5, 5, 200)["lo"] is not None, "(a) 入れ替わる文がちょうど 10 なら、区間を出す")
    lo, hi = eo.wilson(117, 200)
    p, z, n = 0.585, 1.959963984540054, 200
    w_lo = (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    w_hi = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    c.ok(abs(lo - w_lo) < 1e-12 and abs(hi - w_hi) < 1e-12 and round(lo, 3) == 0.516 and round(hi, 3) == 0.651, f"(a) Wilson の区間：117/200 → [51.6%, 65.1%]（{lo:.4f}, {hi:.4f}）")
    lo, hi = eo.wilson(0, 3)
    c.ok(abs(lo) < 1e-9 and abs(hi - z * z / (3 + z * z)) < 1e-9 and eo.wilson(0, 0) == (None, None), "(a) Wilson の区間：0/3 → [0, z²/(3+z²)]。0 文なら値なし")
    c.ok(abs(eo.sign_test(1, 9) - 22 / 1024) < 1e-12 and eo.sign_test(0, 0) == 1.0 and eo.sign_test(9, 1) == eo.sign_test(1, 9), "(a) 符号検定：1 対 9 → 2×(1+10)/2¹⁰")
    c.ok(eo.edit_distance("kitten", "sitting") == 3 and eo.edit_distance("", "abc") == 3 and eo.edit_distance("abc", "abc") == 0, "(a) 編集の数")
    eb, en, g = [3, 1, 0, 2, 5, 1, 0, 4] * 5, [1, 1, 2, 0, 3, 0, 1, 2] * 5, [10, 12, 8, 9, 15, 7, 11, 13] * 5
    b1, b2, b3 = eo.boot_cer_diff(eb, en, g), eo.boot_cer_diff(eb, en, g), eo.boot_cer_diff(eb, en, g, seed=7)
    true = (sum(en) - sum(eb)) / sum(g)
    c.ok(b1 == b2 and b1 != b3 and b1[0] < true < b1[1] and b1[1] < 0, f"(a) ブートストラップ：種を固定すると同じ値。区間が、差そのもの（{true:.4f}）をはさむ（{b1[0]:.4f}, {b1[1]:.4f}）")
    b0 = eo.boot_cer_diff([1] * 30, [0] * 30, [10] * 30)
    c.ok(abs(b0[0] + 0.1) < 1e-12 and abs(b0[1] + 0.1) < 1e-12, "(a) ブートストラップ：どの文も同じ差なら、区間は 1 点（−0.1）")
    c.ok(eo.boot_cer_diff([], [], []) == (None, None), "(a) ブートストラップ：0 文なら値なし")

    # (b) 集計のます：作り物の文ごとの記録 12 件を集計の関数に入れ、手で数えた値と合う
    spec = [  # (かなの数, 境目の重なり, 離れた回数, 切った位置が境目か, 最長の 1 本, near_train, 綴りの食い違い, 上限超え, 読みの正否, 編集の数)
        (4, False, 0, (), 200, False, False, False, True, 0), (8, True, 0, (), 250, False, False, False, True, 0),
        (9, False, 1, (True,), 256, True, False, False, False, 2), (12, False, 1, (False,), 257, False, True, False, True, 0),
        (14, True, 2, (True, False), 300, False, False, False, False, 3), (16, False, 2, (False, False), 100, True, False, False, True, 0),
        (17, False, 0, (), 600, False, False, False, False, 1), (20, True, 0, (), 900, False, True, False, True, 0),
        (24, False, 1, (False,), 1024, False, False, False, False, 5), (25, False, 0, (), 1025, True, False, True, False, 10),
        (30, True, 2, (True, True), 500, False, False, False, True, 0), (6, False, 0, (), 90, False, False, False, True, 0)]
    rows = [fake_row("mon", "lift2", i, s[8], edit=s[9], n_gold=s[0], max_frames=s[4], n_lift=s[2], cut_at_boundary=s[3], cut_in_double=tuple(False for _ in s[3]),
                     over_cap=s[7], n_kana=s[0], boundary_overlap=s[1], near_train=s[5], romaji_mismatch=s[6]) for i, s in enumerate(spec)]
    agg = eo.aggregate(rows)
    got = {name: {k: (v["n"], v["read_k"]) for k, v in cells.items()} for name, cells in agg["by"].items()}
    want = {"band": {"<=5": (1, 1), "6-10": (3, 2), "11-16": (3, 2), "17-24": (3, 1), ">=25": (2, 1)},
            "kana6_24": {"yes": (9, 5), "no": (3, 2)}, "boundary_overlap": {"yes": (4, 3), "no": (8, 4)},
            "n_lift": {"0": (6, 4), "1": (3, 1), "2": (3, 2)}, "cut_at_boundary": {"yes": (3, 1), "no": (3, 2)}, "cut_in_double": {"no": (6, 3)},
            "max_stroke": {"<=256": (5, 4), ">256": (7, 3)}, "near_train": {"yes": (3, 1), "no": (9, 6)}, "read_in_train": {"no": (12, 7)},
            "romaji_mismatch": {"yes": (2, 2), "no": (10, 5)}, "pair": {"yes": (12, 7)}, "over_cap": {"yes": (1, 0), "no": (11, 7)}, "ctx_over": {"no": (12, 7)}}
    c.eq((agg["all"]["n"], agg["all"]["read_k"]), (12, 7), "(b) 全体：12 文のうち読みの一致 7")
    for name in want:
        c.eq(got.get(name), want[name], f"(b) ますごとの（文の数, 正解の数）：{name}")
    c.eq(sorted(got), sorted(want), "(b) 分け方の一覧")
    c.eq(list(agg["by"]["band"]), ["<=5", "6-10", "11-16", "17-24", ">=25"], "(b) 長さの帯の並び（その他は、5 かな以下と 25 かな以上に分ける）")
    gold = sum(s[0] for s in spec)
    c.ok(abs(agg["all"]["cer_micro"] - 21 / gold) < 1e-12 and gold == 185, "(b) 文字誤り率（合計）＝ 編集の数の合計 21 ÷ かなの数の合計 185")
    c.ok(abs(agg["all"]["cer_macro"] - (2 / 9 + 3 / 14 + 1 / 17 + 5 / 24 + 10 / 25) / 12) < 1e-12, "(b) 文字誤り率（文ごとの平均）")
    c.ok(abs(agg["all"]["read"] - 7 / 12) < 1e-12 and agg["all"]["read_ci"] == list(eo.wilson(7, 12)), "(b) 読みの一致の割合と Wilson の区間")
    c.ok(abs(agg["all"]["enc_cer"] - 12 / 240) < 1e-12 and agg["all"]["enc_n"] == 12, "(b) 読み取り部だけの綴りの文字誤り率（合計 ÷ 合計）")
    c.ok(all(v["ref"] for cells in agg["by"].values() for v in cells.values()) and agg["all"]["ref"], "(b) 20 文より少ないますは「参考」")
    c.ok("（参考）" in eo.read_text(agg["all"]) and "7/12" in eo.read_text(agg["all"]), f"(b) 表の文字にも「参考」が付く（{eo.read_text(agg['all'])}）")
    big = eo.aggregate([fake_row("mon", "one", i, i % 2 == 0) for i in range(25)])
    c.ok(not big["all"]["ref"] and "（参考）" not in eo.read_text(big["all"]) and big["by"]["n_lift"]["0"]["n"] == 25 and "cut_at_boundary" in big["by"]
         and big["by"]["cut_at_boundary"] == {}, "(b) 20 文以上のますには「参考」が付かない。切っていない文は、切った位置のますに入れない")
    c.ok(eo.aggregate([])["all"] == {"n": 0, "ref": True}, "(b) 0 文でも落ちない")
    # (b) 読みの一致・文の一致・上位 3 件・暴走・文字誤り率・読み取り部だけの値を、どれも別々の値にした 5 文（項目を取り違えると、合わなくなる）
    def vrow(idx, read, surf, surf_nfc, read3, surf3, edit, n_gold, **kw):
        r = fake_row("m1", "one", idx, read, edit=edit, n_gold=n_gold, **kw)
        r.update(surf=surf, surf_nfc=surf_nfc, read3=read3, surf3=surf3)
        return r
    rows5 = [vrow(0, True, True, True, True, True, 0, 10), vrow(1, False, False, True, True, False, 2, 8), vrow(2, True, False, False, True, True, 0, 12),
             vrow(3, False, False, False, False, False, 5, 5), vrow(4, False, False, False, False, False, 10, 10, ctx_over=True)]
    rows5[3]["runaway"] = True
    for r, (e_, ej, sc_) in zip(rows5, [(0, 1, -1.0), (2, 0, -5.0), (4, 4, -2.0), (1, 2, -3.0), (0, 1, -0.5)]):
        r["enc"] = {"greedy": [], "edit": e_, "n_keys": 20, "all_exact": e_ == 0, "edit_joined": ej, "n_keys_joined": 18, "ctc_score": sc_}
    c5 = eo.cell(rows5)
    want5 = {"n": 5, "read_k": 2, "read": 2 / 5, "surf_k": 1, "surf": 1 / 5, "surf_nfc": 2 / 5, "read3": 3 / 5, "surf3": 2 / 5, "cer_micro": 17 / 45,
             "cer_macro": (0 + 2 / 8 + 0 + 1 + 1) / 5, "runaway": 1, "enc_n": 5, "enc_cer": 7 / 100, "enc_cer_joined": 8 / 90, "enc_all_exact": 2 / 5, "enc_ctc_median": -2.0}
    c.ok(all(abs(c5[k] - w) < 1e-12 for k, w in want5.items()),
         f"(b) 別々の値の 5 文：読み 2/5、文 1/5（NFC 2/5）、上位 3 件 読み 3/5・文 2/5、文字誤り率 合計 17/45・文ごとの平均 0.45、暴走 1、"
         f"読み取り部だけ 7/100（つないだ値 8/90）（{ {k: c5[k] for k in want5 if abs(c5[k] - want5[k]) >= 1e-12} }）")
    by5 = eo.aggregate(rows5)["by"]["ctx_over"]
    c.eq({k: (v["n"], v["read_k"]) for k, v in by5.items()}, {"yes": (1, 0), "no": (4, 2)}, "(b) 文脈の上限を超えた文（ctx_over）は、外されずに、不正解として数に入る")

    # (c) 比較の向き：作り物の結果 2 つ（新だけ正解 5、基準だけ正解 2、両方にある文 20、片方にしかない文 2）
    base = {i: fake_row("m1", "one", i, i < 8) for i in list(range(20)) + [150]}
    new = {i: fake_row("m1", "one", i, (i < 8 and i >= 2) or 10 <= i < 15) for i in list(range(20)) + [151]}
    v = eo.paired(base, new)
    c.eq((v["only_new"], v["only_base"], v["n"], v["n_only_base"], v["n_only_new"]), (5, 2, 20, 1, 1), "(c) 新だけ正解 5、基準だけ正解 2、突き合わせた文 20、片方にしかない文 1 つずつ")
    c.ok(abs(v["diff"] - 0.15) < 1e-12 and v["diff"] > 0 and abs(v["read_base"] - 0.40) < 1e-12 and abs(v["read_new"] - 0.55) < 1e-12 and eo.pm(v).startswith("+5／−2"),
         f"(c) 差（新 − 基準）は +15 ポイント。表の文字は「{eo.pm(v)}」")
    c.ok(abs(v["p"] - 2 * 29 / 128) < 1e-12 and v["diff_lo"] is None, "(c) p 値（McNemar）。入れ替わる文が 10 未満なので、差の区間は出ない")
    c.ok(abs(v["cer_diff"] - (2 * 2 - 5 * 2) / 200) < 1e-12 and (v["cer_lower"], v["cer_higher"]) == (5, 2), "(c) 文字誤り率（合計）の差と、下がった文／上がった文")
    rev = eo.paired(new, base)
    c.ok((rev["only_new"], rev["only_base"]) == (2, 5) and abs(rev["diff"] + 0.15) < 1e-12, "(c) 新と基準を入れ替えると、向きが逆になる")
    v2 = eo.paired(base, new, keep=lambda r: r["idx"] < 12)
    c.eq((v2["n"], v2["only_new"], v2["only_base"]), (12, 2, 2), "(c) 文を絞ると、その文だけで数える")
    # (c) 文の範囲を変えた値（variants）：かなの数と near_train で絞ると、値が変わる 10 文。0〜5 番は 12 かな、6〜9 番は 30 かな。0・1・6 番は学習用の文と近い
    b_ok, n_ok, near = {0, 1, 2, 6, 7}, {2, 3, 4, 5, 6, 8, 9}, {0, 1, 6}          # 新だけ正解：3・4・5・8・9、基準だけ正解：0・1・7
    vb = {i: fake_row("m1", "one", i, i in b_ok, edit=0 if i in b_ok else 3, n_kana=12 if i < 6 else 30, near_train=i in near) for i in range(10)}
    vn = {i: fake_row("m1", "one", i, i in n_ok, edit=0 if i in n_ok else 1, n_kana=12 if i < 6 else 30, near_train=i in near) for i in range(10)}
    vv = eo.variants(vb, vn, False, "t")
    c.eq({k: (x["n"], x["only_new"], x["only_base"], round(x["diff"], 6), round(x["cer_diff"], 6), x["cer_lower"], x["cer_higher"]) for k, x in vv.items()},
         {"all": (10, 5, 3, 0.2, -0.12, 5, 3), "kana6_24": (6, 3, 2, round(1 / 6, 6), round(-7 / 60, 6), 3, 2), "no_near_train": (7, 5, 1, round(4 / 7, 6), -0.2, 5, 1)},
         "(c) 文の範囲を変えた値：全部の文 +5／−3、6〜24 かなの文 +3／−2、学習用の文と近い文を除く +5／−1（文の数、差、文字誤り率の差、下がった／上がった文も）")
    c.ok(abs(vv["all"]["p"] - 2 * sum(math.comb(8, k) for k in range(4)) / 2 ** 8) < 1e-12 and abs(vv["kana6_24"]["p"] - 1.0) < 1e-12 and abs(vv["no_near_train"]["p"] - 2 * 7 / 64) < 1e-12,
         "(c) 範囲ごとの p（McNemar）：+5／−3 → 2×(1+8+28+56)/2⁸、+3／−2 → 1、+5／−1 → 2×(1+6)/2⁶")
    # (c) H3（読み取り部だけ）：なぞりごとの値（edit ÷ n_keys）で、下がった文／上がった文を数える。つないだ値（edit_joined）では数えない。0〜3 番は 12 かな、4・5 番は 30 かな
    def h3_rows(vals: dict) -> list:
        out_ = []
        for i, (e_, ej) in vals.items():
            r = fake_row("m1", "one", i, False, n_kana=12 if i < 4 else 30, near_train=i == 0, max_frames=600)
            r["enc"] = {"greedy": [], "edit": e_, "n_keys": 20, "all_exact": e_ == 0, "edit_joined": ej, "n_keys_joined": 20, "ctc_score": -1.0}
            out_.append(r)
        return out_
    h3_res = {"encoders": [{"sha256": "o" * 64, "rows": h3_rows({i: (2, 2) for i in range(6)})},
                           {"sha256": "w" * 64, "rows": h3_rows({0: (1, 3), 1: (1, 3), 2: (3, 1), 3: (2, 2), 4: (1, 1), 5: (1, 1)})}]}
    h3 = eo.h3_compare(h3_res, "o" * 64, "w" * 64, "m1", "one")
    c.eq({k: (x["n"], x["cer_lower"], x["cer_higher"]) for k, x in h3.items()}, {"all": (6, 4, 1), "kana6_24": (4, 2, 1), "no_near_train": (5, 3, 1)},
         "(c) H3：下がった文 4／上がった文 1（つないだ値で数えると 3／2 になる例）。6〜24 かなの文では 2／1、近い文を除くと 3／1")
    c.ok(abs(h3["all"]["p"] - 2 * 6 / 32) < 1e-12 and abs(h3["all"]["cer_base"] - 12 / 120) < 1e-12 and abs(h3["all"]["cer_new"] - 9 / 120) < 1e-12,
         "(c) H3：符号検定 p = 2×(1+5)/2⁵。綴りの文字誤り率は 12/120 → 9/120")
    c.eq([eo.h4_verdict(-0.017, 0.017, -0.05), eo.h4_verdict(-0.097, -0.043, -0.05), eo.h4_verdict(-0.077, 0.017, -0.05), eo.h4_verdict(None, None, -0.05)],
         ["落ちていない", "落ちた", "どちらとも言えない", "区間なし"], "(c) H4 の判定（落ちていない／落ちた／どちらとも言えない／区間なし）")
    c.eq([eo.h4_verdict(-0.04, -0.01, -0.05), eo.h4_verdict(-0.05, 0.0, -0.05)], ["落ちていない", "どちらとも言えない"], "(c) H4 の判定：下の端が幅より上なら「落ちていない」。ちょうど幅なら、上ではない")

    # (c)(d) compare を通す：作り物の実験 1 つ（設定は全部 plan どおり）
    plan_path = d / "os1_plan.json"
    rc, _, err = call_eo(["plan", "--out", plan_path] + PLAN_VARS)
    if not c.ok(rc == 0 and plan_path.is_file(), f"plan を作る（{rc}）{err[-500:]}"):
        return
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["_sha256"] = runlog.sha256_file(plan_path)         # 作り物の結果に、「測ったときの plan」として書く
    c.eq((plan["eval"]["sets"], plan["scope"], plan["margin"], [x["id"] for x in plan["comparisons"]]),
         (["m1", "m2"], "all", {"read": -0.05, "cer": 0.01}, ["H1", "H2", "H3", "H5", "H4a_Bboth", "H4a_Bllm", "H4b_Bllm", "H4b_Bboth"]),
         "plan：測る文の組、主な比較の文の範囲、H4 の幅、主な比較の表")
    sc = t8_scenario(plan, d / "base")
    sc["_dir"] = d / "base"

    def compare(name: str, change=None, extra=(), drop=(), sc_=None, plan_=None) -> tuple:
        argv = write_scenario(sc_ or sc, d / name, change)
        for flag in drop:                                # 引数を外す（--enc_runs など）
            k_ = argv.index(flag)
            del argv[k_:k_ + 2]
        rc, o, e = call_eo(["compare"] + argv + ["--plan", plan_ or plan_path, "--out", "t", "--out_dir", d / name] + list(extra))
        res = json.loads((d / name / "os1_compare_t.json").read_text(encoding="utf-8")) if (d / name / "os1_compare_t.json").is_file() else None
        return rc, o, e, res

    rc, o, e, res = compare("base")
    if not c.ok(rc == 0 and res is not None, f"(c) 設定がそろった作り物の実験は、compare が通る（{rc}）\n{e[-1500:]}"):
        return
    c.ok(res["settings_check"] == {"ok": True, "allow_mismatch": False, "problems": []}, f"(c) 設定の照合が通る（{res['settings_check']['problems']}）")
    main = {x["id"]: x for x in res["main"]}
    ex = sc["expect"]
    for k in ("H1", "H2", "H5"):
        v = main[k]["by_scope"]["all"]
        c.ok((v["only_new"], v["only_base"]) == ex[k] and main[k]["status"] == "主な比較" and v["n"] == 20, f"(c) {k}：+{v['only_new']}／−{v['only_base']}（期待 {ex[k]}）、突き合わせた文 {v['n']}")
    v = main["H2"]["by_scope"]["all"]
    c.ok(abs(v["diff"] - 0.15) < 1e-12 and (v["n_only_base"], v["n_only_new"]) == (1, 1) and "+5／−2" in (d / "base" / "os1_compare_t.md").read_text(encoding="utf-8"),
         "(c) H2（Bllm 対 ctrl）：差が +15 ポイント、片方にしかない文は数えない。表にも「+5／−2」と出る")
    v = main["H3"]["by_scope"]["all"]
    c.ok((v["cer_lower"], v["cer_higher"]) == ex["H3"] and abs(v["p"] - 2 * 8 / 128) < 1e-12 and v["n"] == 20 and main["H3"]["status"] == "主な比較",
         f"(c) H3（新しい読み取り部 対 今の読み取り部）：文字誤り率が下がった文 6／上がった文 1、符号検定 p = 2×(1+7)/2⁷（{v}）")
    ps = {"H1": 2 / 256, "H2": 2 * 29 / 128, "H3": 2 * 8 / 128, "H5": 0.5}
    hp = eo.holm(ps)
    c.ok(all(abs(main[k]["p"] - ps[k]) < 1e-12 and abs(main[k]["p_holm"] - hp[k]) < 1e-12 and main[k]["holm_complete"] for k in ps),
         f"(c) H1・H2・H3・H5 の p 値と、Holm の補正をした値（{ {k: round(main[k]['p_holm'], 4) for k in ps} }）")
    m1s, m2s, ok = set(sc["m1"]), set(sc["m2"]), sc["chunk_ok"]
    for k, (new_r, base_r) in {"H4a_Bllm": ("Bllm", "A"), "H4a_Bboth": ("Bboth", "A"), "H4b_Bllm": ("Bllm", "ctrl"), "H4b_Bboth": ("Bboth", "ctlnew")}.items():
        v = main[k]["by_scope"]["all"]
        c.ok((v["only_new"], v["only_base"], main[k]["verdict"]) == ex[k] and v["n"] == 400, f"(c) {k}：+{v['only_new']}／−{v['only_base']}、判定「{main[k]['verdict']}」（期待 {ex[k]}）")
        by = main[k]["by_set"]
        hand = {s: (len((ok[new_r] - ok[base_r]) & idx), len((ok[base_r] - ok[new_r]) & idx)) for s, idx in (("m1", m1s), ("m2", m2s))}
        c.ok(sorted(by) == ["m1", "m2"] and all((by[s]["all"]["only_new"], by[s]["all"]["only_base"]) == hand[s] and by[s]["all"]["n"] == 200 and "verdict" in by[s] for s in hand),
             f"(c) {k}：m1 と m2 を分けた値が出る（{hand}）")
    c.ok(main["H4a_Bllm"]["by_scope"]["all"]["diff_lo"] > -0.05 and main["H4a_Bboth"]["by_scope"]["all"]["diff_hi"] < 0
         and main["H4b_Bllm"]["by_scope"]["all"]["diff_lo"] < -0.05 < 0 < main["H4b_Bllm"]["by_scope"]["all"]["diff_hi"], "(c) H4 の 3 通りの区間が、作ったとおり")
    posthoc = [x for x in res["models"] if (x["new"], x["base"], x["cond"]) == ("B0", "A", "one")]
    planned = [x for x in res["models"] if (x["new"], x["base"], x["cond"]) == ("Bboth", "A", "one")]
    c.ok(len(posthoc) == 1 and posthoc[0]["status"] == "事後" and len(planned) == 1 and planned[0]["status"] == "主な比較", "(c) plan の表にない比較（B0 対 A）には「事後」の印が付く")
    conds = [x for x in res["conds"] if x["run"] == "Bllm" and x["set"] == "m1" and (x["new"], x["base"]) == ("one", "chunk")]
    c.ok(len(conds) == 1 and conds[0]["by_scope"]["all"]["n"] == 21 and "no_romaji_mismatch" in conds[0]["by_scope"], "(c) 条件どうし（one 対 chunk）も出る。綴りが食い違う文を除いた値も並ぶ")
    # 条件どうしの向き：新が one、基準が chunk。Bllm の m1 の 21 文で、one だけ正解 4（2〜5 番）、chunk だけ正解 8（8・9・15〜19 番と、one にしかない 150 番）
    oi, oo, co = set(sc["one_idx"]["Bllm"]), sc["one_ok"]["Bllm"], ok["Bllm"]
    hand = (len((oo & oi) - co), len((co & oi) - oo))
    v = conds[0]["by_scope"]["all"] if conds else {}
    c.ok(hand == (4, 8) and (v.get("only_new"), v.get("only_base")) == hand and conds[0]["mismatch"] is False and conds[0]["offplan"] is False,
         f"(c) 条件どうしの向き（新 one 対 基準 chunk）：+4／−8（{v.get('only_new')}／{v.get('only_base')}）。設定の印（mismatch・offplan）の欄がある")

    # モデルどうしの向きと扱い：plan の表にある組は、plan の向き（新 対 基準）で 1 行だけ出る。「主な比較」は、向き・条件・組が plan の表の行と合うものだけ
    def model_rows(res_: dict, new_r: str, base_r: str, cond: str, set_: str = "m1") -> list:
        return [x for x in res_["models"] if (x["new"], x["base"], x["cond"], x["set"]) == (new_r, base_r, cond, set_)]

    def plus_minus(x: dict) -> tuple:
        return (x["by_scope"]["all"]["only_new"], x["by_scope"]["all"]["only_base"])
    for new_r, base_r, want_pm, want_ids in (("Bllm", "ctrl", (5, 2), ["H2"]), ("Bboth", "ctlnew", (2, 0), ["H5"]), ("Bboth", "A", (8, 0), ["H1"])):
        x = model_rows(res, new_r, base_r, "one")
        c.ok(len(x) == 1 and plus_minus(x[0]) == want_pm and x[0]["status"] == "主な比較" and x[0]["plan_ids"] == want_ids and not model_rows(res, base_r, new_r, "one"),
             f"(c) モデルどうし：{new_r} 対 {base_r}（one）は、plan の向きで +{want_pm[0]}／−{want_pm[1]}、「主な比較」（{want_ids[0]}）。逆向きの行はない")
    x = model_rows(res, "Bboth", "B0", "one")
    c.ok(len(x) == 1 and plus_minus(x[0]) == (8, 0) and x[0]["status"] == "事後" and x[0]["plan_ids"] == [] and not model_rows(res, "B0", "Bboth", "one"),
         "(c) モデルどうし：plan の表にない組（Bboth 対 B0）は、役の並びで前が基準・後が新。+8／−0 で「事後」")
    x = model_rows(res, "Bllm", "ctrl", "chunk", "m2")
    hand = (len((ok["Bllm"] - ok["ctrl"]) & m2s), len((ok["ctrl"] - ok["Bllm"]) & m2s))
    c.ok(len(x) == 1 and plus_minus(x[0]) == hand and x[0]["status"] == "主な比較" and x[0]["plan_ids"] == ["H4b_Bllm"] and hand[0] + hand[1] > 0 and hand[0] != hand[1],
         f"(c) モデルどうし：Bllm 対 ctrl（chunk、m2）も plan の向き（{hand}）。H4b_Bllm の組（m1＋m2）に入っているので「主な比較」")
    def add_m2_one(s, names):                            # H1 は m1 だけの比較。m2 にも one の値を足してみる
        m2_20 = sc["m2"][:20]
        for r_, okset in (("A", set(m2_20[:4])), ("Bboth", set(m2_20[:12]))):
            s["runs"][r_]["rows"] += [fake_row("m2", "one", i, i in okset, max_frames=600) for i in m2_20]
            s["runs"][r_]["sets"]["m2"]["conds"].append("one")
    rc, o, e, r2 = compare("m2one", add_m2_one)
    x1, x2 = (model_rows(r2, "Bboth", "A", "one", s_) if r2 else [] for s_ in ("m1", "m2"))
    c.ok(rc == 0 and len(x1) == 1 and x1[0]["status"] == "主な比較" and len(x2) == 1 and plus_minus(x2[0]) == (8, 0) and x2[0]["status"] == "事後" and x2[0]["plan_ids"] == [],
         "(c) モデルどうし：plan の表の組（H1 は m1 だけ）に入っていない組（m2 の one）は、同じモデルの組み合わせでも「事後」")
    md_base = (d / "base" / "os1_compare_t.md").read_text(encoding="utf-8")
    c.ok("| Bllm 対 ctrl | m1 | one | 20 |" in md_base and "| ctrl 対 Bllm |" not in md_base and "| ctlnew 対 Bboth |" not in md_base and "主な比較（H2）" in md_base,
         "(c) 表（.md）の「モデルどうし」も plan の向き（Bllm 対 ctrl）。逆向きの行（ctrl 対 Bllm）はない")
    # H4 の、文字誤り率の側の判定（差の区間の上の端が +0.01 より下なら「落ちていない」、下の端が 0 より上なら「落ちた」）
    c.eq({k: main[k]["verdict_cer"] for k in ("H4a_Bllm", "H4a_Bboth", "H4b_Bllm", "H4b_Bboth")},
         {"H4a_Bllm": "落ちていない", "H4a_Bboth": "落ちた", "H4b_Bllm": "どちらとも言えない", "H4b_Bboth": "落ちていない"}, "(c) H4 の文字誤り率の判定（4 通り）")
    v = main["H4a_Bboth"]["by_scope"]["all"]
    c.ok(abs(v["cer_diff"] - (30 - 2) * 2 / 4000) < 1e-12 and 0 < v["cer_diff_lo"] < v["cer_diff"] < v["cer_diff_hi"] and all("common_alpha" not in x for x in res["main"]),
         "(c) H4a_Bboth の文字誤り率（合計）の差は (30 − 2)×2 ÷ 4000 = +0.014 で、区間は 0 より上。--also_alpha のない結果には、共通の α の欄は出ない")

    # (c) 共通の α（--also_alpha）：Bboth の one は選ばれた α が 0.3（主の値は 12 文正解）。共通の α（0.5）で測り直した値は、正解が先頭 6 文だけ。A・ctlnew は選ばれた α が 0.5
    def with_also(s, names):
        for x in s["runs"]["Bboth"]["rows"]:
            if x["cond"] == "one":
                x["alpha"] = 0.3
        s["runs"]["Bboth"]["rows"] += [fake_row("m1", "one", i, i in set(c20_[:6]), max_frames=600, alpha=0.5, kind="also") for i in c20_]
        s["runs"]["Bboth"]["also_alpha"] = {"alpha": 0.5, "set": "m1", "conds": {}}
        s["runs"]["A"]["also_alpha"] = {"alpha": 0.5, "set": "m1", "conds": {"one": "same"}}
    c20_ = sc["m1"][:20]
    rc, o, e, ra = compare("also", with_also)
    if c.ok(rc == 0 and ra is not None, f"(c) 共通の α の値を持つ結果も、compare が通る（{rc}）{e[-500:]}"):
        ma = {x["id"]: x for x in ra["main"]}
        x = model_rows(ra, "Bboth", "A", "one")
        ca = x[0].get("common_alpha", {}) if x else {}
        c.ok(len(x) == 1 and plus_minus(x[0]) == (8, 0) and (ca.get("only_new"), ca.get("only_base"), ca.get("alpha"), ca.get("sets")) == (2, 0, 0.5, ["m1"]),
             f"(c) モデルどうし（Bboth 対 A、one）：そのモデルの α では +8／−0、共通の α では +2／−0（{ca.get('only_new')}／{ca.get('only_base')}）")
        ca1, ca5, ca4 = (ma[k].get("common_alpha", {}) for k in ("H1", "H5", "H4a_Bboth"))
        c.ok((ca1.get("only_new"), ca1.get("only_base"), ca1.get("alpha"), ca1.get("sets"), ca1.get("scope"), ca1.get("n")) == (2, 0, 0.5, ["m1"], "all", 20)
             and (ma["H1"]["by_scope"]["all"]["only_new"], ma["H1"]["by_scope"]["all"]["only_base"]) == (8, 0) and abs(ma["H1"]["p"] - 2 / 256) < 1e-12,
             f"(c) 主な比較 H1 にも、共通の α の値（+2／−0）が並ぶ。主な値（+8／−0）と p は、そのモデルの α の値のまま（{ca1.get('only_new')}／{ca1.get('only_base')}）")
        c.ok((ca5.get("only_new"), ca5.get("only_base")) == (0, 4) and (ca4.get("only_new"), ca4.get("only_base"), ca4.get("sets")) == (2, 30, ["m1", "m2"]) and "common_alpha" not in ma["H2"],
             "(c) 共通の α：H5（Bboth 対 ctlnew）は +0／−4（ctlnew は、選ばれた α が共通の α と同じなので主の値を使う）。H4a は値のある組だけ。--also_alpha のない組（H2）には出ない")
        md_a = (d / "also" / "os1_compare_t.md").read_text(encoding="utf-8")
        c.ok("+2／−0（p=0.5000）、20 文（α=0.5、m1）" in md_a and "共通の α=0.5（m1+m2。参考）" in md_a, "(c) 表（.md）の主な比較と H4 にも、共通の α の値が出る")

    # (c) 主な比較の文の範囲（plan の scope）が kana6_24 のとき：主な p・判定・画面の表示は、6〜24 かなの文だけの値
    plan_k_path = d / "os1_plan_k.json"
    rc, _, err = call_eo(["plan", "--out", plan_k_path, "--tag", "k", "--scope", "kana6_24"] + PLAN_VARS)
    if c.ok(rc == 0 and plan_k_path.is_file(), f"plan --scope kana6_24 を作る（{rc}）{err[-300:]}"):
        plan_k = json.loads(plan_k_path.read_text(encoding="utf-8"))
        plan_k["_sha256"] = runlog.sha256_file(plan_k_path)
        sck = t8_scenario(plan_k, d / "base_k")
        sck["_dir"] = d / "base_k"
        long_chunk = set(sorted(sck["chunk_ok"]["ctrl"] - sck["chunk_ok"]["Bllm"])[:12])      # Bllm 対 ctrl（chunk）で「基準だけ正解」の 52 文のうち 12 文

        def long_kana(s, names):                         # one の 10 番から後ろと、chunk の 12 文を、30 かな（範囲の外）にする
            for r in s["runs"].values():
                for x in r["rows"]:
                    if (x["cond"] == "one" and x["idx"] >= 10) or (x["cond"] == "chunk" and x["idx"] in long_chunk):
                        x["info"].update(n_kana=30, band="other", kana6_24=False)
        rc, o, e, rk = compare("scope_k", long_kana, sc_=sck, plan_=plan_k_path)
        if c.ok(rc == 0 and rk is not None and rk["scope"] == "kana6_24" and rk["other_scope"] == "all", f"(c) scope が kana6_24 の plan でも、compare が通る（{rc}）{e[-500:]}"):
            mk = {x["id"]: x for x in rk["main"]}
            got = {k: tuple((mk[k]["by_scope"][w]["n"], mk[k]["by_scope"][w]["only_new"], mk[k]["by_scope"][w]["only_base"]) for w in ("all", "kana6_24")) for k in ("H1", "H2", "H4b_Bllm")}
            c.eq(got, {"H1": ((20, 8, 0), (10, 6, 0)), "H2": ((20, 5, 2), (10, 0, 2)), "H4b_Bllm": ((400, 40, 52), (388, 40, 40))},
                 "(c) scope=kana6_24：全部の文と 6〜24 かなの文の（文の数, +a, −b）。H1 +8／−0 → +6／−0、H2 +5／−2 → +0／−2、H4b_Bllm +40／−52 → +40／−40")
            c.ok(abs(mk["H1"]["p"] - 2 / 64) < 1e-12 and abs(mk["H2"]["p"] - 0.5) < 1e-12 and abs(mk["H1"]["by_scope"]["all"]["p"] - 2 / 256) < 1e-12,
                 f"(c) scope=kana6_24：主な p は 6〜24 かなの文の値（H1 2/2⁶、H2 0.5）。全部の文の p（H1 2/2⁸）ではない（{mk['H1']['p']}, {mk['H2']['p']}）")
            lo_k = -1.959963984540054 * math.sqrt(80) / 388
            vk = mk["H4b_Bllm"]["by_scope"]["kana6_24"]
            c.ok(mk["H4b_Bllm"]["verdict"] == "落ちていない" and abs(vk["diff_lo"] - lo_k) < 1e-12 and -0.05 < lo_k
                 and eo.h4_verdict(mk["H4b_Bllm"]["by_scope"]["all"]["diff_lo"], mk["H4b_Bllm"]["by_scope"]["all"]["diff_hi"], -0.05) == "どちらとも言えない",
                 f"(c) scope=kana6_24：H4b_Bllm の判定は、6〜24 かなの文の区間（下の端 {100 * lo_k:.2f} ポイント）で「落ちていない」。全部の文なら「どちらとも言えない」（{mk['H4b_Bllm']['verdict']}）")
            c.ok("+6／−0、p=0.0312" in o and "+0／−2、p=0.5000" in o and "読みの一致（6〜24 かなの文）" in (d / "scope_k" / "os1_compare_t.md").read_text(encoding="utf-8"),
                 "(c) scope=kana6_24：画面の表示と表の見出しも、6〜24 かなの文の値")

        def all_long(s, names):                          # one の文を全部 30 かなにする（主な比較の範囲に、文が 1 つもない）
            for r in s["runs"].values():
                for x in r["rows"]:
                    if x["cond"] == "one":
                        x["info"].update(n_kana=30, band="other", kana6_24=False)
        try:
            rc, o, e, rk = compare("scope_empty", all_long, sc_=sck, plan_=plan_k_path)
        except Exception as ex:                          # noqa: BLE001
            rc, o, e, rk = f"例外 {type(ex).__name__}: {ex}", "", "", None
        mk = {x["id"]: x for x in (rk or {}).get("main", [])}
        c.ok(rc == 0 and "文がない" in o and mk["H1"]["by_scope"]["kana6_24"]["n"] == 0 and mk["H1"]["p"] is None and "p_holm" not in mk["H1"] and mk["H1"]["by_scope"]["all"]["n"] == 20,
             f"(c) 主な比較の範囲に文が 1 つもなくても、落ちない（「文がない」と表示する。p は出さない）（{rc}）")

    # (d) 止まること
    def bump_fp(s, names):
        r = next(x for x in s["runs"]["Bllm"]["rows"] if x["cond"] == "one")
        r["fp"] = "changed"
    rc, o, e, res = compare("fp", bump_fp)
    c.ok(rc == 2 and res is None and "指紋" in e, f"(d) 軌跡の指紋を 1 つ変えると止まる（終了コード {rc}）")
    rc, o, e, res = compare("fp_allow", bump_fp, ["--allow_diff_traj"])
    c.ok(rc == 0 and {x["id"]: x for x in res["main"]}["H2"]["by_scope"]["all"]["diff_traj"] == 1 and res["allow_diff_traj"], "(d) --allow_diff_traj なら進み、軌跡が違う文の数が残る")
    mf = {x["id"]: x for x in res["main"]} if res else {}
    h2_line = [x for x in (d / "fp_allow" / "os1_compare_t.md").read_text(encoding="utf-8").splitlines() if x.startswith("| H2 ")]
    xm = model_rows(res, "Bllm", "ctrl", "one") if res else []
    c.ok(rc == 0 and mf["H2"]["status"] == "事後" and mf["H2"]["diff_traj"] == 1 and not mf["H2"]["planned"] and mf["H1"]["status"] == "主な比較" and mf["H1"]["diff_traj"] == 0
         and len(h2_line) == 1 and "事後・軌跡が違う文 1" in h2_line[0] and len(xm) == 1 and xm[0]["status"] == "事後",
         "(d) --allow_diff_traj で進めた比較のうち、軌跡が違う文のあるもの（H2）は「事後」になり、主な比較の表のその行に「軌跡が違う文 1」と出る。ほか（H1）はそのまま")

    def bump_steps(s, names):
        s["runs"]["ctrl"]["train"]["args"]["steps"] += 1
    rc, o, e, res = compare("steps", bump_steps)
    c.ok(rc == 2 and res is None and "ctrl" in e and "更新数" in e, f"(d) train の欄の steps を片方だけ変えると、plan との照合で終了コード 2（{rc}）")
    rc, o, e, res = compare("steps_allow", bump_steps, ["--allow_mismatch"])
    mm = {x["id"]: x for x in res["main"]} if res else {}
    c.ok(rc == 0 and mm["H2"]["mismatch"] and mm["H2"]["status"] == "事後" and mm["H4b_Bllm"]["status"] == "事後" and not mm["H1"]["mismatch"] and mm["H1"]["status"] == "主な比較"
         and not res["settings_check"]["ok"] and "設定が違う" in (d / "steps_allow" / "os1_compare_t.md").read_text(encoding="utf-8"),
         "(d) --allow_mismatch なら進み、関わる比較（H2・H4b）に「設定が違う」の印が付いて「事後」になる。関わらない比較（H1）はそのまま")
    cm = {x["run"]: x["mismatch"] for x in (res or {}).get("conds", [])}
    c.ok(cm.get("ctrl") is True and cm.get("A") is False and cm.get("Bboth") is False, f"(d) 条件どうしの表にも、設定が違う結果（ctrl）の行に印が付く。関わらない結果（A・Bboth）には付かない（{cm}）")

    def cases():
        yield "保存された更新数が予定より少ない", lambda s, n: s["runs"]["Bllm"]["train"].update(step=s["runs"]["Bllm"]["train"]["step"] - 1), "保存された更新数"
        yield "種が違う", lambda s, n: s["runs"]["Bboth"]["train"]["args"].update(seed=2), "--seed"
        yield "形の割合が違う", lambda s, n: s["runs"]["ctrl"]["train"]["args"].update(forms="one:0.1,chunk:0.9"), "形の割合"
        yield "--init が _fix でない", lambda s, n: s["runs"]["Bllm"]["train"]["files"]["init"].update(sha256="0" * 64), "--init"
        yield "--save last でない", lambda s, n: s["runs"]["ctlnew"]["train"]["args"].update(save="best"), "--save"
        yield "B0 と Bboth の読み取り部の sha256 が違う", lambda s, n: s["runs"]["B0"]["encoder"].update(sha256="m" * 64), "そろっていない"
        yield "A の読み取り部が今の読み取り部でない", lambda s, n: s["runs"]["A"]["encoder"].update(sha256="m" * 64), "今の読み取り部"
        yield "A の重みが _fix でない", lambda s, n: s["runs"]["A"]["ckpt"].update(sha256="m" * 64), "_fix"
        yield "評価の設定（ビーム幅）が plan と違う", lambda s, n: s["runs"]["Bllm"]["settings"].update(beams=4), "beams"
        yield "評価の設定（軌跡の種）が plan と違う", lambda s, n: s["runs"]["A"]["settings"].update(seed=1), "seed"
        yield "plan と違う設定で測った結果（--offplan）を役として渡す", lambda s, n: s["runs"]["A"].update(offplan=True, offplan_diffs=["seed"]), "offplan"
        yield "H2 の 2 つの学習の引数が、形と名前のほかにも違う", lambda s, n: [s["runs"][r]["train"]["args"].update(eval_every=q) for r, q in (("Bllm", 250), ("ctrl", 500))], "eval_every"
        yield "新しい読み取り部の更新数が plan と違う", lambda s, n: s["enc_manifest"]["args"].update(steps=1), "新しい読み取り部"
        yield "新しい読み取り部の初期値が enc_en_mix でない", lambda s, n: s["enc_manifest"]["files"]["init"].update(sha256="0" * 64), "enc_en_mix"
        yield "P01 の追加学習の実データが 217 件でない", lambda s, n: s["finetune"].update(n_train=216), "実データの件数"
        yield "P01 の追加学習のステップ数が違う", lambda s, n: s["finetune"].update(steps=100), "ステップ数"
        yield "選ばれた読み取り部が、評価に使ったものと違う", lambda s, n: s["choice"].update(chosen_sha256="q" * 64), "選ばれた新しい読み取り部"
        yield "結果を測ったときの plan が、渡された plan と違う", lambda s, n: s["runs"]["Bboth"]["plan"].update(sha256="0" * 64), "作ったときの plan が、渡された plan と違う"
        yield "plan なしで測った結果を、役として渡す", lambda s, n: s["runs"]["A"].update(plan=None), "plan なしで作った結果"
        yield "読み取り部だけの評価を測ったときの plan が違う", lambda s, n: s["enc_res"]["plan"].update(sha256="0" * 64), "enc_runs: 作ったときの plan"
        yield "選んだ記録を作ったときの plan が違う", lambda s, n: s["choice"]["plan"].update(sha256="0" * 64), "選んだ記録"
        yield "--check_against が食い違った結果（印）", lambda s, n: s["runs"]["A"].update(mismatch=True), "_MISMATCH"
        yield "--check_against が食い違った結果（名前）", lambda s, n: n.update(A="os1_eval_A_MISMATCH.json"), "_MISMATCH"
    for k, (label, change, word) in enumerate(cases()):
        rc, o, e, res = compare(f"bad{k}", change)
        c.ok(rc == 2 and res is None and word in e, f"(d) {label} → 止まる（終了コード {rc}、知らせに「{word}」: {word in e}）")

    # 測ったあとに作った別の plan（幅 12 ポイント）を渡しても、「主な比較」にならない（幅・範囲・主な比較の表は、測る前の plan のもの）
    plan_after = d / "os1_plan_after.json"
    rc0, _, _ = call_eo(["plan", "--out", plan_after, "--tag", "after", "--margin", 12] + PLAN_VARS)
    rc, o, e, res = compare("plan_after", plan_=plan_after)
    c.ok(rc0 == 0 and rc == 2 and res is None and e.count("作ったときの plan が、渡された plan と違う") == 8,
         f"(d) 測ったあとに作った別の plan（--margin 12）を渡すと止まる（終了コード {rc}。6 つの結果・読み取り部だけの評価・選んだ記録の 8 つが食い違う: {e.count('作ったときの plan が、渡された plan と違う')}）")
    rc, o, e, res = compare("plan_after_allow", extra=["--allow_mismatch"], plan_=plan_after)
    c.ok(rc == 0 and res is not None and all(x["status"] == "事後" and x["mismatch"] for x in res["main"]) and not res["settings_check"]["ok"]
         and all(x["status"] == "事後" for x in res["models"]),
         "(d) --allow_mismatch で進めても、別の plan で測った結果の比較は、どれも「事後」（「主な比較」は 1 つもない）")

    # 新しい読み取り部の学習の記録は、--enc_runs を渡さなくても照合する（新しい読み取り部を使う役 B0・Bboth・ctlnew があるとき）
    def enc_steps(s, names):
        s["enc_manifest"]["args"].update(steps=1)
    rc, o, e, res = compare("noenc", enc_steps, drop=["--enc_runs"])
    c.ok(rc == 2 and res is None and "新しい読み取り部: 更新数" in e, f"(d) 新しい読み取り部の更新数が plan と違えば、--enc_runs がなくても止まる（終了コード {rc}）")
    rc, o, e, res = compare("noenc_allow", enc_steps, ["--allow_mismatch"], drop=["--enc_runs"])
    mm = {x["id"]: x for x in res["main"]} if res else {}
    c.ok(rc == 0 and all(mm[k]["status"] == "事後" and mm[k]["mismatch"] for k in ("H1", "H5", "H4a_Bboth", "H4b_Bboth")) and all(mm[k]["status"] == "主な比較" for k in ("H2", "H4a_Bllm", "H4b_Bllm"))
         and "missing" in mm["H3"], "(d) --allow_mismatch で進めると、新しい読み取り部を使う役の比較（H1・H5・H4a_Bboth・H4b_Bboth）が「事後」。今の読み取り部だけの比較（H2）はそのまま")
    rc, o, e, res = compare("noenc_ok", drop=["--enc_runs"])
    mm = {x["id"]: x for x in res["main"]} if res else {}
    c.ok(rc == 0 and res["settings_check"]["ok"] and mm["H1"]["status"] == "主な比較" and "missing" in mm["H3"], "(d) 記録が plan どおりなら、--enc_runs がなくても通る（H3 だけ「結果がない」）")

    def as_other(s, names):                              # 役の名前でない結果（plan と違う設定の印つき）は、照合せずに「事後」で比べる
        s["runs"]["Aseed2"] = json.loads(json.dumps(s["runs"]["A"]))
        s["runs"]["Aseed2"].update(offplan=True, offplan_diffs=["seed"])
        names["Aseed2"] = "os1_eval_A_seed2.json"
    rc, o, e, res = compare("other", as_other)
    x = [m for m in (res or {}).get("models", []) if (m["new"], m["base"], m["cond"]) == ("Aseed2", "A", "one")]
    c.ok(rc == 0 and len(x) == 1 and x[0]["status"] == "事後" and x[0]["offplan"] and x[0]["by_scope"]["all"]["only_new"] == 0, "(d) 役の名前でない結果（--offplan の印つき）は、止めずに「事後」として比べる")
    co_ = {x["run"]: x["offplan"] for x in (res or {}).get("conds", [])}
    c.ok(co_.get("Aseed2") is True and co_.get("A") is False and "plan と違う設定" in (d / "other" / "os1_compare_t.md").read_text(encoding="utf-8").split("## 条件どうし")[1],
         "(d) 条件どうしの表にも、plan と違う設定で測った結果（Aseed2）の行に印が付く")
    two = ["--runs", f"A={d / 'again' / 'os1_eval_A.json'},Bllm={d / 'again' / 'os1_eval_Bllm.json'}", "--plan", plan_path, "--out_dir", d / "again"]
    rc, o, e = call_eo(["compare"] + write_scenario(sc, d / "again") + ["--plan", plan_path, "--out", "t", "--out_dir", d / "again"])
    rc2, _, e2 = call_eo(["compare"] + two + ["--out", "t"])
    c.ok(rc == 0 and rc2 == 2 and "同じ名前の出力がある" in e2, "(d) 同じ名前の出力があれば、始める前に止まる")
    rc, _, e = call_eo(["compare"] + two + ["--out", "part"])
    part = json.loads((d / "again" / "os1_compare_part.json").read_text(encoding="utf-8")) if rc == 0 else {"main": []}
    pm_ = {x["id"]: x for x in part["main"]}
    c.ok(rc == 0 and "missing" in pm_["H1"] and "by_scope" in pm_["H4a_Bllm"] and "p_holm" not in pm_["H1"], "(d) 結果がある分だけで比べられる（ない比較は「結果がない」と書く）")
    # Holm の補正：主な比較がそろっていないとき（H1 だけ）は、ある分だけで補正して、「そろっていない」の印を付ける
    rc, _, e = call_eo(["compare", "--runs", f"A={d / 'again' / 'os1_eval_A.json'},Bboth={d / 'again' / 'os1_eval_Bboth.json'}", "--enc_choice", d / "again" / "os1_enc_choice.json",
                        "--plan", plan_path, "--out", "holm1", "--out_dir", d / "again"])
    h1 = {x["id"]: x for x in json.loads((d / "again" / "os1_compare_holm1.json").read_text(encoding="utf-8"))["main"]}["H1"] if rc == 0 else {}
    c.ok(rc == 0 and abs(h1["p"] - 2 / 256) < 1e-12 and abs(h1["p_holm"] - 2 / 256) < 1e-12 and h1["holm_complete"] is False and h1["status"] == "主な比較"
         and "（そろっていない）" in (d / "again" / "os1_compare_holm1.md").read_text(encoding="utf-8") and "（そろっていない）" not in md_base,
         f"(d) Holm の補正：H1 しかないときは p のまま（×1）で、「そろっていない」の印が付く。4 つそろった表には付かない（{rc}）{e[-300:]}")

    # compare は torch も transformers も読み込まない（別のプロセスで確かめる）
    argv = [str(a) for a in ["compare"] + write_scenario(sc, d / "light") + ["--plan", plan_path, "--out", "t", "--out_dir", d / "light"]]
    code = "import sys, json; sys.dont_write_bytecode = True; import eval_onestroke as eo; rc = eo.main(json.loads(sys.argv[1])); print('LOADED', rc, 'torch' in sys.modules, 'transformers' in sys.modules)"
    r = subprocess.run([sys.executable, "-B", "-c", code, json.dumps(argv)], cwd=str(HERE), capture_output=True, text=True, timeout=600)
    c.ok("LOADED 0 False False" in r.stdout, f"compare は torch も transformers も読み込まない（{r.stdout.strip().splitlines()[-1:] or r.stderr[-300:]}）")

    # 文脈の上限を超える項目は、復号せずに不正解に数える（作り物の復号で確かめる）
    seen = []

    def fake_decode(model, tok, device, triples, a, beams):
        seen.append((len(triples), a, beams))
        return [{"pred_reading": gr, "pred": gs, "cands": [gs], "read": True, "surf": True, "cer": 0.0, "read3": True, "surf3": True} for _, gr, gs in triples]
    its = [{"feats": [k], "gold_r": f"ヨミ{k}", "gold_s": f"文{k}", "ctx_over": k in (1, 3)} for k in range(5)]
    got = eo.decode_items(fake_decode, None, None, "cpu", its, 0.5, 8)
    c.ok(seen == [(3, 0.5, 8)] and [g is None for g in got] == [False, True, False, True, False] and [g["pred"] for g in got if g] == ["文0", "文2", "文4"],
         "文脈の上限を超える項目（ctx_over）は復号に回さない。残りは、もとの並びのまま返る")
    f0, f1 = eo.decoded_fields(None, "アイウエオ", "文"), eo.decoded_fields(got[0], "ヨミ0", "文0")
    c.ok((f0["read"], f0["surf"], f0["read3"], f0["surf3"], f0["edit"], f0["n_gold"], f0["cer"], f0["decoded"], f0["runaway"]) == (False, False, False, False, 5, 5, 1.0, False, False)
         and (f1["read"], f1["surf"], f1["edit"], f1["decoded"]) == (True, True, 0, True), "復号しなかった項目は、不正解（編集の数 ＝ 正解のかなの数）に数える")
    f2 = eo.decoded_fields({"pred_reading": "アイウエオカキク", "pred": "x", "cands": ["x"], "read3": False, "surf3": False}, "アイウエオ", "文")
    f3 = eo.decoded_fields({"pred_reading": "アイウエオカキ", "pred": "か\u3099", "cands": [], "read3": False, "surf3": False}, "アイウエオ", "が")
    c.ok(f2["runaway"] and f2["edit"] == 3 and not f3["runaway"] and not f3["surf"] and f3["surf_nfc"], "暴走は、出した読みが正解の 1.5 倍を超えたとき（8/5 は暴走、7/5 は違う）。文の一致は NFC にそろえた値も出す")

    # (e) α の決まり
    def table(vals: dict):
        calls = []

        def measure(a):
            calls.append(float(a))
            return {"read": vals[float(a)][0], "cer": vals[float(a)][1], "n": 100}
        return measure, calls
    alphas, ext = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0], [1.5, 2.0]
    m, calls = table({0.0: (0.5, 0.1), 0.1: (0.5, 0.1), 0.2: (0.5, 0.1), 0.3: (0.6, 0.1), 0.5: (0.6, 0.1), 1.0: (0.7, 0.1), 1.5: (0.65, 0.1), 2.0: (0.6, 0.1)})
    r = eo.choose_alpha(m, alphas, ext)
    c.ok(r["extended"] and calls == alphas + ext and r["chosen"] == 1.0 and not r["edge"] and r["candidates"] == alphas + ext, "(e) 端（1.0）が最良なら、1.5・2.0 を足して選び直す（足しても 1.0 が最良なら 1.0）")
    m, calls = table({0.0: (0.5, 0.1), 0.1: (0.5, 0.1), 0.2: (0.5, 0.1), 0.3: (0.6, 0.1), 0.5: (0.6, 0.1), 1.0: (0.7, 0.1), 1.5: (0.75, 0.1), 2.0: (0.6, 0.1)})
    r = eo.choose_alpha(m, alphas, ext)
    c.ok(r["extended"] and r["chosen"] == 1.5 and not r["edge"], "(e) 足した値（1.5）が最良なら、それを選ぶ")
    m, calls = table({0.0: (0.5, 0.1), 0.1: (0.5, 0.1), 0.2: (0.5, 0.1), 0.3: (0.6, 0.1), 0.5: (0.6, 0.1), 1.0: (0.7, 0.1), 1.5: (0.75, 0.1), 2.0: (0.8, 0.1)})
    r = eo.choose_alpha(m, alphas, ext)
    c.ok(r["extended"] and r["chosen"] == 2.0 and r["edge"], "(e) 足した値でも端（2.0）が選ばれたら、そのまま使い、「端」の印を付ける")
    m, calls = table({0.0: (0.5, 0.1), 0.1: (0.5, 0.1), 0.2: (0.5, 0.1), 0.3: (0.7, 0.1), 0.5: (0.6, 0.1), 1.0: (0.6, 0.1)})
    r = eo.choose_alpha(m, alphas, ext)
    c.ok(not r["extended"] and calls == alphas and r["chosen"] == 0.3 and not r["edge"], "(e) 端でなければ足さない（足した値は測らない）")
    m, calls = table({0.0: (0.5, 0.2), 0.1: (0.6, 0.1), 0.2: (0.6, 0.1), 0.3: (0.6, 0.1), 0.5: (0.6, 0.12), 1.0: (0.6, 0.12)})
    r = eo.choose_alpha(m, alphas, ext)
    c.ok(r["chosen"] == 0.1 and not r["extended"], "(e) 読みの一致も文字誤り率も同じなら、候補の並びで先のもの")
    m, calls = table({0.0: (0.6, 0.2), 0.1: (0.6, 0.1), 0.2: (0.6, 0.05), 0.3: (0.6, 0.1), 0.5: (0.5, 0.01), 1.0: (0.5, 0.01)})
    c.ok(eo.choose_alpha(m, alphas, ext)["chosen"] == 0.2, "(e) 読みの一致が同じなら、文字誤り率（文ごとの平均）が低い方")
    c.ok(eo.pick_alpha({"0.0": {"read": 0.63, "cer": 0.0547}, "0.1": {"read": 0.66, "cer": 0.0402}, "0.2": {"read": 0.66, "cer": 0.0357}, "0.3": {"read": 0.66, "cer": 0.0362},
                        "0.5": {"read": 0.66, "cer": 0.0354}, "1.0": {"read": 0.60, "cer": 0.0372}}, alphas) == 0.5, "(e) これまでの _fix の表（0.63／0.66／0.66／0.66／0.66／0.60）では、α = 0.5 が選ばれる")

    # (f) --check_against の突き合わせ
    def ref_json(alpha: float, read_test: float) -> dict:
        dev = {str(a): {"read": 0.6 + a / 10, "surf": 0.5, "cer": 0.05, "read3": 0.7, "surf3": 0.6, "n": 100} for a in (0.0, 0.3, 0.5)}
        test = {"貪欲法（これまで）": {"read": 0.1, "surf": 0.1, "cer": 0.5, "read3": 0.1, "surf3": 0.1, "n": 200},
                "ビーム探索（α=0）": {"read": 0.2, "surf": 0.2, "cer": 0.4, "read3": 0.2, "surf3": 0.2, "n": 200}}
        if alpha > 0:
            test[f"ビーム探索＋CTC（α={alpha}）"] = {"read": read_test, "surf": 0.45, "cer": 0.042, "read3": 0.72, "surf3": 0.645, "n": 200}
        return {"alpha": alpha, "synth_dev": dev, "synth_test": test}
    mine_table = {str(a): {"read": 0.6 + a / 10, "cer": 0.05, "n": 100} for a in (0.0, 0.3, 0.5)}

    def mine(k: int) -> dict:
        return {"n": 200, "read": k / 200, "surf": 0.45, "cer_macro": 0.042, "read3": 0.72, "surf3": 0.645}
    r = eo.check_against(ref_json(0.3, 0.585), mine_table, mine(117))
    c.ok(r["ok"] and r["alpha"] == 0.3 and r["label"] == "ビーム探索＋CTC（α=0.3）" and r["max_diff_sents"] == 0 and len(r["rows"]) == 4, "(f) 同じ値なら一致。突き合わせる行は、JSON の alpha（0.3）の行")
    c.ok(eo.check_against(ref_json(0.3, 0.585), mine_table, mine(115))["ok"] and eo.check_against(ref_json(0.3, 0.585), mine_table, mine(119))["ok"], "(f) 読みの一致で 2 文のずれは、一致")
    r = eo.check_against(ref_json(0.3, 0.585), mine_table, mine(114))
    c.ok(not r["ok"] and r["max_diff_sents"] == 3 and not eo.check_against(ref_json(0.3, 0.585), mine_table, mine(120))["ok"], "(f) 3 文のずれは、食い違い")
    bad_table = dict(mine_table, **{"0.5": {"read": 0.62, "cer": 0.05, "n": 100}})
    c.ok(not eo.check_against(ref_json(0.3, 0.585), bad_table, mine(117))["ok"], "(f) α の表が 3 文ずれても、食い違い")
    r = eo.check_against(ref_json(0.0, 0.2), mine_table, mine(40))
    c.ok(r["ok"] and r["label"] == "ビーム探索（α=0）", "(f) JSON の alpha が 0 なら、「ビーム探索（α=0）」の行と突き合わせる")
    r = eo.check_against(ref_json(0.3, 0.585), mine_table, dict(mine(117), n=3))
    c.ok(not r["ok"] and r["problems"], "(f) 文の数が違えば、食い違い（突き合わせられない）")
    c.ok(not eo.check_against(ref_json(0.3, 0.585), {"0.0": mine_table["0.0"]}, mine(117))["ok"], "(f) 自分の側にない α があれば、食い違い")
    jp, mp = eo.out_names(d, "eval", "A", True)
    c.ok(jp.name == "os1_eval_A_MISMATCH.json" and mp.name == "os1_eval_A_MISMATCH.md" and eo.out_names(d, "eval", "A")[0].name == "os1_eval_A.json",
         "(f) 食い違った結果の名前には _MISMATCH が付く（次の実行で「出力があるので飛ばす」にならない）")
    real = HERE / "results" / "llm_s3_small_en_mix_rw_fix_decode.json"
    if real.is_file():
        ref = json.loads(real.read_text(encoding="utf-8"))
        a, label = eo.ref_alpha_label(ref)
        c.ok(a == float(ref["alpha"]) and label in ref["synth_test"] and sorted(ref["synth_dev"]) == [eo.akey(x) for x in alphas], f"(f) これまでの _fix の結果の JSON：α = {a}、行「{label}」がある")
    c.eq(runlog.snapshot_dir(HERE / "results"), res_before, "llm/results は、前後で名前・大きさ・更新時刻が同じ")


# ---------------------------------------------------------------- T12 設定の照合（plan・guard）

def t12(c: Check, out: Path) -> None:
    import dataclasses
    import eval_encoder
    import eval_onestroke as eo
    from compare_encoders import mcnemar
    d = out / "t12"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    res_before = runlog.snapshot_dir(HERE / "results")
    tr_before = runlog.snapshot_dir(eval_encoder.TRACES, with_hash=True)

    # onestroke.py から、読み込まずに取り出した値（light）が、本物と同じ
    L = eo.light()
    c.ok(all(getattr(L, k) == getattr(osk, k) for k in eo.LIGHT_CONSTS), f"読み込まずに取り出した定数が、onestroke の値と同じ（{', '.join(eo.LIGHT_CONSTS)}）")
    c.ok(L.LiftOpts == dataclasses.asdict(osk.LiftOpts()) and L.CutOpts == dataclasses.asdict(osk.CutOpts()) and L.PauseOpts == dataclasses.asdict(osk.PauseOpts()),
         "LiftOpts・CutOpts・PauseOpts の既定の値も同じ")
    c.ok(all(L.parse_idx(s) == osk.parse_idx(s) for s in ("m1", "m2", "alpha", "mon", "spare", "m1+m2", "0:5,7", "650:750"))
         and all(L.parse_mix(s, osk.FORMS) == osk.parse_mix(s, osk.FORMS) for s in (osk.DEFAULT_FORMS, "chunk:1", "one:2,chunk:2"))
         and all(L.kana_band(n) == osk.kana_band(n) for n in range(1, 40)), "取り出した関数（parse_idx・parse_mix・kana_band）が、onestroke と同じ結果を返す")
    for fn, arg in ((L.parse_idx, "m1,m1"), (lambda s: L.parse_mix(s, osk.FORMS), "one:-1"), (lambda s: L.parse_mix(s, osk.FORMS), "nazo:1")):
        c.raises(ValueError, lambda fn=fn, arg=arg: fn(arg), f"取り出した関数も、誤った指定（{arg}）で ValueError")
    a, b = [True, False, True, False, False], [True, True, False, True, True]
    c.eq(L.mcnemar(a, b), mcnemar(a, b), "取り出した mcnemar が、compare_encoders.mcnemar と同じ値")
    c.ok(eo.norm_mix("chunk:1", osk.FORMS) == eo.norm_mix("chunk:2,one:0", osk.FORMS) and eo.norm_mix("one:0.5,chunk:0.5", osk.FORMS) != eo.norm_mix("chunk:0.5,one:0.5", osk.FORMS),
         "形の割合の比べ方：合計 1 に直して比べる。割合 0 の名前は無視する。書いた順は区別する")

    # (e) plan は、同じ名前があれば作り直さない
    P = d / "os1_plan_t12.json"
    base = ["--out", P, "--tag", "t12"] + PLAN_VARS
    rc, o, e = call_eo(["plan"] + base)
    if not c.ok(rc == 0 and P.is_file(), f"plan を作る（{rc}）{e[-500:]}"):
        return
    sha = runlog.sha256_file(P)
    rc, o, e = call_eo(["plan"] + base[:2] + ["--tag", "t12", "--K", 9] + PLAN_VARS[2:])
    c.ok(rc == 2 and runlog.sha256_file(P) == sha and "作り直さない" in e, f"(e) plan は、同じ名前があれば作り直さない（終了コード {rc}、中身はそのまま）")
    plan = json.loads(P.read_text(encoding="utf-8"))
    plan["_sha256"] = sha                                # 作り物の結果に、「測ったときの plan」として書く
    c.eq((plan["tag"], plan["core"], plan["mini"], plan["train"]["encoder"]["K"], plan["train"]["llm"]["N"], plan["train"]["llm"]["batch"], plan["train"]["llm"]["workers"]),
         ("t12", False, False, 4000, 2500, 8, 6), "plan：札、K、N、バッチ、子プロセスの数")
    c.eq((plan["train"]["encoder"]["warmup"], plan["train"]["encoder"]["p_futo"], plan["train"]["encoder"]["max_frames"], plan["train"]["encoder"]["cost"],
          plan["train"]["llm"]["warmup"], plan["train"]["llm"]["max_stroke_frames"], plan["train"]["llm"]["max_sent_frames"], plan["train"]["llm"]["save"]),
         (200, 0.5, 1024, 128 * 384 ** 2, 50, 1024, 1024, "last"), "plan：読み取り部と一体型の学習の設定")
    c.eq({k: plan["train"]["rw"][k] for k in ("train", "replay", "steps", "lr", "p_real", "batch", "seed", "workers", "n_train")},
         {"train": "words", "replay": "mix", "steps": 50, "lr": 2e-4, "p_real": 0.25, "batch": 128, "seed": 0, "workers": 4, "n_train": 217},
         "plan：P01 の追加学習の設定（enc_en_mix_rw を作ったときと同じ。実データ 217 件）")
    c.eq({r: (v["encoder"], v["forms"]) for r, v in plan["roles"].items()},
         {"A": ("old", None), "B0": ("new", None), "Bllm": ("old", osk.DEFAULT_FORMS), "ctrl": ("old", "chunk:1"), "Bboth": ("new", osk.DEFAULT_FORMS), "ctlnew": ("new", "chunk:1")},
         "plan：役ごとの読み取り部と形の割合")
    c.ok(all(plan["inputs"][k]["sha256"] == runlog.sha256_file(p) for k, p in (("fix", FIX), ("enc_rw", ENC_RW), ("enc0", HERE / "results" / "enc_en_mix.pt")))
         and plan["inputs"]["sentences_test.jsonl"]["sha256"] == runlog.sha256_file(HERE / "data" / "sentences_test.jsonl"), "plan：変えない入力（_fix・読み取り部・文のデータ）の sha256")
    ev = plan["eval"]
    c.eq((ev["sets"], ev["conds"], ev["conds_ref"], ev["conds2"], ev["seed"], ev["alphas"], ev["alpha_extend"], ev["n_alpha"], ev["beams"], ev["limit"], ev["alpha_mode"]),
         (["m1", "m2"], list(osk.FORMS), list(osk.REF_CONDS), ["chunk", "one"], osk.EVAL_SEED, [0.0, 0.1, 0.2, 0.3, 0.5, 1.0], [1.5, 2.0], 100, 8, 0, "per_mode"), "plan：評価の設定")
    c.ok(ev["lift"] == dataclasses.asdict(osk.LiftOpts()) and ev["cut"] == dataclasses.asdict(osk.CutOpts()) and ev["pause"] == dataclasses.asdict(osk.PauseOpts()), "plan：加工の値（LiftOpts・CutOpts・PauseOpts）")
    c.ok(plan["rw_rule"]["rel"] == 0.10 and plan["rw_rule"]["abs"] == 0.005 and plan["rw_rule"]["set"] == "mon" and "学習率は余弦" in plan["extend_rule"], "plan：P01 の追加学習の判定の基準と、更新数を延ばすかどうかの決まり")
    core = d / "os1_plan_core.json"
    rc, _, _ = call_eo(["plan", "--out", core, "--tag", "core", "--core"] + PLAN_VARS)
    pc = json.loads(core.read_text(encoding="utf-8")) if rc == 0 else {}
    c.ok(rc == 0 and pc["core"] and "ctlnew" not in pc["roles"] and pc["eval"]["conds_ref"] == [] and [x["id"] for x in pc["comparisons"]] == ["H1", "H2", "H3", "H4a_Bboth", "H4a_Bllm", "H4b_Bllm"],
         "plan --core：ctlnew と参考の条件がなく、主な比較は H1〜H3 と、ctlnew を使わない H4")
    mini = d / "os1_plan_mini.json"
    rc, _, _ = call_eo(["plan", "--out", mini, "--tag", "mini", "--mini", "--sets", "mon", "--K", 3, "--N", 3] + PLAN_VARS[4:])
    pm_ = json.loads(mini.read_text(encoding="utf-8")) if rc == 0 else {}
    c.ok(rc == 0 and pm_["mini"] and pm_["eval"]["sets"] == ["mon"] and (pm_["eval"]["limit"], pm_["eval"]["n_alpha"], pm_["eval"]["alphas"]) == (3, 2, [0.0, 0.5])
         and (pm_["train"]["llm"]["batch"], pm_["train"]["llm"]["workers"], pm_["train"]["encoder"]["max_batch"], pm_["train"]["encoder"]["pool_items"], pm_["train"]["rwl"]["steps"]) == (2, 0, 16, 64, 3),
         "plan --mini：小さい形の設定（3 文・α 2 値・バッチ 2・子プロセスなし）")
    rc, _, e = call_eo(["plan", "--out", d / "os1_plan_bad.json", "--mini"] + PLAN_VARS)
    c.ok(rc == 2 and not (d / "os1_plan_bad.json").exists() and "m1" in e, "plan --mini は、測る文（m1・m2）を組にすると止まる")
    rc, _, e = call_eo(["plan", "--out", d / "os1_plan_bad.json"] + PLAN_VARS[:8] + ["--forms", "nazo:1"] + PLAN_VARS[10:])
    c.ok(rc == 2 and not (d / "os1_plan_bad.json").exists(), "plan は、形の割合の書式が誤っていると止まる")

    # (a) guard vars
    gv = ["guard", "vars", "--plan", P, "--tag", "t12"]
    rc, _, e = call_eo(gv + PLAN_VARS)
    c.ok(rc == 0, f"(a) guard vars：変数が同じなら終了コード 0（{rc}）{e[-300:]}")
    rc, _, e = call_eo(gv + PLAN_VARS[:2] + ["--N", 2600] + PLAN_VARS[4:])
    c.ok(rc == 2 and "N が plan と違う" in e and "K が" not in e, f"(a) guard vars：N だけ違うと 2 で、違う項目の名前が出る（{rc}）")
    rc, _, e = call_eo(["guard", "vars", "--plan", P, "--tag", "t13"] + PLAN_VARS)
    c.ok(rc == 2 and "TAG が plan と違う" in e, f"(a) guard vars：TAG が違っても 2（{rc}）")
    for label, argv, word in (("K", ["--K", 4001] + PLAN_VARS[2:], "K"), ("学習率", PLAN_VARS[:4] + ["--lr_enc", "3e-4"] + PLAN_VARS[6:], "LR_ENC"),
                              ("形の割合", PLAN_VARS[:8] + ["--forms", "one:0.6,lift1:0.15,lift2:0.1,chunk:0.15"] + PLAN_VARS[10:], "FORMS"),
                              ("読み取り部の割合", PLAN_VARS[:10] + ["--ja_mix", "short:1"] + PLAN_VARS[12:], "JA_MIX"), ("種", PLAN_VARS[:12] + ["--seed", 2], "SEED"),
                              ("CORE", PLAN_VARS + ["--core"], "CORE"), ("MINI", PLAN_VARS + ["--mini"], "MINI"), ("SETS", PLAN_VARS + ["--sets", "m1"], "SETS")):
        rc, _, e = call_eo(gv + argv)
        c.ok(rc == 2 and f"{word} が plan と違う" in e or (rc == 2 and word in e), f"(a) guard vars：{label} が違うと止まる（{rc}）")
    rc, _, e = call_eo(gv + PLAN_VARS[:8] + ["--forms", "one:5,lift1:1.5,lift2:1,chunk:2.5"] + PLAN_VARS[10:])
    c.ok(rc == 0, "(a) guard vars：形の割合は、合計 1 に直して比べる（書き方が違っても、同じ割合なら通る）")
    rc, _, e = call_eo(["guard", "vars", "--plan", d / "no_such_plan.json", "--tag", "t12"] + PLAN_VARS)
    c.ok(rc == 2 and "ファイルがない" in e, "(a) guard vars：plan がなければ止まる")

    # (b) guard run
    old = plan["inputs"]["enc_rw"]["sha256"]

    def guard_run(role: str, obj: dict, kind: str = "--manifest", extra=()) -> tuple:
        path = d / f"g_{role}_{len(list(d.glob('g_*')))}.json"
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        rc, o, e = call_eo(["guard", "run", "--plan", P, "--role", role, kind, path] + list(extra))
        return rc, e
    man = fake_manifest(plan, "Bllm", old, "os1_llm_Bllm_s1")
    rc, e = guard_run("Bllm", man)
    c.ok(rc == 0, f"(b) guard run：役の設定と同じ manifest は通る（{rc}）{e[-300:]}")
    for label, change, word in (("steps", lambda m: m["args"].update(steps=2400), "更新数"), ("seed", lambda m: m["args"].update(seed=0), "--seed"),
                                ("forms", lambda m: m["args"].update(forms="chunk:1"), "形の割合"), ("--init の sha256", lambda m: m["files"]["init"].update(sha256="0" * 64), "--init"),
                                ("保存された更新数", lambda m: m["extra"].update(step=2250), "保存された更新数"), ("学習率", lambda m: m["args"].update(lr=3e-4), "--lr"),
                                ("バッチ", lambda m: m["args"].update(batch=4), "--batch"), ("上限", lambda m: m["args"].update(max_stroke_frames=256), "--max_stroke_frames"),
                                ("--save", lambda m: m["args"].update(save="best"), "--save"), ("読み取り部の sha256", lambda m: m["files"]["encoder"].update(sha256="0" * 64), "読み取り部")):
        m2_ = json.loads(json.dumps(man))
        change(m2_)
        rc, e = guard_run("Bllm", m2_)
        c.ok(rc == 2 and word in e, f"(b) guard run：{label} を 1 つ変えると止まる（終了コード {rc}、知らせに「{word}」: {word in e}）")
    rc, e = guard_run("ctrl", man)
    c.ok(rc == 2 and "形の割合" in e, "(b) guard run：Bllm の manifest を ctrl の役として渡すと止まる（形の割合が違う）")
    rc, e = guard_run("A", man)
    c.ok(rc == 2, "(b) guard run：学習しない役（A）に manifest を渡すと止まる")
    choice = {"schema": "os1-enc-choice-v1", "chosen": "after", "chosen_path": str(d / "nothing.pt"), "chosen_sha256": NEW_SHA}
    (d / "choice_fake.json").write_text(json.dumps(choice), encoding="utf-8")
    rc, e = guard_run("Bboth", fake_manifest(plan, "Bboth", NEW_SHA, "x"), extra=["--enc_choice", d / "choice_fake.json"])
    rc2, e2 = guard_run("Bboth", fake_manifest(plan, "Bboth", old, "x"), extra=["--enc_choice", d / "choice_fake.json"])
    c.ok(rc == 0 and rc2 == 2 and "選ばれた新しい読み取り部" in e2, "(b) guard run：新しい読み取り部を使う役は、選んだ記録の sha256 と照合する")
    res_a = fake_result(plan, "A", [fake_row("m1", "one", 0, True)], ckpt_sha=plan["inputs"]["fix"]["sha256"], enc_sha=old)
    rc, e = guard_run("A", res_a, "--eval")
    c.ok(rc == 0, f"(b) guard run：役の設定と同じ評価の結果は通る（{rc}）{e[-300:]}")
    for label, change, word in (("重みが _fix でない", lambda r: r["ckpt"].update(sha256="0" * 64), "_fix"), ("評価の設定が違う", lambda r: r["settings"].update(n_alpha=50), "n_alpha"),
                                ("参考の条件を外した", lambda r: r["settings"].update(conds_ref=[]), "conds_ref"), ("加工の値が違う", lambda r: r["settings"]["cut"].update(lo=0.3), "cut"),
                                ("--check_against が食い違った結果", lambda r: r.update(mismatch=True), "_MISMATCH"),
                                ("測ったときの plan が、この plan でない", lambda r: r["plan"].update(sha256="0" * 64), "作ったときの plan が、渡された plan と違う"),
                                ("plan なしで測った結果である", lambda r: r.update(plan=None), "plan なしで作った結果")):
        r2 = json.loads(json.dumps(res_a))
        change(r2)
        rc, e = guard_run("A", r2, "--eval")
        c.ok(rc == 2 and word in e, f"(b) guard run：評価の結果の {label} と止まる（{rc}）")
    e_ = plan["train"]["encoder"]
    enc_man = {"args": {"steps": e_["K"], "lr": e_["lr"], "warmup": 200, "sched": "cosine", "p_futo": 0.5, "ja_mix": e_["ja_mix"], "max_frames": 1024, "max_batch": 128,
                        "pool_items": 4096, "seed": 1, "workers": 6, "real": None}, "extra": {"step": e_["K"], "cost": e_["cost"]},
               "files": {"init": {"sha256": plan["inputs"]["enc0"]["sha256"]}}}
    rc, e = guard_run("enc", enc_man)
    bad_enc = json.loads(json.dumps(enc_man)); bad_enc["args"]["ja_mix"] = "short:1"
    rc2, e2 = guard_run("enc", bad_enc)
    bad_enc = json.loads(json.dumps(enc_man)); bad_enc["args"]["max_frames"] = 256
    rc3, e3 = guard_run("enc", bad_enc)
    c.ok(rc == 0 and rc2 == 2 and "ja_mix" in e2 and rc3 == 2 and "max_frames" in e3, f"(b) guard run：読み取り部の学習の記録（役 enc）も照合する（{rc}, {rc2}, {rc3}）{e[-200:]}")
    fin = json.loads((HERE / "results" / "enc_en_mix_rw_finetune.json").read_text(encoding="utf-8"))
    rc, e = guard_run("rw", {k: fin[k] for k in ("args", "n_train", "n_test", "steps")})
    rc2, e2 = guard_run("rw", {"args": fin["args"], "n_train": 300, "steps": 50})
    c.ok(rc == 0 and rc2 == 2 and "実データの件数" in e2, f"(b) guard run：P01 の追加学習の記録（役 rw）。今の enc_en_mix_rw の記録は通り、実データの件数が違うと止まる（{rc}, {rc2}）")
    # 役 rw に --before を付けると、記録の --init が、その読み取り部と同じ中身かも確かめる（前の実行の os1_enc_rw.pt を、この実行のものとして飛ばさない）
    (d / "enc_this.pt").write_bytes(b"os1_enc of this run")
    (d / "enc_prev.pt").write_bytes(b"os1_enc of a previous run")
    fin_this = {"args": dict(fin["args"], init=str(d / "enc_this.pt")), "n_train": fin["n_train"], "n_test": fin["n_test"], "steps": fin["steps"]}
    fin_prev = dict(fin_this, args=dict(fin["args"], init=str(d / "enc_prev.pt")))
    rc, e = guard_run("rw", fin_this, extra=["--before", d / "enc_this.pt"])
    rc2, e2 = guard_run("rw", fin_prev, extra=["--before", d / "enc_this.pt"])
    rc3, e3 = guard_run("rw", fin_prev)
    rc4, e4 = guard_run("rw", fin_this, extra=["--before", d / "no_such.pt"])
    c.ok(rc == 0 and rc2 == 2 and "--init の sha256" in e2 and rc3 == 0 and rc4 == 2 and "--before のファイルがない" in e4,
         f"(b) guard run：役 rw に --before を付けると、記録の --init が別の読み取り部（前の実行のもの）なら止まる。--before のファイルがなくても止まる（{rc}, {rc2}, {rc3}, {rc4}）")
    # 役 enc（読み取り部だけの評価の結果）：評価の設定と、測ったときの plan
    enc_ev = {"schema": "os1-enceval-v1", "plan": fake_plan_rec(plan), "offplan": False, "settings": {"sets": ["mon"], **{k: plan["eval"][k] for k in ("conds", "seed", "limit", "lift", "cut", "pause")}}}
    rc, e = guard_run("enc", enc_ev, "--eval")
    rc2, e2 = guard_run("enc", dict(enc_ev, plan=None), "--eval")
    rc3, e3 = guard_run("enc", dict(enc_ev, settings=dict(enc_ev["settings"], seed=5)), "--eval")
    c.ok(rc == 0 and rc2 == 2 and "plan なしで作った結果" in e2 and rc3 == 2 and "seed" in e3, f"(b) guard run：役 enc の評価の結果も、設定と、測ったときの plan を照合する（{rc}, {rc2}, {rc3}）{e[-200:]}")
    # 役 compare：残っている比較が、今ある結果を全部比べたものか（途中で 1 回出した比較を、最後の比較として飛ばさない）
    cmp_old = {"schema": "os1-compare-v1", "plan": {"sha256": sha}, "enc_runs": None,
               "runs": {"A": {"path": str((d / "os1_eval_A.json").resolve())}, "Bllm": {"path": str((d / "os1_eval_Bllm.json").resolve())}}}
    runs2 = f"A={d / 'os1_eval_A.json'},Bllm={d / 'os1_eval_Bllm.json'}"
    rc, e = guard_run("compare", cmp_old, "--eval")
    rc1, e1 = guard_run("compare", cmp_old, "--eval", ["--runs", runs2])
    rc2, e2 = guard_run("compare", cmp_old, "--eval", ["--runs", runs2 + f",Bboth={d / 'os1_eval_Bboth.json'}"])
    rc3, e3 = guard_run("compare", cmp_old, "--eval", ["--runs", runs2, "--enc_runs", d / "os1_enceval_m1.json"])
    rc4, e4 = guard_run("compare", dict(cmp_old, plan={"sha256": "0" * 64}), "--eval", ["--runs", runs2])
    c.ok(rc == 0 and rc1 == 0 and rc2 == 2 and "CMP=" in e2 and "増えたもの: Bboth" in e2 and rc3 == 2 and "H3" in e3 and rc4 == 2 and "plan の sha256" in e4,
         f"(b) guard run：役 compare。同じ結果を比べたものなら通る。結果が増えていれば、止まって「CMP=<別の名前>」と知らせる。plan が違っても止まる（{rc}, {rc1}, {rc2}, {rc3}, {rc4}）")

    # (c) guard real（webapp/data/traces は読むだけ）
    n_now = len(eval_encoder.load_trials())
    ref = HERE / "results" / "enc_en_mix_rw_finetune.json"
    if n_now != 217:
        c.note(f"＊＊＊ 注意 ＊＊＊ 単語モードの実データが {n_now} 件（enc_en_mix_rw を作ったときは 217 件）。P01 の追加学習（段 rw）は止まる。webapp/data/traces に記録が増えている")
    rc, _, e = call_eo(["guard", "real", "--ref", ref, "--out", d / "inputs_bad.json", "--expect", n_now - 1])
    c.ok(rc == 2 and not (d / "inputs_bad.json").exists() and "件" in e, f"(c) guard real：--expect <今の件数 − 1> では止まり、記録を書かない（{rc}）")
    rc, _, e = call_eo(["guard", "real", "--ref", ref, "--out", d / "inputs.json", "--expect", n_now])
    rec = json.loads((d / "inputs.json").read_text(encoding="utf-8")) if (d / "inputs.json").is_file() else {}
    c.ok(rc == 0 and rec.get("n_words") == n_now and rec["traces"] == {k: {"size": v["size"], "sha256": v["sha256"]} for k, v in tr_before.items() if k.endswith(".jsonl") and "/" not in k}
         and len(rec["traces"]) >= 1, f"(c) guard real：--expect <今の件数> では通り、traces の sha256 の記録ができる（{rc}、{n_now} 件、{sorted(rec.get('traces', {}))}）")
    rc, _, e = call_eo(["guard", "real", "--ref", ref, "--out", d / "inputs.json", "--expect", n_now])
    c.ok(rc == 0 and "前の記録" in e, "(c) guard real：同じ記録が残っていれば、書き直さずに通る")
    stale = dict(rec, n_words=n_now + 1)
    (d / "inputs_stale.json").write_text(json.dumps(stale), encoding="utf-8")
    rc, _, e = call_eo(["guard", "real", "--ref", ref, "--out", d / "inputs_stale.json", "--expect", n_now])
    c.ok(rc == 2 and "中身が違う" in e, "(c) guard real：残っている記録と今の実データが違えば止まる")
    if n_now == 217:
        rc, _, e = call_eo(["guard", "real", "--ref", ref, "--out", d / "inputs_ref.json"])
        c.ok(rc == 0, "(c) guard real：--expect なしでは、--ref の n_train（217）と比べる。今は 217 件で通る")
    c.eq(runlog.snapshot_dir(eval_encoder.TRACES, with_hash=True), tr_before, "(c) webapp/data/traces は、前後で名前・大きさ・更新時刻・中身が同じ（読むだけ）")

    # (d) guard rw
    c.eq([eo.rw_forgot(0.100, 0.105), eo.rw_forgot(0.100, 0.115), eo.rw_forgot(0.010, 0.013)], [False, True, False],
         "(d) 判定：0.100 → 0.105 は忘れていない（相対 5%）、0.100 → 0.115 は忘れた、0.010 → 0.013 は忘れていない（差が 0.005 未満）")
    c.eq([eo.rw_forgot(0.100, 0.110), eo.rw_forgot(0.100, 0.1101), eo.rw_forgot(0.040, 0.045), eo.rw_forgot(0.040, 0.0449), eo.rw_forgot(0.100, 0.090)],
         [False, True, True, False, False], "(d) 判定の境目：相対でちょうど 1 割は「超えて」いない。差がちょうど 0.005 は「以上」。良くなった分は忘れていない")
    for k, (name, data) in enumerate((("before.pt", b"before"), ("after.pt", b"after"), ("after_ok.pt", b"after ok"))):
        (d / name).write_bytes(data)
    shas = {n: runlog.sha256_file(d / n) for n in ("before.pt", "after.pt", "after_ok.pt")}

    def enc_entry(name: str, edits: int, chunk_edits: int) -> dict:
        rows = [fake_row("mon", "one", 200 + i, False, enc_edit=edits // 10, enc_keys=100, max_frames=600 if i < 4 else 400) for i in range(10)]
        rows += [fake_row("mon", "chunk", 200 + i, False, enc_edit=chunk_edits, enc_keys=100, max_frames=100) for i in range(10)]
        return {"path": str(d / name), "name": name[:-3], "sha256": shas[name], "summary": {}, "rows": rows}
    enc_res = {"schema": "os1-enceval-v1", "kind": "enc", "tag": "mon", "plan": fake_plan_rec(plan), "offplan": False, "offplan_diffs": [],
               "settings": {"sets": ["mon"], **{k: plan["eval"][k] for k in ("conds", "seed", "limit", "lift", "cut", "pause")}}, "sets": {"mon": {"n": 10, "idxs": list(range(200, 210)), "conds": ["chunk", "one"]}},
               "encoders": [enc_entry("before.pt", 100, 3), enc_entry("after.pt", 120, 2), enc_entry("after_ok.pt", 100, 2)]}
    (d / "os1_enceval_mon.json").write_text(json.dumps(enc_res), encoding="utf-8")
    grw = ["guard", "rw", "--plan", P, "--enc_run", d / "os1_enceval_mon.json", "--before", d / "before.pt", "--fallback", d / "rwl.pt"]
    rc, _, e = call_eo(grw + ["--after", d / "after_ok.pt", "--out", d / "choice_ok.json"])
    ch = json.loads((d / "choice_ok.json").read_text(encoding="utf-8")) if rc == 0 else {}
    c.ok(rc == 0 and ch["chosen"] == "after" and not ch["forgot"] and ch["chosen_path"] == str((d / "after_ok.pt").resolve()) and ch["chosen_sha256"] == shas["after_ok.pt"]
         and abs(ch["values"]["before"] - 0.10) < 1e-12 and abs(ch["values"]["after"] - 0.10) < 1e-12, f"(d) guard rw：忘れていなければ、追加学習の後の読み取り部を選ぶ（{rc}）{e[-300:]}")
    rc, _, e = call_eo(grw + ["--after", d / "after.pt", "--out", d / "choice.json"])
    ch = json.loads((d / "choice.json").read_text(encoding="utf-8")) if rc == 0 else {}
    c.ok(rc == 0 and ch["chosen"] == "fallback" and ch["forgot"] and ch["chosen_path"] == str((d / "rwl.pt").resolve()) and ch["chosen_sha256"] is None
         and abs(ch["values"]["after"] - 0.12) < 1e-12 and ch["rule"] == plan["rw_rule"] and ch["also"]["one_513plus"]["n"] == 4
         and abs(ch["also"]["chunk"]["before"] - 0.03) < 1e-12 and abs(ch["also"]["chunk"]["after"] - 0.02) < 1e-12,
         f"(d) guard rw：忘れていたら、代わりの手段を選ぶ。判定に使った値・基準と、513 フレーム以上・chunk の値が記録に入る（{rc}）{e[-300:]}")
    rc, _, e = call_eo(grw + ["--after", d / "after.pt", "--out", d / "choice.json"])
    c.ok(rc == 2 and "作り直さない" in e, "(d) guard rw：選んだ記録があれば、作り直さない")
    c.ok(ch.get("plan", {}).get("sha256") == sha and ch.get("n") == 10, "(d) guard rw：選んだ記録に、plan の sha256 と、判定に使った文の数が入る")
    # 選んだ記録は作り直せない。判定に使う結果が、plan の設定で測ったものでなければ、記録を書かずに止まる
    for label, change, word in (("軌跡の種が plan と違う", lambda r: r["settings"].update(seed=999), "seed"), ("文の数を絞っている", lambda r: r["settings"].update(limit=2), "limit"),
                                ("plan と違う設定の印（--offplan）がある", lambda r: r.update(offplan=True, offplan_diffs=["seed"]), "--offplan"),
                                ("測ったときの plan が違う", lambda r: r["plan"].update(sha256="0" * 64), "作ったときの plan が、渡された plan と違う"),
                                ("plan なしで測っている", lambda r: r.update(plan=None), "plan なしで作った結果")):
        r2 = json.loads(json.dumps(enc_res))
        change(r2)
        (d / "os1_enceval_bad.json").write_text(json.dumps(r2), encoding="utf-8")
        rc, _, e = call_eo(["guard", "rw", "--plan", P, "--enc_run", d / "os1_enceval_bad.json", "--before", d / "before.pt", "--after", d / "after_ok.pt", "--fallback", d / "rwl.pt",
                            "--out", d / "choice_bad.json"])
        c.ok(rc == 2 and word in e and not (d / "choice_bad.json").exists(), f"(d) guard rw：判定に使う結果の {label} → 止まり、選んだ記録を書かない（終了コード {rc}、知らせに「{word}」: {word in e}）")
    rc, o, e = call_eo(["guard", "chosen", "--choice", d / "choice.json"])
    c.ok(rc == 2 and "rwl" in e and o == "", "(d) guard chosen：選ばれた読み取り部のファイルがなければ止まる（代わりの手段が、まだできていない）")
    rc, o, e = call_eo(["guard", "chosen", "--choice", d / "choice.json", "--peek"])
    rc2, o2, _ = call_eo(["guard", "chosen", "--choice", d / "choice.json", "--peek", "--kind"])
    c.ok(rc == 0 and o.strip() == str((d / "rwl.pt").resolve()) and rc2 == 0 and o2.strip() == "fallback", "(d) guard chosen --peek：読むだけ（場所、または どちらが選ばれたか を出す）")
    (d / "rwl.pt").write_bytes(b"fallback encoder")
    rc, o, e = call_eo(["guard", "chosen", "--choice", d / "choice.json"])
    ch = json.loads((d / "choice.json").read_text(encoding="utf-8"))
    c.ok(rc == 0 and o.strip() == str((d / "rwl.pt").resolve()) and ch["chosen_sha256"] == runlog.sha256_file(d / "rwl.pt") == ch["fallback"]["sha256"],
         "(d) guard chosen：ファイルができたら、場所を 1 行で出し、sha256 を記録に書き足す")
    rc, o, e = call_eo(["guard", "chosen", "--choice", d / "choice.json"])
    c.ok(rc == 0 and o.strip() == str((d / "rwl.pt").resolve()) and e == "", "(d) guard chosen：2 回目は、場所を出すだけ")
    (d / "rwl.pt").write_bytes(b"another file")
    rc, o, e = call_eo(["guard", "chosen", "--choice", d / "choice.json"])
    c.ok(rc == 2 and "記録と違う" in e, "(d) guard chosen：選んだあとでファイルの中身が変わっていたら止まる")
    rc, o, e = call_eo(["guard", "chosen", "--choice", d / "choice_ok.json"])
    c.ok(rc == 0 and o.strip() == str((d / "after_ok.pt").resolve()), "(d) guard chosen：追加学習の後の読み取り部が選ばれているときは、その場所")

    # (f) run・enc の入口の検査（モデルを読み込む前に呼ばれる関数を、直接呼ぶ）
    ap = eo.build_parser()

    def settings(argv: list, kind: str = "run") -> dict:
        head = ["run", "--ckpt", "x.pt", "--tag", "t"] if kind == "run" else ["enc", "--encoders", "x.pt", "--tag", "t"]
        return eo.eval_settings(ap.parse_args(head + [str(a) for a in argv]), kind)

    def stops(argv: list, word: str, kind: str = "run") -> bool:
        try:
            settings(argv, kind)
        except eo.Stop as e:
            return word in str(e)
        return False
    c.ok(stops(["--sets", "m1"], "--plan"), "(f) --plan なしで --sets m1 を指定すると止まる")
    c.ok(stops([], "--plan") and stops(["--sets", "mon,m2"], "--plan") and stops(["--sets", "150:160"], "--plan") and stops(["--sets", "m1"], "--plan", "enc"),
         "(f) --sets の既定（m1,m2）、m2、範囲で書いた m1 の文、enc でも、--plan なしでは止まる")
    c.ok(stops(["--sets", "650:750"], "重なって"), "(f) 測る文と α の文が重なる範囲（--sets 650:750）で止まる")
    c.ok(stops(["--sets", "mon,alpha"], "重なって") and stops(["--sets", "mon", "--n_alpha", 0], "n_alpha") and stops(["--sets", "mon,600:610"], "重なっている"),
         "(f) alpha の組を測る文にしても止まる。組どうしが重なっても止まる")
    st = settings(["--sets", "mon"])
    c.ok(st["sets"] == ["mon"] and st["set_idxs"]["mon"] == osk.parse_idx("mon") and st["alpha_idxs"] == osk.parse_idx("alpha") and st["plan"] is None and not st["offplan"]
         and st["conds"] == list(osk.FORMS) and st["conds_ref"] == list(osk.REF_CONDS) and st["alphas"] == [0.0, 0.1, 0.2, 0.3, 0.5, 1.0] and st["seed"] == osk.EVAL_SEED,
         "(f) --sets mon は plan なしで通る（設定は既定の値）")
    c.eq(settings(["--sets", "mon", "--n_alpha", 2])["alpha_idxs"], [798, 799], "(f) α を決める文は、alpha の組の後ろから（eval_decode.py と同じ取り方）")
    st = settings(["--sets", "720:730", "--alpha_mode", "fixed:0.5"])
    c.ok(st["alpha_mode"] == "fixed:0.5", "(f) α を決めない（fixed）なら、alpha の文も測れる")
    st = settings(["--plan", P])
    c.ok(st["sets"] == ["m1", "m2"] and st["plan"]["sha256"] == runlog.sha256_file(P) and not st["offplan"] and all(st[k] == plan["eval"][k] for k in eo.RUN_KEYS)
         and st["lift"] == plan["eval"]["lift"], "(f) --plan があれば、評価の設定を plan から読む")
    c.ok(stops(["--plan", P, "--seed", 5], "seed"), "(f) plan と違う値（--seed）を書くと止まる")
    c.ok(stops(["--plan", P, "--conds_ref", ""], "conds_ref") and stops(["--plan", P, "--sets", "m1"], "sets") and stops(["--plan", P, "--limit", 50], "limit")
         and stops(["--plan", P, "--alphas", "0,0.5"], "alphas") and stops(["--plan", P, "--beams", 4], "beams") and stops(["--plan", P, "--alpha_mode", "fixed:0.5"], "alpha_mode"),
         "(f) 条件・文の組・文の数・α の候補・ビーム幅・α の決め方も、plan と違えば止まる")
    st = settings(["--plan", P, "--seed", osk.EVAL_SEED, "--conds", "chunk,one,lift1,lift2"])
    c.ok(not st["offplan"], "(f) plan と同じ値を書くのは構わない")
    st = settings(["--plan", P, "--seed", 5, "--offplan"])
    c.ok(st["offplan"] and st["seed"] == 5 and any("seed" in x for x in st["offplan_diffs"]), "(f) --offplan を付けると通って、「plan と違う設定」の印が付く")
    st = settings(["--plan", P, "--offplan"])
    c.ok(not st["offplan"], "(f) --offplan を付けても、違う値がなければ印は付かない")
    st = settings(["--plan", P, "--sets", "m1"], "enc")
    c.ok(st["sets"] == ["m1"] and not st["offplan"] and st["conds"] == plan["eval"]["conds"] and "alpha_idxs" not in st, "(f) enc は、文の組をコマンドで選ぶ（plan があれば m1 も測れる）")
    c.ok(stops(["--plan", P, "--seed", 5], "seed", "enc") and stops(["--sets", "mon", "--conds", "nazo"], "知らない条件", "enc"), "(f) enc でも、plan と違う種・知らない条件は止まる")

    # plan・guard vars・guard run・guard chosen は、torch も transformers も読み込まない（別のプロセスで確かめる）
    code = ("import sys, json; sys.dont_write_bytecode = True; import eval_onestroke as eo\n"
            "for argv in json.loads(sys.argv[1]):\n"
            "    rc = eo.main(argv); print('LOADED', argv[0], argv[1], rc, 'torch' in sys.modules, 'transformers' in sys.modules)\n")
    man_path = d / "light_manifest.json"
    man_path.write_text(json.dumps(man), encoding="utf-8")
    jobs = [["plan", "--out", str(d / "os1_plan_light.json"), "--tag", "light"] + [str(a) for a in PLAN_VARS],
            ["guard", "vars", "--plan", str(P), "--tag", "t12"] + [str(a) for a in PLAN_VARS],
            ["guard", "run", "--plan", str(P), "--role", "Bllm", "--manifest", str(man_path)],
            ["guard", "chosen", "--choice", str(d / "choice_ok.json")]]
    r = subprocess.run([sys.executable, "-B", "-c", code, json.dumps(jobs)], cwd=str(HERE), capture_output=True, text=True, timeout=600)
    lines = [x for x in r.stdout.splitlines() if x.startswith("LOADED")]
    c.ok(len(lines) == 4 and all(x.endswith("0 False False") for x in lines), f"plan・guard vars・guard run・guard chosen は、torch も transformers も読み込まない（{lines or r.stderr[-300:]}）")
    c.eq(runlog.snapshot_dir(HERE / "results"), res_before, "llm/results は、前後で名前・大きさ・更新時刻が同じ")


# ---------------------------------------------------------------- M4 3 文の評価（--with_model。監視用の mon の文で。m1・m2 は復号しない）

EVAL3 = ["--limit", 3, "--n_alpha", 2, "--alphas", "0,0.5", "--sets", "mon", "--device", "cpu"]      # 3 文の評価の形（M4・MINI=1 と同じ）


def ensure_t_llm(out: Path) -> Path:
    """M2 が残した、学習したばかりの重み（--save last・記録あり）。なければ、M2 と同じ引数で 3 ステップ学習して作る。"""
    d = out / "m2_new"
    if (d / "t_llm.pt").is_file() and (d / "t_llm_manifest.json").is_file():
        return d / "t_llm.pt"
    if d.exists():
        shutil.rmtree(d)
    r = run_script("train_llm.py", ["--stage", 3, "--init", FIX, "--encoder", ENC_RW, "--forms", M2_FORMS, "--max_stroke_frames", 1024, "--max_sent_frames", 1024,
                                    "--steps", 3, "--batch", 2, "--lr", "2e-4", "--workers", 0, "--device", "cpu", "--dev_sent", 4, "--dev_word", 2, "--eval_every", 3,
                                    "--save", "last", "--out_dir", d, "--name", "t_llm"])
    if r.returncode != 0:
        raise RuntimeError(f"t_llm.pt を作れない（train_llm.py の終了コード {r.returncode}）\n{r.stderr[-1500:]}")
    return d / "t_llm.pt"


def m4(c: Check, out: Path) -> None:
    import torch
    import eval_onestroke as eo
    from decode import CTCGuide, beam_decode
    from encoder import greedy
    from eval_llm import load
    from swipe_llm import pad_feats
    d = out / "m4"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    res_before = runlog.snapshot_dir(HERE / "results")
    fix_sha, rw_sha, enc0 = runlog.sha256_file(FIX), runlog.sha256_file(ENC_RW), HERE / "results" / "enc_en_mix.pt"
    mon3 = osk.parse_idx("mon")[:3]

    def run_eval(args: list) -> tuple:
        t = time.time()
        r = run_script("eval_onestroke.py", args)
        return r, time.time() - t

    def read(name: str) -> dict:
        return json.loads((d / name).read_text(encoding="utf-8"))

    # (a) _fix を 3 文
    r, sec = run_eval(["run", "--ckpt", FIX, "--tag", "t"] + EVAL3 + ["--out_dir", d])
    if not c.ok(r.returncode == 0 and (d / "os1_eval_t.json").is_file(), f"(a) eval_onestroke.py run が終了コード 0 で終わる（{r.returncode}）\n{r.stdout[-800:]}\n{r.stderr[-2000:]}"):
        return
    c.note(f"(a) 評価（3 文 × 7 条件 ＋ α。CPU）{sec:.0f} 秒")
    res = read("os1_eval_t.json")
    md = (d / "os1_eval_t.md").read_text(encoding="utf-8")
    conds7 = list(osk.FORMS) + list(osk.REF_CONDS)
    c.ok(list(res["summary"]["mon"]) == conds7 and all(res["summary"]["mon"][k]["all"]["n"] == 3 for k in conds7) and all(f"| {k} | " in md for k in conds7),
         f"(a) 7 条件（4 ＋参考 3）の行が出る（{list(res['summary']['mon'])}）")
    c.ok(res["sets"] == {"mon": {"n": 3, "idxs": mon3, "conds": conds7}} and res["settings"]["sets"] == ["mon"] and not set(r_["idx"] for r_ in res["rows"]) & set(osk.parse_idx("m1+m2")),
         "(a) 測ったのは mon の先頭 3 文だけ（m1・m2 は復号していない）")
    c.ok(res["plan"] is None and not res["offplan"] and not res["mismatch"] and res["train"] is None and res["ckpt"]["sha256"] == fix_sha and res["encoder"]["sha256"] == rw_sha
         and not res["encoder"]["swapped"] and res["ckpt_step"] == 7500, "(a) 結果に、重みと読み取り部の sha256 がある。古い重みなので train は null")
    al = res["alpha"]
    c.ok(al["mode"] == "per_mode" and al["n"] == 2 and all(set(al[m]["table"]) >= {"0.0", "0.5"} and al[m]["chosen"] in al[m]["candidates"] for m in ("chunk", "one")),
         f"(a) α は、モードごと（chunk・one）に alpha の 2 文で決まる（chunk {al['chunk']['chosen']}、one {al['one']['chosen']}）")
    c.ok(all((eo.alpha_at_edge(eo.pick_alpha(al[m]["table"], [0.0, 0.5]), [0.0, 0.5])) == al[m]["extended"] and al[m]["chosen"] == eo.pick_alpha(al[m]["table"], al[m]["candidates"])
             for m in ("chunk", "one")), "(a) α の候補の上の端が選ばれたモードだけ、1.5・2.0 を足して選び直している")
    rows = {(x["cond"], x["idx"]): x for x in res["rows"] if x["alpha_kind"] == "main"}
    c.ok(len(rows) == 21 and all(x["alpha"] == al["chunk" if x["cond"] == "chunk" else "one"]["chosen"] for x in rows.values()),
         "(a) 文ごとの記録は 21 件。chunk は chunk の α、ほかの条件は one の α")
    keys = {"set", "cond", "idx", "info", "n_strokes", "frames", "max_frames", "over_cap", "ctx_over", "fp", "n_lift", "gold_r", "gold_s", "pred_r", "pred_s", "cands",
            "read", "surf", "surf_nfc", "read3", "surf3", "edit", "n_gold", "cer", "runaway", "enc", "proc", "alpha", "alpha_kind"}
    c.ok(all(keys <= set(x) for x in rows.values()) and all({"near_train", "read_in_train", "band", "kana6_24", "romaji_mismatch"} <= set(x["info"]) for x in rows.values())
         and not any(k in x for x in rows.values() for k in ("feats", "trajs", "points")), f"(a) 文ごとの記録の項目（足りない: {sorted(keys - set(next(iter(rows.values()))))}）。なぞりの座標は書いていない")
    c.ok(all(rows[("cut1", i)]["proc"] and "cut_index" in rows[("cut1", i)]["proc"] and rows[("onep", i)]["proc"] and "pauses" in rows[("onep", i)]["proc"] for i in mon3)
         and all(rows[("one", i)]["proc"] is None for i in mon3), "(a) cut1・onep の記録に、加工の記録がある")

    # 軌跡は make_eval_items と同じ。chunk の予測は、同じ 3 文を decode.beam_decode に直接入れた結果と同じ
    items = osk.make_eval_items(mon3, conds7)
    c.ok(all(rows[(k, it["idx"])]["fp"] == it["fp"] and rows[(k, it["idx"])]["frames"] == it["frames"] for k in conds7 for it in items[k]), "(a) 結果の指紋とフレーム数が、make_eval_items の軌跡と同じ")
    model, tok = load(FIX, "cpu")
    same = []
    for cond in ("chunk", "one"):
        for it in items[cond]:
            a = al["chunk" if cond == "chunk" else "one"]["chosen"]
            cands = beam_decode(model, tok, it["feats"], "cpu", beams=8, alpha=a, nbest=3)
            x = rows[(cond, it["idx"])]
            same.append(cands[0]["reading"] == x["pred_r"] and cands[0]["surface"] == x["pred_s"] and [q["surface"] for q in cands] == x["cands"]
                        and x["read"] == (cands[0]["reading"] == it["gold_r"]) and x["edit"] == eo.edit_distance(cands[0]["reading"], it["gold_r"]))
    c.ok(all(same), f"(a) chunk（と one）の予測が、同じ 3 文を decode.beam_decode に直接入れた結果と同じ（{sum(same)}/{len(same)}）")
    # 読み取り部だけの値：beam_decode と同じ手順（その文のなぞりだけを pad_feats → model.encoder）で直接計算した値と同じ
    worst, g_ok = 0.0, True
    for cond in conds7:
        for it in items[cond]:
            x, lens = pad_feats(it["feats"])
            with torch.no_grad():
                lp, ol = model.encoder(x, lens)
            lp = lp.float().cpu()
            lps = [lp[j, : int(ol[j])].numpy() for j in range(len(it["feats"]))]
            e = rows[(cond, it["idx"])]["enc"]
            worst = max(worst, abs(CTCGuide(lps).score(it["gold_r"], True) - e["ctc_score"]))
            g = [greedy(lp[j], int(ol[j])) for j in range(len(it["feats"]))]
            tk = it["meta"]["target_keys"]
            whole = "".join(tk) if tk is not None else it["meta"]["keys"][0]
            want_edit = sum(eo.edit_distance(p, t) for p, t in zip(g, tk)) if tk is not None else eo.edit_distance("".join(g), whole)
            g_ok &= g == e["greedy"] and e["edit"] == want_edit and e["edit_joined"] == eo.edit_distance("".join(g), whole) and e["n_keys_joined"] == len(whole)
    c.ok(worst < 1e-6 and g_ok, f"(a) 読み取り部だけの値（CTC の点数・greedy の綴り・編集の数）が、直接計算した値と同じ（CTC の点数の差の最大 {worst:.1e}）")
    c.ok(all(rows[("cut1", i)]["enc"]["edit"] == rows[("cut1", i)]["enc"]["edit_joined"] for i in mon3)
         and all(rows[("lift1r", i)]["enc"]["n_keys"] == rows[("lift1", i)]["enc"]["n_keys"] for i in mon3), "(a) cut1 は「つないだ値」で数える。lift1r の目標の綴りは lift1 と同じ")
    del model

    # 同じ名前の 2 回目は止まる
    before = runlog.snapshot_dir(d)
    r, _ = run_eval(["run", "--ckpt", FIX, "--tag", "t"] + EVAL3 + ["--out_dir", d])
    c.ok(r.returncode == 2 and "同じ名前の出力がある" in r.stderr and runlog.snapshot_dir(d) == before, f"(a) 同じ名前の 2 回目は止まる（終了コード {r.returncode}。出力はそのまま）")
    log = (d / "os1_eval_access.log").read_text(encoding="utf-8").splitlines()
    c.ok(len(log) == 1 and "\trun\tt\t" in log[0] and fix_sha[:12] in log[0] and rw_sha[:12] in log[0], "(a) os1_eval_access.log に 1 行（時刻、組、条件、sha256 の頭、名前）")
    r, _ = run_eval(["run", "--ckpt", FIX, "--tag", "t_m1", "--sets", "m1", "--limit", 3, "--device", "cpu", "--out_dir", d])
    c.ok(r.returncode == 2 and "--plan" in r.stderr and not (d / "os1_eval_t_m1.json").exists(), "(a) --plan なしで測る文（m1）を指定すると、モデルを読み込む前に止まる")

    # --check_against：(a) の値から作った、eval_decode.py の形の JSON と突き合わせる（chunk だけ測る）
    a_chunk = al["chunk"]["chosen"]
    cc = res["summary"]["mon"]["chunk"]["all"]
    label = f"ビーム探索＋CTC（α={a_chunk}）" if a_chunk > 0 else "ビーム探索（α=0）"

    def ref_json(read: float) -> dict:
        return {"ckpt": str(FIX), "encoder": None, "beams": 8, "alpha": a_chunk,
                "synth_dev": {k: {x: al["chunk"]["table"][k][x] for x in ("read", "surf", "cer", "read3", "surf3", "n")} for k in ("0.0", "0.5")},
                "synth_test": {"貪欲法（これまで）": {"read": 0.0, "surf": 0.0, "cer": 1.0, "read3": 0.0, "surf3": 0.0, "n": 3},
                               label: {"read": read, "surf": cc["surf"], "cer": cc["cer_macro"], "read3": cc["read3"], "surf3": cc["surf3"], "n": 3}}}
    (d / "ref_ok.json").write_text(json.dumps(ref_json(cc["read"]), ensure_ascii=False), encoding="utf-8")
    (d / "ref_bad.json").write_text(json.dumps(ref_json(1.0 if cc["read_k"] == 0 else 0.0 if cc["read_k"] == 3 else (cc["read_k"] + 3) / 3), ensure_ascii=False), encoding="utf-8")
    chk = ["run", "--ckpt", FIX] + EVAL3 + ["--conds", "chunk", "--conds_ref", "", "--out_dir", d]
    r, sec = run_eval(chk + ["--tag", "t_chk", "--check_against", d / "ref_ok.json"])
    rc_ok = read("os1_eval_t_chk.json") if (d / "os1_eval_t_chk.json").is_file() else {}
    c.ok(r.returncode == 0 and "突き合わせ: 一致" in r.stdout and rc_ok.get("check_against", {}).get("ok") and rc_ok["check_against"]["alpha"] == a_chunk
         and rc_ok["check_against"]["label"] == label and not rc_ok["mismatch"] and not (d / "os1_eval_t_chk_MISMATCH.json").exists(),
         f"(a) (a) の値から作った JSON を --check_against に渡すと「一致」と表示される（終了コード {r.returncode}、{sec:.0f} 秒）\n{r.stderr[-600:] if r.returncode else ''}")
    r, _ = run_eval(chk + ["--tag", "t_bad", "--check_against", d / "ref_bad.json"])
    bad = read("os1_eval_t_bad_MISMATCH.json") if (d / "os1_eval_t_bad_MISMATCH.json").is_file() else {}
    c.ok(r.returncode == 2 and bad.get("mismatch") and not bad["check_against"]["ok"] and not (d / "os1_eval_t_bad.json").exists() and (d / "os1_eval_t_bad_MISMATCH.md").is_file(),
         f"(a) 3 文ずれた JSON では「食い違い」。結果は _MISMATCH の付いた名前で書かれ、終了コード 2（{r.returncode}）。ふつうの名前の出力はできない")

    # --pilot：検査用の試し画面の JSON（確定 2 文、やり直しのあと確定 1 文、確定していない 1 文）
    S = {"S01": ("short", "窓を開けた", "まどをあけた"), "M01": ("medium", "庭の花に水をやる", "にわのはなにみずをやる"), "S02": ("short", "鳥が鳴いた", "とりがないた")}

    def prow(sid, points, status, reason="", end_type="up"):
        g, surf, rd = S[sid]
        return {"sentence_id": sid, "length_group": g, "surface": surf, "reading": rd, "points": points, "status": status, "reason": reason, "end_type": end_type}
    k = {sid: kana_to_romaji(v[2]) for sid, v in S.items()}
    long_line = line_through("qp" * 56)                           # とても長い線（道のり 約 1,000 キー → 約 4,000 フレーム。文脈の上限を超える）
    session = pilot_session("m4m4m4m4m4m4m4m4", [prow("S01", line_through(k["S01"]), "accepted"), prow("M01", line_through(k["M01"], upto=4), "retry", "cut"),
                                                 prow("M01", line_through(k["M01"]), "accepted"), prow("S02", [[7.4, 1.1, 0.0]], "retry", "too_short"),
                                                 prow("S02", long_line, "accepted")])
    (d / "pilot.json").write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")
    r, sec = run_eval(["run", "--ckpt", FIX, "--tag", "t_pilot", "--limit", 1, "--sets", "mon", "--conds", "one", "--conds_ref", "", "--alpha_mode", "fixed:0.5",
                       "--device", "cpu", "--out_dir", d, "--pilot", d / "pilot.json"])
    pl = read("os1_eval_t_pilot.json").get("pilot") if (d / "os1_eval_t_pilot.json").is_file() else None
    if c.ok(r.returncode == 0 and pl is not None, f"(a) 検査用の試し画面の JSON を --pilot で読める（終了コード {r.returncode}、{sec:.0f} 秒）\n{r.stderr[-800:] if r.returncode else ''}"):
        pr = {x["id"]: x for x in pl["rows"]}
        c.ok((pl["n_items"], pl["n_confirmed"], pl["retry_reasons"], pl["alpha"]) == (3, 3, {"cut": 1, "too_short": 1}, 0.5) and len(pl["cut_stats"]) == 1 and len(pl["pause_stats"]) == 3
             and 0 <= pl["n_first_ok"] <= pl["n_read_ok"] <= 2, f"(a) 試し画面：出題 3 文、確定 3 文、やり直しの理由の内訳、途中で離れた線と止まりの集計（読みの一致 {pl['n_read_ok']}/3）")
        c.ok(pr["S01"]["first_try"] and not pr["M01"]["first_try"] and not pr["S02"]["first_try"] and "pred_r" in pr["S01"]
             and pr["S01"]["gold_r"] == jaconv.hira2kata(S["S01"][2]) and pl["n_first_ok"] == int(pr["S01"]["read"]), "(a) 試し画面：初回で確定したのは 1 文（初回でない文は、「初回で確定して読みも合った数」に入らない）")
        x = pr["S02"]
        c.ok(x["ctx_over"] and x["over_cap"] and not x["decoded"] and not x["read"] and x["pred_r"] == "" and x["frames"][0] > 3700 and x["edit"] == x["n_gold"],
             f"(a) 試し画面：1 本が 1,024 フレームを超えても外さない。文脈の上限を超えた線（{x['frames'][0]} フレーム）は、復号せずに不正解に数える")
        c.ok("## 試し画面" in (d / "os1_eval_t_pilot.md").read_text(encoding="utf-8") and read("os1_eval_t_pilot.json")["alpha"]["one"]["chosen"] == 0.5, "(a) 試し画面の値が .md にも出る。α は fixed:0.5")

    # (b) 学習したばかりの重み（--save last・記録あり）を、--encoder なしで 3 文
    t_llm = ensure_t_llm(out)
    man = json.loads((t_llm.parent / "t_llm_manifest.json").read_text(encoding="utf-8"))
    r, sec = run_eval(["run", "--ckpt", t_llm, "--tag", "t_new"] + EVAL3 + ["--out_dir", d])
    if c.ok(r.returncode == 0 and (d / "os1_eval_t_new.json").is_file(), f"(b) 学習したばかりの重み（t_llm.pt）を 3 文（終了コード {r.returncode}、{sec:.0f} 秒）\n{r.stderr[-1500:] if r.returncode else ''}"):
        rn = read("os1_eval_t_new.json")
        tr = rn["train"]
        c.ok(tr is not None and tr["args"] == man["args"] and tr["step"] == 3 and tr["steps"] == 3 and tr["files"]["init"]["sha256"] == fix_sha
             and tr["files"]["encoder"]["sha256"] == rw_sha and tr["files"]["out"]["sha256"] == runlog.sha256_file(t_llm) == rn["ckpt"]["sha256"],
             "(b) 結果の train の欄に、記録（manifest）の引数と sha256（--init・読み取り部・重み）と、保存された更新数が写っている")
        c.ok(rn["encoder"]["sha256"] == rw_sha and not rn["encoder"]["swapped"] and list(rn["summary"]["mon"]) == conds7 and rn["ckpt_step"] == 3, "(b) 読み取り部は、記録されたもの（差し替えなし）。7 条件が出る")
        # plan の役の設定との照合（guard run）：この重みは「3 ステップ・バッチ 2」なので、同じ設定の小さい plan なら通る
        rc, _, _ = call_eo(["plan", "--out", d / "os1_plan_m4.json", "--tag", "m4", "--mini", "--sets", "mon", "--K", 3, "--N", 3, "--lr_enc", "2e-4", "--lr_llm", "2e-4",
                            "--forms", M2_FORMS, "--ja_mix", osk.DEFAULT_JA_MIX, "--seed", man["args"]["seed"]])
        rc1, _, e1 = call_eo(["guard", "run", "--plan", d / "os1_plan_m4.json", "--role", "Bllm", "--eval", d / "os1_eval_t_new.json"])
        rc2, _, e2 = call_eo(["guard", "run", "--plan", d / "os1_plan_m4.json", "--role", "ctrl", "--eval", d / "os1_eval_t_new.json"])
        diffs1 = [x for x in e1.splitlines() if x.startswith("  - ")]
        c.ok(rc == 0 and rc1 == 2 and len(diffs1) == 2 and sum("--warmup" in x for x in diffs1) == 1 and sum("plan なしで作った結果" in x for x in diffs1) == 1 and rc2 == 2 and "形の割合" in e2,
             f"(b) guard run：小さい形の plan の役（Bllm）と照合すると、違うのは 2 つだけ：ウォームアップ（この重みは既定の 100、plan は 50）と、plan なしで測った結果であること。"
             f"ctrl の役としては、形の割合も違う（{rc}, {rc1}, {rc2}）{diffs1}")
    for name in ("bad_enc", "bad_step"):
        (d / name).mkdir()
    shutil.copy2(t_llm, d / "bad_enc" / "t_llm.pt")
    man_bad = json.loads(json.dumps(man))
    man_bad["files"]["encoder"]["sha256"] = "0" * 64
    (d / "bad_enc" / "t_llm_manifest.json").write_text(json.dumps(man_bad, ensure_ascii=False), encoding="utf-8")
    r, _ = run_eval(["run", "--ckpt", d / "bad_enc" / "t_llm.pt", "--tag", "t_bad_enc"] + EVAL3 + ["--out_dir", d])
    c.ok(r.returncode == 2 and "読み取り部が、学習の記録と違う" in r.stderr and not (d / "os1_eval_t_bad_enc.json").exists(), f"(b) 記録の読み取り部の sha256 を書き換えた写しでは止まる（終了コード {r.returncode}）")
    ck = torch.load(t_llm, map_location="cpu")
    ck["step"] = 2
    torch.save(ck, d / "bad_step" / "t_llm.pt")
    shutil.copy2(t_llm.parent / "t_llm_manifest.json", d / "bad_step" / "t_llm_manifest.json")
    r, _ = run_eval(["run", "--ckpt", d / "bad_step" / "t_llm.pt", "--tag", "t_bad_step"] + EVAL3 + ["--out_dir", d])
    c.ok(r.returncode == 2 and "最後の重みでない" in r.stderr and not (d / "os1_eval_t_bad_step.json").exists(), f"(b) step を 2 に書き換えた写しでも止まる（最後の重みでない。終了コード {r.returncode}）")
    (d / "bad_out").mkdir()
    ck["step"] = 3
    ck["trainable"] = {k_: (v + 1e-3 if k_ == "sep" else v) for k_, v in ck["trainable"].items()}
    torch.save(ck, d / "bad_out" / "t_llm.pt")
    shutil.copy2(t_llm.parent / "t_llm_manifest.json", d / "bad_out" / "t_llm_manifest.json")
    r, _ = run_eval(["run", "--ckpt", d / "bad_out" / "t_llm.pt", "--tag", "t_bad_out"] + EVAL3 + ["--out_dir", d])
    c.ok(r.returncode == 2 and "この重みのものでない" in r.stderr, f"(b) 記録と重みの中身が合わない写し（重みだけ差し替えた）でも止まる（終了コード {r.returncode}）")

    # (c) 読み取り部の差し替え（B0 の道）
    two = ["--conds", "chunk,one", "--conds_ref", ""]
    r, sec = run_eval(["run", "--ckpt", FIX, "--encoder", enc0, "--tag", "t_b0"] + EVAL3 + two + ["--out_dir", d])
    if c.ok(r.returncode == 0 and (d / "os1_eval_t_b0.json").is_file(), f"(c) _fix に --encoder enc_en_mix.pt を付けて 3 文（終了コード {r.returncode}、{sec:.0f} 秒）\n{r.stderr[-1500:] if r.returncode else ''}"):
        rb = read("os1_eval_t_b0.json")
        c.ok(rb["encoder"]["sha256"] == runlog.sha256_file(enc0) != rw_sha and rb["encoder"]["swapped"] and rb["ckpt"]["sha256"] == fix_sha and rb["train"] is None
             and Path(rb["encoder"]["path"]).name == "enc_en_mix.pt", "(c) 結果に、差し替えた読み取り部の sha256 が書かれる")
        xb = {(x["cond"], x["idx"]): x for x in rb["rows"] if x["alpha_kind"] == "main"}
        c.ok(all(xb[k_]["fp"] == rows[k_]["fp"] for k_ in xb) and any(xb[k_]["enc"]["ctc_score"] != rows[k_]["enc"]["ctc_score"] for k_ in xb),
             "(c) 軌跡は (a) と同じで、読み取り部だけの値は違う（別の読み取り部で測っている）")
    r, sec = run_eval(["run", "--ckpt", t_llm, "--encoder", enc0, "--tag", "t_new_swap"] + EVAL3 + two + ["--out_dir", d])
    if c.ok(r.returncode == 0 and (d / "os1_eval_t_new_swap.json").is_file(), f"(c) t_llm.pt に --encoder を明示しても動く（終了コード {r.returncode}、{sec:.0f} 秒）\n{r.stderr[-1500:] if r.returncode else ''}"):
        rs = read("os1_eval_t_new_swap.json")
        c.ok(rs["encoder"]["swapped"] and rs["encoder"]["sha256"] == runlog.sha256_file(enc0) and rs["train"]["files"]["encoder"]["sha256"] == rw_sha,
             "(c) 評価に使った読み取り部（差し替えたもの）と、学習に使った読み取り部（記録）が、別々に結果に残る")

    # (d) enc と compare
    r, sec = run_eval(["enc", "--encoders", f"{enc0},{ENC_RW},{ENC_RW}", "--sets", "mon", "--limit", 3, "--tag", "t", "--device", "cpu", "--out_dir", d])
    if c.ok(r.returncode == 0 and (d / "os1_enceval_t.json").is_file(), f"(d) enc（--sets mon --limit 3）が動く（終了コード {r.returncode}、{sec:.0f} 秒）\n{r.stderr[-1500:] if r.returncode else ''}"):
        en = read("os1_enceval_t.json")
        c.ok([x["sha256"] for x in en["encoders"]] == [runlog.sha256_file(enc0), rw_sha] and en["sets"]["mon"]["idxs"] == mon3 and en["settings"]["conds"] == list(osk.FORMS),
             "(d) enc：同じ場所が 2 回出ても、1 回だけ測る。既定の条件は chunk・one・lift1・lift2")
        er = {(x["cond"], x["idx"]): x for x in en["encoders"][1]["rows"]}
        same_enc = lambda p, q: all(p[x] == q[x] for x in ("greedy", "edit", "n_keys", "all_exact", "edit_joined", "n_keys_joined")) and abs(p["ctc_score"] - q["ctc_score"]) < 1e-6   # noqa: E731
        c.ok(len(er) == 12 and all(same_enc(er[k_]["enc"], rows[k_]["enc"]) and er[k_]["fp"] == rows[k_]["fp"] for k_ in er) and "read" not in next(iter(er.values())),
             "(d) enc の値（今の読み取り部）は、run の「読み取り部だけの値」と同じ。LLM の値は入っていない")
        c.ok(all("enc_cer" in en["encoders"][j]["summary"]["mon"][k_]["all"] for j in range(2) for k_ in osk.FORMS) and "| enc_en_mix_rw |" in (d / "os1_enceval_t.md").read_text(encoding="utf-8"),
             "(d) enc のまとめ（綴りの文字誤り率）と .md の表")
    plan_m4 = d / "os1_plan_cmp.json"
    rc, _, e = call_eo(["plan", "--out", plan_m4, "--tag", "cmp", "--mini", "--sets", "mon", "--K", 3, "--N", 3] + PLAN_VARS[4:])
    rc1, _, e1 = call_eo(["compare", "--runs", f"A={d / 'os1_eval_t.json'},A2={d / 'os1_eval_t.json'}", "--plan", plan_m4, "--out", "t0", "--out_dir", d])
    c.ok(rc1 == 2 and "plan なしで作った結果" in e1 and not (d / "os1_compare_t0.json").exists(), f"(d) compare：plan なしで測った結果（(a)）を、役の名前（A）で渡すと止まる（終了コード {rc1}）")
    rc2, o2, e2 = call_eo(["compare", "--runs", f"X={d / 'os1_eval_t.json'},X2={d / 'os1_eval_t.json'}", "--plan", plan_m4, "--out", "t", "--out_dir", d])
    cmp_ = read("os1_compare_t.json") if (d / "os1_compare_t.json").is_file() else {}
    if c.ok(rc == 0 and rc2 == 0 and cmp_.get("settings_check", {}).get("ok"), f"(d) compare（(a) の結果を、役でない名前で 2 つ渡す）が動き、評価の設定の照合が通る（{rc}, {rc2}）\n{e2[-800:]}"):
        ms = [x for x in cmp_["models"] if (x["new"], x["base"]) == ("X2", "X")]
        c.ok(len(ms) == 7 and all(x["by_scope"]["all"]["only_new"] == 0 and x["by_scope"]["all"]["only_base"] == 0 and x["by_scope"]["all"]["diff"] == 0.0 and x["by_scope"]["all"]["n"] == 3
                                  and x["by_scope"]["all"]["cer_diff"] == 0.0 and x["status"] == "事後" for x in ms) and "+0／−0" in (d / "os1_compare_t.md").read_text(encoding="utf-8"),
             "(d) compare：同じ結果どうしは 差 0、「+0／−0」（7 条件 × 3 文）。plan の表にない比較なので「事後」")
        c.ok(len([x for x in cmp_["conds"] if x["run"] == "X"]) == len(eo.COND_PAIRS), "(d) compare：条件どうし（one 対 chunk など 7 組）も出る")
    rc3, _, e3 = call_eo(["compare", "--runs", f"A={d / 'os1_eval_t.json'},B0={d / 'os1_eval_t_b0.json'}", "--plan", plan_m4, "--out", "t2", "--out_dir", d])
    c.ok(rc3 == 2 and "conds" in e3, "(d) compare：条件を減らして測った結果（評価の設定が plan と違う）は、止まる")
    rc4, _, e4 = call_eo(["compare", "--runs", f"A={d / 'os1_eval_t.json'},X={d / 'os1_eval_t_bad_MISMATCH.json'}", "--plan", plan_m4, "--out", "t3", "--out_dir", d])
    c.ok(rc4 == 2 and "_MISMATCH" in e4 and not (d / "os1_compare_t3.json").exists(), "(d) compare：_MISMATCH の付いた結果は渡せない")
    c.eq(runlog.snapshot_dir(HERE / "results"), res_before, "llm/results は、前後で名前・大きさ・更新時刻が同じ")


# ---------------------------------------------------------------- M5 詰め物への依存（--with_model。表示が主。合否は 1 つだけ）

def m5(c: Check, out: Path) -> None:
    import torch
    from encoder import greedy, load_encoder, pad_len
    from feats import FEAT_DIM
    enc = load_encoder(ENC_RW)
    items = osk.make_eval_items(osk.parse_idx("mon"), ["one"])["one"]

    def forward(f: np.ndarray, T: int):
        x = torch.zeros(1, T, FEAT_DIM)
        x[0, : len(f)] = torch.as_tensor(f)
        with torch.no_grad():
            lp, ol = enc(x, torch.tensor([len(f)]))
        return lp[0, : int(ol[0])].float(), int(ol[0])

    t0 = time.time()
    changed, by_rem, worst_ok, worst_edge, n_edge = 0, {}, 0.0, 0.0, 0
    for it in items:
        f = it["feats"][0]
        a, ol = forward(f, pad_len(len(f)))                     # 1 本で入れたとき
        b, _ = forward(f, pad_len(len(f)) + 32)                 # 長い相手と同じバッチに入ったとき（詰め物が 32 フレーム増える）
        diff = float((a - b).abs().max())
        g = greedy(a, ol) != greedy(b, ol)
        changed += g
        rem = len(f) % 32
        if rem in (29, 30, 31, 0):
            n_edge += 1; worst_edge = max(worst_edge, diff)
            by_rem.setdefault(rem, []).append(g)
        else:
            worst_ok = max(worst_ok, diff)
    c.note(f"（表示だけ）mon の文の一筆 {len(items)} 本で、詰め物を 32 フレーム足したときに greedy の綴りが変わる数: {changed}（{time.time() - t0:.0f} 秒）")
    c.note(f"（表示だけ）長さを 32 で割った余りが 29・30・31・0 の本 {n_edge} 本: 出力の差の最大 {worst_edge:.2e}。"
           + "余りごとの、綴りが変わった数／本数: " + "、".join(f"{r} → {sum(v)}/{len(v)}" for r, v in sorted(by_rem.items())))
    c.note(f"余りが 29・30・31・0 以外の本 {len(items) - n_edge} 本: 出力の差の最大 {worst_ok:.2e}（これは合否を付ける。1e-4 以下）")
    c.ok(worst_ok <= 1e-4, f"余りが 29・30・31・0 以外の本（{len(items) - n_edge} 本）では、1 本で入れた出力と、バッチで入れた出力の差が 1e-4 以下（最大 {worst_ok:.2e}）")
    c.ok(len(items) == 200 and all(len(it["feats"]) == 1 for it in items), "一筆は、どの文もなぞり 1 本（mon の 200 文）")


# ---------------------------------------------------------------- M6 実行スクリプトの全部の段（--with_script。run_onestroke.sh smoke が通す）

SH_VARS = ("MINI", "DRY", "CORE", "QUICK", "RETRY", "TAG", "K", "N", "OUT", "SETS", "LR_ENC", "LR_LLM", "SEED", "SEED2", "FORMS", "JA_MIX", "CMP", "BACKUP")
ALL_STAGES = ["plan", "A", "enc", "rw", "encmon", "rwl", "enceval", "B0", "Bllm", "ctrl", "Bboth", "ctlnew", "compare"]


def m6(c: Check, out: Path) -> None:
    import shlex
    d = out / "m6"
    if d.exists():
        shutil.rmtree(d)
    traces = HERE.parent / "webapp" / "data" / "traces"
    res_before, tr_before = runlog.snapshot_dir(HERE / "results"), runlog.snapshot_dir(traces, with_hash=True)
    had_out = (HERE / "results" / "onestroke").exists()
    base_env = {k: v for k, v in os.environ.items() if k not in SH_VARS}
    base_env["SCRATCH"] = str(d)

    def sh(env: dict, stages: list, timeout: int = 5400) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(HERE / "run_onestroke.sh"), *stages], cwd=str(HERE), env=dict(base_env, **env), capture_output=True, text=True,
                              errors="replace", timeout=timeout)

    def cmds(text: str) -> list:
        return [shlex.split(line[2:]) for line in text.splitlines() if line.startswith("+ ")]

    # bash 3.2（macOS の /bin/bash）は、UTF-8 のロケールで、変数のすぐあとに日本語の文字が続くと、その 1 バイト目を変数の名前に含めてしまう
    # （"$PLAN。" が、ない変数として止まる）。そういう書き方（{ } で囲んでいない変数 ＋ 日本語）が、スクリプトにないことを確かめる
    import re
    src = (HERE / "run_onestroke.sh").read_text(encoding="utf-8")
    body = src[: src.index("  cat <<'EOF'\n")] + src[src.index("\nEOF\n}"):]             # 使い方の表示（展開されない所）は除く
    bad = [(body.count("\n", 0, m.start()) + 1, m.group(0)) for m in re.finditer(r"\$[A-Za-z_][A-Za-z0-9_]*(?=[^\x00-\x7f])", body)]
    c.eq(bad, [], "run_onestroke.sh に、{ } で囲んでいない変数のすぐあとに日本語が続く所がない（UTF-8 のロケールの bash 3.2 で止まる書き方）")

    # 段を付けなければ、使い方を表示して終わる
    r = sh({}, [])
    c.ok(r.returncode == 0 and "使い方" in r.stdout and not d.exists(), "段を付けなければ、使い方を表示して終わる（何も回さない）")
    r = sh({}, ["nazo"])
    c.ok(r.returncode == 2 and "知らない段" in r.stderr, "知らない段は、何も回さずに止まる")

    # (a) DRY=1 all：どの段のコマンドも表示され、何も実行されない
    r = sh({"DRY": "1"}, ["all"])
    cs = cmds(r.stdout)
    c.ok(r.returncode == 0 and all(f"==== 段 {s} ====" in r.stdout for s in ALL_STAGES), f"(a) DRY=1 all：全部の段が表示される（終了コード {r.returncode}）{r.stderr[-300:]}")
    c.ok(not d.exists() and runlog.snapshot_dir(HERE / "results") == res_before and (HERE / "results" / "onestroke").exists() == had_out,
         "(a) DRY=1：何も実行されない（results/ にも scratch にもファイルが増えない）")
    abs_out = str(HERE / "results" / "onestroke")
    fin = [x for x in cs if x[2] == "finetune_real.py"]
    c.eq(fin, [["python", "-B", "finetune_real.py", "--init", f"{abs_out}/os1_enc.pt", "--train", "words", "--replay", "mix", "--steps", "50", "--name", "os1_enc_rw"]],
         "(a) 表示された finetune_real.py のコマンド（--init <os1_enc.pt の絶対パス> --train words --replay mix --steps 50 --name os1_enc_rw）")
    scripts = [(x[2], x[3] if x[2] == "eval_onestroke.py" else "") for x in cs]
    want = {("eval_onestroke.py", "plan"): 1, ("eval_onestroke.py", "run"): 6, ("eval_onestroke.py", "enc"): 3, ("eval_onestroke.py", "compare"): 1,
            ("train_encoder_os.py", ""): 2, ("train_llm.py", ""): 4, ("finetune_real.py", ""): 1}
    c.eq({k: scripts.count(k) for k in want}, want, "(a) 表示されたコマンドの数（評価 6、読み取り部だけの評価 3、学習：読み取り部 2・一体型 4、P01 の追加学習 1、比較 1）")
    guards = [x[4] for x in cs if x[2:4] == ["eval_onestroke.py", "guard"]]
    c.ok(guards.count("vars") == 12 and guards.count("real") == 1 and guards.count("rw") == 1, f"(a) guard のコマンドも表示だけ（vars 12、real 1、rw 1: {guards.count('vars')}, {guards.count('real')}, {guards.count('rw')}）")

    def opt(x: list, name: str):
        return x[x.index(name) + 1] if name in x else None
    llm = {opt(x, "--name"): x for x in cs if x[2] == "train_llm.py"}
    c.eq(sorted(llm), ["os1_llm_Bboth_s1", "os1_llm_Bllm_s1", "os1_llm_ctlnew_s1", "os1_llm_ctrl_s1"], "(a) 一体型の学習の名前")
    fixed = {"--stage": "3", "--size": "small", "--init": str(FIX), "--max_stroke_frames": "1024", "--max_sent_frames": "1024", "--steps": "2500", "--batch": "8", "--lr": "2e-4",
             "--warmup": "50", "--seed": "1", "--save": "last", "--out_dir": "results/onestroke"}
    c.ok(all(opt(x, k_) == v for x in llm.values() for k_, v in fixed.items()), "(a) 一体型の 4 本は、更新数・バッチ・学習率・種・上限・保存の形が同じ（--save last、上限 1,024）")
    c.eq({n: (opt(x, "--forms"), opt(x, "--encoder")) for n, x in llm.items()},
         {"os1_llm_Bllm_s1": (osk.DEFAULT_FORMS, str(ENC_RW)), "os1_llm_ctrl_s1": ("chunk:1", str(ENC_RW)),
          "os1_llm_Bboth_s1": (osk.DEFAULT_FORMS, "<選ばれた読み取り部>"), "os1_llm_ctlnew_s1": ("chunk:1", "<選ばれた読み取り部>")},
         "(a) 違うのは形の割合と読み取り部だけ（選んだ記録がまだないので、新しい読み取り部は <選ばれた読み取り部> と表示）")
    runs_ = {opt(x, "--tag"): x for x in cs if x[2:4] == ["eval_onestroke.py", "run"]}
    c.ok(sorted(runs_) == ["A", "B0", "Bboth_s1", "Bllm_s1", "ctlnew_s1", "ctrl_s1"] and all(opt(x, "--plan") == "results/onestroke/os1_plan.json" and opt(x, "--also_alpha") == "0.5" for x in runs_.values())
         and opt(runs_["A"], "--check_against") == "results/llm_s3_small_en_mix_rw_fix_decode.json" and opt(runs_["B0"], "--encoder") == "<選ばれた読み取り部>"
         and all("--sets" not in x and "--limit" not in x for x in runs_.values()), "(a) 評価の 6 本は plan を渡す（文の組や条件は、コマンドに書かない）。A は --check_against 付き")
    enc_cmd = next(x for x in cs if x[2] == "train_encoder_os.py" and "--real" not in x)
    c.ok(opt(enc_cmd, "--init") == str(HERE / "results" / "enc_en_mix.pt") and opt(enc_cmd, "--steps") == "4000" and opt(enc_cmd, "--warmup") == "200" and opt(enc_cmd, "--max_frames") == "1024"
         and opt(enc_cmd, "--ja_mix") == osk.DEFAULT_JA_MIX and opt(enc_cmd, "--name") == "os1_enc", "(a) 読み取り部の学習のコマンド（enc_en_mix から、K 更新、上限 1,024）")
    r = sh({"DRY": "1", "TAG": "x9", "CORE": "1", "K": "1000"}, ["all"])
    cs = cmds(r.stdout)
    c.ok(r.returncode == 0 and any(x[2] == "finetune_real.py" and opt(x, "--name") == "os1_enc_rw_x9" and opt(x, "--init") == f"{abs_out}/os1_enc_x9.pt" for x in cs)
         and any(x[2:4] == ["eval_onestroke.py", "plan"] and opt(x, "--out") == "results/onestroke/os1_plan_x9.json" and "--core" in x and opt(x, "--K") == "1000" and opt(x, "--tag") == "x9" for x in cs)
         and not any(opt(x, "--name") == "os1_llm_ctlnew_s1_x9" for x in cs) and "ctlnew: CORE=1 なので飛ばす" in r.stdout and not d.exists(),
         "(a) TAG を付けると、全部の名前の終わりに札が付く。CORE=1 なら ctlnew を飛ばし、plan に --core が付く")
    by_locale = {loc: sh({"DRY": "1", "LC_ALL": loc}, ["all", "noise", "seeds", "ctrl_old", "encctl", "real40"]) for loc in ("C", "en_US.UTF-8")}
    c.ok(all(x.returncode == 0 and "unbound variable" not in x.stderr for x in by_locale.values()) and cmds(by_locale["C"].stdout) == cmds(by_locale["en_US.UTF-8"].stdout)
         and len(cmds(by_locale["C"].stdout)) > 40, "(a) ロケールが C でも UTF-8 でも、同じコマンドが表示される（日本語の知らせで止まらない）")
    r = sh({"DRY": "1"}, ["noise", "seeds", "ctrl_old", "encctl", "real40", "test", "smoke", "bench"])
    c.ok(r.returncode == 0 and len(cmds(r.stdout)) >= 20 and not d.exists() and runlog.snapshot_dir(HERE / "results") == res_before, f"(a) 任意の段と test・smoke・bench も、DRY=1 で表示だけできる（終了コード {r.returncode}）")
    r = sh({"DRY": "1", "SEED": "2"}, ["seeds"])
    c.ok(r.returncode == 2 and "SEED2" in r.stderr and not cmds(r.stdout), f"(a) SEED2 が SEED と同じなら、段 seeds は止まる（対照を、自分自身と比べない。終了コード {r.returncode}）")
    r, r0 = sh({"DRY": "1", "N": "10", "TAG": "x9"}, ["plan"]), sh({"DRY": "1"}, ["plan"])
    c.ok(r.returncode == 0 and "既定と違う変数: N=10 TAG=x9（" in r.stdout and r0.returncode == 0 and "変数は、どれも既定の値" in r0.stdout and "既定と違う変数" not in r0.stdout,
         "(a) 段 plan は、既定と違う変数を表示する（シェルに残っていた値が、気づかないまま plan に入らないように）")
    c.ok('if have "results/$name.pt" --role rw --manifest "results/${name}_finetune.json" --before "$ENC_OS"; then return 0; fi' in src
         and 'if have "$out" --role compare --eval "$out" "${now[@]}"; then return 0; fi' in src and 'now=(--runs "$runs" ${extra[@]+"${extra[@]}"})' in src,
         "段 rw・compare は、飛ばす前に、残っている出力が、この実行のもの（この os1_enc.pt から作った os1_enc_rw／今ある結果を全部比べた比較）かを確かめる")
    if (HERE / "results" / "onestroke" / "os1_plan.json").exists():
        c.note("（results/onestroke/os1_plan.json がもうあるので、「plan がないと A は動かない」は確かめていない）")
    else:
        for loc in ("C", "en_US.UTF-8"):
            r = sh({"LC_ALL": loc}, ["A"])
            c.ok(r.returncode == 2 and "決めごとのファイルがない: results/onestroke/os1_plan.json。先に" in r.stderr and runlog.snapshot_dir(HERE / "results") == res_before,
                 f"plan がないと、測る文に触る段（A）は動かない（ロケール {loc}。終了コード {r.returncode}）{r.stderr[-200:] if r.returncode != 2 else ''}")

    # (b) MINI=1 all：全部の段を、3 更新・3 文・CPU で実際に通す
    t0 = time.time()
    r = sh({"MINI": "1"}, ["all"])
    sec = time.time() - t0
    od = d / "mini" / "onestroke"
    if not c.ok(r.returncode == 0 and all(f"==== 段 {s} ====" in r.stdout for s in ALL_STAGES) and "終了: all" in r.stdout,
                f"(b) MINI=1 all が最後まで通る（終了コード {r.returncode}、{sec:.0f} 秒）\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}"):
        return
    c.note(f"(b) MINI=1 all（13 段。3 更新・3 文・CPU）{sec:.0f} 秒")
    names = sorted(p.name for p in od.iterdir())
    want = ["os1_plan_mini.json", "os1_eval_access.log", "os1_enc_rw_inputs_mini.json", "os1_enc_choice_mini.json", "os1_compare_exp1_mini.json", "os1_compare_exp1_mini.md"]
    want += [f"os1_eval_{t}_mini.{e}" for t in ("A", "B0", "Bllm_s1", "ctrl_s1", "Bboth_s1", "ctlnew_s1") for e in ("json", "md")]
    want += [f"os1_enceval_{t}_mini.{e}" for t in ("mon", "mon_rwl", "h3mon") for e in ("json", "md")]
    want += [f"{n}_mini{s}" for n in ("os1_enc", "os1_enc_rwl", "os1_llm_Bllm_s1", "os1_llm_ctrl_s1", "os1_llm_Bboth_s1", "os1_llm_ctlnew_s1") for s in LLM_FILES]
    c.eq(names, sorted(want), "(b) 出力のファイル（全部の段の分）")
    c.ok(sorted(p.name for p in d.iterdir()) == ["mini"] and sorted(p.name for p in (d / "mini").iterdir()) == ["onestroke"] and runlog.snapshot_dir(HERE / "results") == res_before
         and (HERE / "results" / "onestroke").exists() == had_out, "(b) 出力はすべて $SCRATCH/mini/onestroke の下（results/ には何も増えない）")

    def read(name: str) -> dict:
        return json.loads((od / name).read_text(encoding="utf-8"))
    plan = read("os1_plan_mini.json")
    c.ok(plan["mini"] and plan["tag"] == "mini" and plan["eval"]["sets"] == ["mon"] and plan["train"]["llm"]["N"] == 3 and plan["train"]["encoder"]["K"] == 3, "(b) plan は小さい形（--mini --sets mon、K=3、N=3、札 mini）")
    evals = {t: read(f"os1_eval_{t}_mini.json") for t in ("A", "B0", "Bllm_s1", "ctrl_s1", "Bboth_s1", "ctlnew_s1")}
    measured = set(osk.parse_idx("m1+m2"))
    c.ok(all(list(e["sets"]) == ["mon"] and e["sets"]["mon"]["n"] == 3 and not {x["idx"] for x in e["rows"]} & measured and e["plan"]["sha256"] == runlog.sha256_file(od / "os1_plan_mini.json")
             and not e["offplan"] and not e["mismatch"] and e["check_against"] is None and e["device"] == "cpu" for e in evals.values()),
         "(b) どの評価も、mon の 3 文だけ（m1・m2 は復号していない）。plan を読んで測っている。A の --check_against は付けていない")
    enc_sha, rw_sha = runlog.sha256_file(od / "os1_enc_mini.pt"), runlog.sha256_file(ENC_RW)
    choice = read("os1_enc_choice_mini.json")
    c.ok(choice["chosen"] == "after" and choice["chosen_sha256"] == enc_sha and choice["before"]["sha256"] == enc_sha and choice["after"]["sha256"] == enc_sha and not choice["forgot"],
         "(b) 小さい形では、P01 の追加学習の代わりに os1_enc を使う（選ばれた読み取り部 ＝ os1_enc_mini.pt）")
    c.eq({t: e["encoder"]["sha256"] for t, e in evals.items()},
         {"A": rw_sha, "Bllm_s1": rw_sha, "ctrl_s1": rw_sha, "B0": enc_sha, "Bboth_s1": enc_sha, "ctlnew_s1": enc_sha}, "(b) 役ごとの読み取り部（今の／新しい）")
    mans = {r_: read(f"os1_llm_{r_}_s1_mini_manifest.json") for r_ in ("Bllm", "ctrl", "Bboth", "ctlnew")}
    c.ok(all(m["args"]["steps"] == 3 and m["extra"]["step"] == 3 and m["args"]["save"] == "last" and m["args"]["batch"] == 2 and m["args"]["max_stroke_frames"] == 1024
             and m["files"]["init"]["sha256"] == runlog.sha256_file(FIX) for m in mans.values())
         and {r_: (m["args"]["forms"], m["files"]["encoder"]["sha256"]) for r_, m in mans.items()}
         == {"Bllm": (osk.DEFAULT_FORMS, rw_sha), "ctrl": ("chunk:1", rw_sha), "Bboth": (osk.DEFAULT_FORMS, enc_sha), "ctlnew": ("chunk:1", enc_sha)},
         "(b) 一体型の 4 本：3 更新・--save last・_fix から。違うのは形の割合と読み取り部だけ")
    c.ok(all(evals[f"{r_}_s1"]["train"]["args"] == mans[r_]["args"] and evals[f"{r_}_s1"]["ckpt"]["sha256"] == mans[r_]["files"]["out"]["sha256"] for r_ in mans), "(b) 学習した重みの評価の結果に、学習の記録が写っている")
    rwl = read("os1_enc_rwl_mini_manifest.json")
    c.ok(rwl["args"]["real"] == "words" and rwl["args"]["steps"] == 3 and rwl["args"]["sched"] == "const" and rwl["extra"]["real"]["n_items"] >= 1 and rwl["files"]["init"]["sha256"] == enc_sha,
         "(b) rwl（代わりの手段）は、判定に関係なく 3 ステップだけ動く")
    fin = [x for x in cmds(r.stdout) if x[2] == "finetune_real.py"]
    c.ok(len(fin) == 1 and fin[0][3:] == ["--init", str(od / "os1_enc_mini.pt"), "--train", "words", "--replay", "mix", "--steps", "50", "--name", "os1_enc_rw_mini"]
         and "P01 の追加学習は実行しない" in r.stdout and not (HERE / "results" / "os1_enc_rw_mini.pt").exists() and (od / "os1_enc_rw_inputs_mini.json").is_file(),
         "(b) rw は guard real だけを実行する（finetune_real.py は、コマンドを表示するだけ）")
    enc_mon = read("os1_enceval_mon_mini.json")
    c.ok(len(enc_mon["encoders"]) == 3 and [e["sha256"] for e in enc_mon["encoders"]][2] == enc_sha and len(read("os1_enceval_h3mon_mini.json")["encoders"]) == 2,
         "(b) enc は、同じ場所を 1 回だけ測る（4 つ渡して 3 つ）")
    cmp_ = read("os1_compare_exp1_mini.json")
    main = {x["id"]: x for x in cmp_["main"]}
    c.ok(cmp_["settings_check"] == {"ok": True, "allow_mismatch": False, "problems": []} and sorted(cmp_["runs"]) == ["A", "B0", "Bboth", "Bllm", "ctlnew", "ctrl"],
         f"(b) compare の設定の照合が通る（{cmp_['settings_check']['problems']}）")
    c.ok(sorted(main) == sorted(["H1", "H2", "H3", "H5", "H4a_Bboth", "H4a_Bllm", "H4b_Bllm", "H4b_Bboth"]) and all("by_scope" in x and x["status"] == "主な比較" and x["by_scope"]["all"]["n"] == 3 for x in main.values())
         and all("verdict" in main[k_] for k_ in main if k_.startswith("H4")) and all("p_holm" in main[k_] and main[k_]["holm_complete"] for k_ in ("H1", "H2", "H3", "H5")),
         "(b) compare：主な比較 8 個（H1・H2・H3・H5 と H4 の 4 組）が、3 文で計算されている")
    log_lines = (od / "os1_eval_access.log").read_text(encoding="utf-8").splitlines()
    c.ok(len(log_lines) == 13 and sum("\trun\t" in x for x in log_lines) == 6 and sum("\tenc\t" in x for x in log_lines) == 3, f"(b) os1_eval_access.log に、評価 6・読み取り部だけの評価 3・plan・guard・compare の行（{len(log_lines)} 行）")

    # もう一度回すと、どの段も「出力があるので飛ばす」になる
    snap = runlog.snapshot_dir(d)
    t0 = time.time()
    r = sh({"MINI": "1"}, ["all"])
    parts = r.stdout.split("==== 段 ")[1:]
    c.ok(r.returncode == 0 and len(parts) == 13 and all("出力があるので飛ばす" in x for x in parts) and r.stdout.count("出力があるので飛ばす") == 19 and not cmds(r.stdout)
         and runlog.snapshot_dir(d) == snap,
         f"(b) もう一度回すと、どの段も「出力があるので飛ばす」になる（{r.stdout.count('出力があるので飛ばす')} 個、{time.time() - t0:.0f} 秒。コマンドは 1 つも動かず、ファイルは変わらない）")
    # N=4 を付けて回すと、guard vars で止まる
    r = sh({"MINI": "1", "N": "4"}, ["all"])
    c.ok(r.returncode == 2 and "N が plan と違う" in r.stderr and "==== 段 A ====" not in r.stdout and runlog.snapshot_dir(d) == snap, f"(b) N=4 を付けて回すと、guard vars で止まる（終了コード {r.returncode}）")
    r = sh({"MINI": "1", "N": "4"}, ["Bllm"])
    c.ok(r.returncode == 2 and "N が plan と違う" in r.stderr and runlog.snapshot_dir(d) == snap, "(b) 段を 1 つだけ回しても、変数が plan と違えば止まる")
    # 残っている出力の設定が plan と違えば、飛ばさずに止まる（学習の記録を 1 か所書き換えた写しで確かめる）
    d2 = out / "m6b"
    if d2.exists():
        shutil.rmtree(d2)
    shutil.copytree(d, d2)
    mp = d2 / "mini" / "onestroke" / "os1_llm_ctrl_s1_mini_manifest.json"
    m_ = json.loads(mp.read_text(encoding="utf-8"))
    m_["args"]["seed"] = 2
    mp.write_text(json.dumps(m_, ensure_ascii=False), encoding="utf-8")
    r = subprocess.run(["bash", str(HERE / "run_onestroke.sh"), "ctrl"], cwd=str(HERE), env=dict(base_env, SCRATCH=str(d2), MINI="1"), capture_output=True, text=True, errors="replace", timeout=600)
    c.ok(r.returncode == 2 and "--seed が plan と違う" in r.stderr and "出力があるので飛ばす" not in r.stdout, f"(b) 残っている出力の設定が plan と違えば、飛ばさずに止まる（guard run。終了コード {r.returncode}）")
    (d2 / "mini" / "onestroke" / "os1_llm_Bllm_s1_mini_manifest.json").unlink()
    r = subprocess.run(["bash", str(HERE / "run_onestroke.sh"), "Bllm"], cwd=str(HERE), env=dict(base_env, SCRATCH=str(d2), MINI="1"), capture_output=True, text=True, errors="replace", timeout=600)
    c.ok(r.returncode == 2 and "途中で止まっている" in r.stderr, f"(b) 終わりの記録がなく、途中の出力だけ残っているときは、上書きせずに止まる（終了コード {r.returncode}）")
    od2 = d2 / "mini" / "onestroke"

    def sh2(stages: list, **env) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(HERE / "run_onestroke.sh"), *stages], cwd=str(HERE), env=dict(base_env, SCRATCH=str(d2), MINI="1", **env), capture_output=True, text=True,
                              errors="replace", timeout=1800)
    # 残っている比較が、今ある結果と違う組み合わせを比べたものなら、飛ばさずに止まる（途中で 1 回出した比較を、最後の比較にしない）
    cmp_path = od2 / "os1_compare_exp1_mini.json"
    cj = json.loads(cmp_path.read_text(encoding="utf-8").replace(json.dumps(str(od.resolve()))[1:-1], json.dumps(str(od2.resolve()))[1:-1]))    # 場所を、写しのフォルダに直す
    cmp_path.write_text(json.dumps(cj, ensure_ascii=False), encoding="utf-8")
    r = sh2(["compare"])
    c.ok(r.returncode == 0 and "出力があるので飛ばす" in r.stdout and not cmds(r.stdout), f"(b) 残っている比較が、今ある結果を全部比べたものなら、飛ばす（終了コード {r.returncode}）{r.stderr[-300:]}")
    cj["runs"].pop("ctlnew")
    cmp_path.write_text(json.dumps(cj, ensure_ascii=False), encoding="utf-8")
    r = sh2(["compare"])
    c.ok(r.returncode == 2 and "CMP=" in r.stderr and "増えたもの: ctlnew" in r.stderr and "出力があるので飛ばす" not in r.stdout and not cmds(r.stdout),
         f"(b) 残っている比較が、今ある結果の一部しか比べていなければ、飛ばさずに止まって「CMP=<別の名前>」と知らせる（終了コード {r.returncode}）")
    r = sh2(["compare"], CMP="exp1b")
    cb = json.loads((od2 / "os1_compare_exp1b_mini.json").read_text(encoding="utf-8")) if (od2 / "os1_compare_exp1b_mini.json").is_file() else {}
    c.ok(r.returncode == 0 and sorted(cb.get("runs", {})) == ["A", "B0", "Bboth", "Bllm", "ctlnew", "ctrl"] and cb["settings_check"]["ok"] and json.loads(cmp_path.read_text(encoding="utf-8")) == cj,
         f"(b) CMP=exp1b を付けると、今ある結果を全部比べ直す。前の比較は、そのまま残る（終了コード {r.returncode}）{r.stderr[-300:]}")
    # RETRY=1：途中で止まった段だけを回し直す。残りは消さずに broken_<時刻>/ に移る（読み取り部の 3 更新で確かめる）
    (od2 / "os1_enc_mini_manifest.json").unlink()
    r = sh2(["enc"])
    c.ok(r.returncode == 2 and "途中で止まっている" in r.stderr and "RETRY=1" in r.stderr and (od2 / "os1_enc_mini.pt").is_file() and not list(od2.glob("broken_*")),
         f"(b) RETRY=1 を付けなければ、途中で止まった段は止まる（残りはそのまま。終了コード {r.returncode}）")
    r = sh2(["enc"], RETRY="1")
    broken = sorted(x for x in od2.glob("broken_*") if x.is_dir())
    moved = sorted(x.name for x in broken[0].iterdir()) if broken else []
    c.ok(r.returncode == 0 and len(broken) == 1 and moved == sorted(f"os1_enc_mini{x}" for x in LLM_FILES if x != "_manifest.json") and "途中で止まった実行の残り 4 個" in r.stdout
         and all((od2 / f"os1_enc_mini{x}").is_file() for x in LLM_FILES) and len([x for x in cmds(r.stdout) if x[2] == "train_encoder_os.py"]) == 1,
         f"(b) RETRY=1 を付けると、残り（.pt・.log・_history.json・_lengths.jsonl）を broken_<時刻>/ に移してから、その段を最初から回し直す（終了コード {r.returncode}。移したもの {moved}）{r.stderr[-300:]}")
    r = sh2(["enc"])
    c.ok(r.returncode == 0 and "出力があるので飛ばす" in r.stdout and not cmds(r.stdout), "(b) 回し直した段は、設定の照合（guard run）を通って、次からは飛ばされる")
    for loc in ("C", "en_US.UTF-8"):
        r = subprocess.run(["bash", str(HERE / "run_onestroke.sh"), "plan"], cwd=str(HERE), env=dict(base_env, SCRATCH=str(HERE / "results" / "x"), MINI="1", DRY="1", LC_ALL=loc),
                           capture_output=True, text=True, errors="replace", timeout=600)
        c.ok(r.returncode == 2 and "results の下" in r.stderr and "unbound variable" not in r.stderr, f"(b) MINI=1 の出力先が results の下を指していたら止まる（ロケール {loc}。終了コード {r.returncode}）")

    # (c) 前後で、今のフォルダの llm/results と webapp/data/traces が同じ
    c.eq(runlog.snapshot_dir(HERE / "results"), res_before, "(c) llm/results は、前後で名前・大きさ・更新時刻が同じ")
    c.eq(runlog.snapshot_dir(traces, with_hash=True), tr_before, "(c) webapp/data/traces は、前後で同じ（読むだけ）")


# ---------------------------------------------------------------- 入口

TESTS = [
    ("T0", "記録の道具（runlog）", t0),
    ("T1", "ローマ字の一貫性", t1),
    ("T2", "合成の再現性", t2),
    ("T3", "離れた形が綴り全体をもれなく覆う", t3),
    ("T4", "長さと外した数", t4),
    ("T5", "データの流れ", t5),
    ("T6", "バッチの形", t6),
    ("T7", "評価の軌跡と文の分け方", t7),
    ("T8", "統計の計算、集計、比較の向き", t8),
    ("T9", "試し画面の JSON", t9),
    ("T10", "CTCGuide と入力の形", t10),
    ("T11", "評価だけの加工（cut1・onep）", t11),
    ("T12", "設定の照合（plan・guard）", t12),
    ("T13", "学習用の文との近さの印", t13),
]
MODEL_TESTS: list = [                                # --with_model の検査（M1〜M5）
    ("M1", "読み取り部の数ステップ", m1),
    ("M2", "一体型の数ステップ", m2),
    ("M3", "重みの照合", m3),
    ("M4", "3 文の評価（mon の文）", m4),
    ("M5", "詰め物への依存", m5),
]
SCRIPT_TESTS: list = [                               # --with_script の検査（M6）。run_onestroke.sh smoke が、M1〜M5 のあとに通す
    ("M6", "実行スクリプトの全部の段（DRY=1 と MINI=1 の all）", m6),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="一筆入力の実験 1 の自己検査")
    ap.add_argument("--out_dir", default=str(Path(tempfile.gettempdir()) / "nazori_onestroke" / "test"), help="検査が書いてよい場所")
    ap.add_argument("--only", default="", help="動かす検査の名前（例 T1,T7）。空なら全部")
    ap.add_argument("--with_model", action="store_true", help="モデルを使う検査（M1〜M5）も動かす")
    ap.add_argument("--with_script", action="store_true", help="実行スクリプトの検査（M6：run_onestroke.sh を DRY=1 と MINI=1 で通す。CPU で 10 分ほど）も動かす")
    ap.add_argument("--list", action="store_true", help="検査の一覧を表示して終わる")
    args = ap.parse_args()
    tests = TESTS + (MODEL_TESTS if args.with_model else []) + (SCRIPT_TESTS if args.with_script else [])
    if args.list:
        for name, title, _ in TESTS + MODEL_TESTS + SCRIPT_TESTS:
            print(name, title)
        if PLANNED:
            print("まだない検査:", "、".join(PLANNED))
        return 0
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    unknown = [x for x in only if x not in [t[0] for t in tests]]
    if unknown:
        ap.error(f"知らない検査: {unknown}（--list で一覧。M1〜M5 は --with_model、M6 は --with_script が要る）")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"出力先: {out}", flush=True)

    results, t_all = [], time.time()
    for name, title, fn in tests:
        if only and name not in only:
            continue
        print(f"[{name}] {title}", flush=True)
        c, t_start = Check(name), time.time()
        try:
            fn(c, out)
        except Exception:                            # noqa: BLE001
            c.ok(False, "検査の途中で例外が出た\n" + traceback.format_exc())
        sec = time.time() - t_start
        print(f"  → {'合格' if not c.fails else '不合格'}（確かめた数 {c.n}、不合格 {len(c.fails)}、{sec:.1f} 秒）", flush=True)
        results.append((name, title, c, sec))

    print("\n==== まとめ ====")
    for name, title, c, sec in results:
        print(f"  {name:4s} {'合格  ' if not c.fails else '不合格'} {sec:6.1f} 秒  {title}")
    if not only and PLANNED:
        print("  まだない検査:", "、".join(PLANNED))
    n_fail = sum(bool(c.fails) for _, _, c, _ in results)
    print(f"合計 {time.time() - t_all:.1f} 秒。{'すべて合格' if not n_fail else f'不合格 {n_fail} 件'}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
