"""後方互換の検査（一筆入力の実験 1）。控え（変更の前のプログラム）と、今のプログラムを比べる。pytest は使わない、ふつうのスクリプト。

  python -B test_backcompat.py --backup ~/Downloads/人工知能演習_控え_2026-12-13/nazori --work <書いてよい場所> [--only BC0,BC3] [--slow]
  → 検査ごとに「合格／不合格」を表示する。1 つでも不合格なら終了コード 1。

  BC0  変えないはずのファイルが控えと同じ（sha256。例外は llm/train_llm.py・llm/README.md と、一筆の試しの webapp/server.py・webapp/README.md だけ）
  BC1  足しただけ（train_llm.py と README.md で、控えの行が、行頭の空白を無視して、すべて同じ順で残っている）
  BC2  引数の既定（train_llm.py の引数のうち、控えにあるものは、名前・既定・型・選択肢が同じ）
  BC3  データ生成の指紋が同じ（ローマ字、合成、特徴量、開発用データ、学習データの流れ、バッチ、CTC の点数）
  BC4  train_llm.py を通しで比べる（控えの写しと今の写しで同じ引数 → 重み・履歴・ログが同じ。--save last、--forms、
       今のプログラムが作った重みを、控えの写しの eval_llm.load で読める）
  BC5  train_encoder_os.py を縮めると（short だけ・上限 256）、既存の train_encoder.py --data mix と同じ学習になる
  BC6  （--slow のときだけ）eval_decode.py を、控えの写しと今の写しで動かすと、合成の部分の結果が同じ
       （_fix の文節ごとの復号。これまで何度も測った条件で、値は表示しない。CPU で 4 分ほど）
  BC7  触っていないこと（検査の前後で、今のフォルダの llm/results・llm/data・webapp/data と控えのフォルダが同じ）

進め方：控えと今のプログラム（common・llm・webapp・decoder・rq1 の .py と .sh）を、--work の下の old/nazori・new/nazori に写して、
写しを python -B で動かす。控えのフォルダの中では何も実行しない（__pycache__ を作らない）。
  ・llm/data は、今のフォルダの data へのリンク（読むだけ）。llm/results は、空の本物のフォルダ（写しの中の実行が書く場所）。
  ・.py・.sh 以外で読み込みに要るものも、今のフォルダへのリンク（読むだけ）として両方の写しに足す：
    rq1/results/vocab（webapp/wordlist.py が、読み込んだ時点で ja_tanaka.csv を読む）、
    webapp/sentences.json・sentences_eval2.json・sentences_pool.json（実データの文を引く）、webapp/data（収集した実データ）。
  ・重みは、今のフォルダの絶対パスで渡す（読むだけ）。
  ・写しの中で corpus.py・prep_futo.py・finetune_real.py は動かさない。学習は CPU で、スレッドは 1 つにそろえる。
出力は --work にだけ書く（既定は、一時フォルダの下の nazori_onestroke/bc）。--work の下の old・new・run は、始めに作り直す。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True                      # -B を付け忘れても __pycache__ を増やさない

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
NOW = HERE.parent                                   # 今の nazori フォルダ
sys.path.insert(0, str(HERE))
import runlog  # noqa: E402

DEFAULT_BACKUP = Path.home() / "Downloads" / "人工知能演習_控え_2026-12-13" / "nazori"
CODE_DIRS = ("common", "llm", "webapp", "decoder", "rq1")
CODE_SUFFIXES = (".py", ".sh")
PRUNE = ("llm/data", "llm/results", "webapp/data", "rq1/results", "decoder/results")     # 写しでは、プログラムを探さない場所
LINKS = ("llm/data", "rq1/results/vocab", "webapp/sentences.json", "webapp/sentences_eval2.json", "webapp/sentences_pool.json",
         "webapp/data")                             # 今のフォルダへのリンク（読むだけ）として、両方の写しに足すもの
CHANGED_OK = ("llm/train_llm.py", "llm/README.md", "webapp/server.py", "webapp/README.md", "llm/eval_llm.py")  # 変えてよい既存のファイル（行を足すだけ）。webapp の 2 つは一筆の試し（実験 0）。eval_llm.py はつなぎ部の形（--proj、2026-12-14）
SAME_BY_DEFAULT = ("llm/feats.py", "llm/encoder.py")   # 2026-12-15：行を書き換えたが、既定の動きは同じファイル（複製の上限を変える NAZORI_MAX_EXTRA と、英語の重なる語を外す double=False を足した）。動きが同じことは BC3 で確かめる
NEW_FILES = tuple(f"llm/{n}" for n in ("onestroke.py", "runlog.py", "train_encoder_os.py", "eval_onestroke.py", "bench_onestroke.py",
                                       "run_onestroke.sh", "test_onestroke.py", "test_backcompat.py", "eval_pilot.py",
                                       "realsynth.py", "run_realsynth.sh", "vm_sync_os.sh", "run_vm_size.sh", "vm_fetch_os.sh", "projnorm.py", "run_projfix.sh", "run_lead_night.sh", "eval_multi.py", "fix_readings.py", "run_merge.sh")) + (
    "webapp/build_onestroke_pilot.py", "webapp/pilot/onestroke_pilot.html",
    "webapp/pilot/onestroke_pilot_set2.html", "webapp/pilot/stimuli_set2.json", "webapp/pilot/onestroke_collect.html",
    "webapp/pilot/onestroke_collect_multi.html", "webapp/sentences_skip.json",
    "llm/data/sentences_train_r2.jsonl", "llm/data/words_r2.jsonl", "llm/data/fix_readings_r2.md")          # 一筆の試し（実験 0）。続けてなぞる収集の画面（2026-12-15）
NEW_PREFIXES = ("llm/results/onestroke/", "llm/results/os1_",       # 新しい出力の場所
                "llm/results/os2_", "llm/results/llm_s3_small_en_mix_rw_fix__os", "llm/results/vm/",
                "webapp/data_pilot/", "webapp/data_onestroke/", "llm/results/projfix/", "llm/results/collect/", "llm/results/merge/")   # 一筆の試し・一筆の収集で集めた本物のなぞり   # 本物に近い合成（run_realsynth.sh）と VM の回収先（2026-12-14）
WATCHED = ("llm/results", "llm/data", "webapp/data")               # BC7 が、前後で同じことを確かめる場所（今のフォルダ）
THREADS = {"OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

# まだない検査（あとの段で足したら、ここから消す）
PLANNED: list[str] = []


class Check:
    """検査 1 つの中の、合否の記録（test_onestroke.py と同じ形）。"""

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

    def note(self, msg: str) -> None:
        print(f"    {msg}", flush=True)


# ---------------------------------------------------------------- 写しを作る

def tree_files(root: Path) -> list[str]:
    """root の下のファイルの相対パス（__pycache__ と .DS_Store を除く。リンクはたどらない）。"""
    out = []
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(names):
            if name != ".DS_Store":
                out.append((Path(d) / name).relative_to(root).as_posix())
    return out


def code_files(root: Path) -> list[str]:
    """写しに入れるプログラム（CODE_DIRS の下の .py と .sh）の相対パス。"""
    out = []
    for top in CODE_DIRS:
        for d, dirs, names in os.walk(root / top):
            rel = Path(d).relative_to(root).as_posix()
            dirs[:] = sorted(x for x in dirs if x != "__pycache__" and f"{rel}/{x}" not in PRUNE)
            for name in sorted(names):
                if name.endswith(CODE_SUFFIXES):
                    out.append(f"{rel}/{name}")
    return out


def check_work(work: Path, backup: Path) -> None:
    """--work が、今のフォルダ・控えのフォルダの中や上にないことを確かめる（始めに old・new・run を消して作り直すため）。"""
    w = work.resolve()
    for root in (NOW.resolve(), backup.resolve()):
        if w == root or root in w.parents or w in root.parents:
            raise SystemExit(f"--work（{w}）を、今のフォルダや控えのフォルダの中・上に置かない（{root}）")


def make_copies(backup: Path, work: Path) -> dict:
    """控えと今のプログラムを、work/old/nazori・work/new/nazori に写す。返り値は {"old": 場所, "new": 場所, "run": 検査が書く場所}。

    写すのは .py と .sh だけ。llm/results は空の本物のフォルダ。LINKS は、どちらの写しでも今のフォルダへのリンク（読むだけ）。
    """
    check_work(work, backup)
    work.mkdir(parents=True, exist_ok=True)
    for name in ("old", "new", "run"):
        if (work / name).is_symlink():
            raise SystemExit(f"{work / name} がリンクになっている（消さずに止まる）")
        if (work / name).exists():
            shutil.rmtree(work / name)              # 中のリンクは、リンクだけが消える（指す先は消えない）
    roots = {"old": work / "old" / "nazori", "new": work / "new" / "nazori"}
    for key, src in (("old", backup), ("new", NOW)):
        dst = roots[key]
        for rel in code_files(src):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, dst / rel)
        (dst / "llm" / "results").mkdir(parents=True, exist_ok=True)
        for rel in LINKS:
            target = NOW / rel
            if not target.exists():
                raise SystemExit(f"リンクの先がない: {target}")
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(target, dst / rel)
    (work / "run").mkdir()
    return {**roots, "run": work / "run"}


def run_py(script: Path, args: list, cwd: Path, timeout: int = 3600) -> subprocess.CompletedProcess:
    """スクリプトを別のプロセスで動かす（-B、保存済みのモデルだけ、スレッドは 1 つ）。"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", **THREADS)
    return subprocess.run([sys.executable, "-B", str(script), *[str(a) for a in args]], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=timeout)


def tail(r: subprocess.CompletedProcess, n: int = 1500) -> str:
    return (r.stdout[-n:] + "\n" + r.stderr[-n:]).strip()


# ---------------------------------------------------------------- BC0 変えないはずのファイルが控えと同じ

def bc0(c: Check, ctx: dict) -> None:
    backup = ctx["backup"]
    bak, now = tree_files(backup), tree_files(NOW)
    now_set = set(now)
    missing = [r for r in bak if r not in now_set]
    diff, changed_ok, by_default = [], [], []
    for r in bak:
        if r in missing:
            continue
        a, b = backup / r, NOW / r
        if a.stat().st_size != b.stat().st_size or runlog.sha256_file(a) != runlog.sha256_file(b):
            (changed_ok if r in CHANGED_OK else by_default if r in SAME_BY_DEFAULT else diff).append(r)
    c.ok(len(bak) > 0, f"控えにファイルがある（{len(bak)} 個。__pycache__ と .DS_Store を除く）")
    c.eq(missing, [], "控えにあって、今のフォルダにないファイル")
    c.eq(diff, [], "控えと中身（sha256）が違うファイル")
    for r in diff:
        st = (NOW / r).stat()
        c.note(f"違う: {r}（今の更新時刻 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime))}、大きさ {st.st_size}。"
               f"控えは {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime((backup / r).stat().st_mtime))}、{(backup / r).stat().st_size}）")
    c.note(f"控えの {len(bak)} 個のうち、同じ {len(bak) - len(missing) - len(diff) - len(changed_ok) - len(by_default)} 個。"
           f"変えてよい {len(CHANGED_OK)} つ（{', '.join(CHANGED_OK)}）のうち、控えと違うもの: {changed_ok or 'なし'}")
    if by_default:
        c.note(f"書き換えたが、既定の動きは同じはずのファイル: {by_default}（動きが同じことは BC3 で確かめる。BC3 も必ず動かす）")

    only_now = [r for r in now if r not in set(bak)]
    known = [r for r in only_now if r in NEW_FILES or r.startswith(NEW_PREFIXES)]
    other = [r for r in only_now if r not in known]
    c.note(f"今のフォルダにだけあるファイル {len(only_now)} 個: 新しいプログラム {[r for r in known if r in NEW_FILES]}、"
           f"新しい出力（results/onestroke・results/os1_*）{sum(r not in NEW_FILES for r in known)} 個")
    if other:
        c.note("＊＊ 注意 ＊＊ 新しいプログラム・新しい出力のどちらでもないファイルが、今のフォルダにだけある（不合格にはしない）:")
        for r in other[:20]:
            c.note(f"      {r}")
        if len(other) > 20:
            c.note(f"      …ほか {len(other) - 20} 個")
    tr = sorted(r for r in only_now if r.startswith("webapp/data/traces/") and r.endswith(".jsonl"))
    if tr:
        c.note(f"＊＊＊＊ 注意 ＊＊＊＊ webapp/data/traces/ に、控えのあとで .jsonl が増えている: {tr}")
        c.note("          既存の読み込み（eval_encoder.load_trials など）が拾うので、これまでの P01 の値が変わる。P01 の追加学習（rw）も止まる")


# ---------------------------------------------------------------- BC1 足しただけ

INDENT_CHANGED = {"llm/train_llm.py": [142, 143, 144, 145], "llm/README.md": [], "webapp/server.py": [], "webapp/README.md": [], "llm/eval_llm.py": []}    # 字下げだけ変わってよい行（控えの行番号。データの分かれ道の 3 行）


def kept_in_order(old_lines: list[str], new_lines: list[str]) -> tuple:
    """控えの行が、行頭の空白を無視して、すべて同じ順で今のファイルに残っているか。

    前から順に、いちばん早く合う行に対応づける。返り値は（残っていない最初の行の番号（1 から。全部残っていれば None）, [(控えの行番号, 今の行番号), …]）。
    """
    j, pairs = 0, []
    for i, line in enumerate(old_lines):
        key = line.lstrip(" \t")
        while j < len(new_lines) and new_lines[j].lstrip(" \t") != key:
            j += 1
        if j == len(new_lines):
            return i + 1, pairs
        pairs.append((i + 1, j + 1))
        j += 1
    return None, pairs


def bc1(c: Check, ctx: dict) -> None:
    for rel in CHANGED_OK:
        old = (ctx["backup"] / rel).read_text(encoding="utf-8").split("\n")
        new = (NOW / rel).read_text(encoding="utf-8").split("\n")
        lost, pairs = kept_in_order(old, new)
        if not c.ok(lost is None, f"{rel}：控えの行が、行頭の空白を無視して、すべて同じ順で残っている"
                                  + ("" if lost is None else f"（残っていない最初の行: 控えの {lost} 行目 {old[lost - 1]!r}）")):
            continue
        moved = [i for i, j in pairs if old[i - 1] != new[j - 1]]
        c.eq(moved, INDENT_CHANGED[rel], f"{rel}：字下げが変わった行（控えの行番号）")
        used = {j for _, j in pairs}
        added = [j for j in range(1, len(new) + 1) if j not in used]
        c.eq(len(new) - len(old), len(added), f"{rel}：増えた行の数 ＝ 今の行数 − 控えの行数")
        c.note(f"{rel}：控え {len(old) - 1} 行 → 今 {len(new) - 1} 行。足した行 {len(added)}、字下げだけ変わった行 {len(moved)}")
    lost, pairs = kept_in_order(["a", "  b", "c"], ["a", "x", "b", "    c", "y"])
    c.ok(lost is None and pairs == [(1, 1), (2, 3), (3, 4)], "作り物：行を足しても、字下げを変えても「残っている」")
    c.ok(kept_in_order(["a", "b", "c"], ["a", "c", "b"])[0] == 3 and kept_in_order(["a", "b"], ["a", "b2"])[0] == 2 and kept_in_order(["a", "a"], ["a"])[0] == 2,
         "作り物：順番を入れ替えた・書き換えた・消した行は「残っていない」")


# ---------------------------------------------------------------- BC2 引数の既定

NEW_ARGS = {"--forms": {"default": "''"}, "--max_stroke_frames": {"type": "int", "default": "256"},
            "--save": {"default": "'best'", "choices": "['best', 'last']"}, "--out_dir": {"default": "''"},
            "--overwrite": {"action": "'store_true'"},
            "--synth": {"default": "'v1'", "choices": "['v1', 'real', 'stitch', 'stitcho', 'stitchod']"},
            "--merge_p": {"default": "'0.1,0.9'"}, "--p_iphone": {"type": "float", "default": "0.0"}, "--corpus": {"default": "''"},
            "--proj": {"default": "'plain'", "choices": "['plain', 'ln']"},
            "--lead": {"default": "'none'", "choices": "['none', 'ctx', 'bos']"}}  # train_llm.py に足した引数（help を除いた書き方）。--synth・--proj は 2026-12-14、--lead は 12-15 追加


def arg_table(src: str) -> list[tuple]:
    """ソースの中の add_argument(…) を、書いた順に読み取る（ast）。[(名前, {キーワード: 値の書き方}), …]。help は見ない。"""
    import ast
    calls = [n for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"]
    out = []
    for n in sorted(calls, key=lambda n: (n.lineno, n.col_offset)):
        names = [ast.literal_eval(a) for a in n.args]
        out.append((" ".join(names), {kw.arg: ast.unparse(kw.value) for kw in n.keywords if kw.arg != "help"}))
    return out


def bc2(c: Check, ctx: dict) -> None:
    rel = "llm/train_llm.py"
    old = arg_table((ctx["backup"] / rel).read_text(encoding="utf-8"))
    new = arg_table((NOW / rel).read_text(encoding="utf-8"))
    new_d = dict(new)
    c.ok(len(old) == 20 and len({k for k, _ in old}) == len(old) and len({k for k, _ in new}) == len(new), f"控えの引数は 20 個で、名前の重なりはない（控え {len(old)}、今 {len(new)}）")
    for name, spec in old:
        c.ok(name in new_d and new_d[name] == spec, f"引数 {name}：既定・型・選択肢などが同じ（控え {spec} ／ 今 {new_d.get(name)}）")
    c.eq([k for k, _ in new if k in dict(old)], [k for k, _ in old], "控えにある引数の並びも同じ")
    c.eq([(k, v) for k, v in new if k not in dict(old)], list(NEW_ARGS.items()), "足した引数は 11 個（--forms・--max_stroke_frames・--save・--out_dir・--overwrite・--synth・--merge_p・--p_iphone・--corpus・--proj・--lead）で、既定は「これまでの道」")
    t = arg_table('ap.add_argument("--a", type=int, default=3, help="x")\nap.add_argument("--b", action="store_true")\n')
    c.eq(t, [("--a", {"type": "int", "default": "3"}), ("--b", {"action": "'store_true'"})], "作り物：add_argument の読み取り（help は見ない）")


# ---------------------------------------------------------------- BC3 データ生成の指紋

PROBE_SRC = r'''"""データ生成の指紋（test_backcompat.py の BC3 が書き出して、控えの写しと今の写しで 1 回ずつ動かす）。モデルの重みは読まない。

  python -B bc3_probe.py --root <写しの nazori フォルダ> --out <json>
"""
import argparse, hashlib, json, os, random, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
args, _ = ap.parse_known_args()
ROOT = Path(args.root)
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path[:0] = [str(ROOT / "llm"), str(ROOT / "common")]          # 子プロセス（spawn）でも同じ場所から読むように、先頭で入れる


def h(*arrs) -> str:
    import numpy as np
    m = hashlib.sha256()
    for a in arrs:
        if isinstance(a, (str, bytes)):
            m.update(a.encode() if isinstance(a, str) else a)
        else:
            a = np.ascontiguousarray(np.asarray(a)); m.update(str(a.dtype).encode()); m.update(str(a.shape).encode()); m.update(a.tobytes())
    return m.hexdigest()[:16]


def main():
    import numpy as np, torch
    from torch.utils.data import DataLoader
    import encoder, feats, swipe_llm, synth2, kana_romaji, train_llm, decode
    for m in (encoder, feats, swipe_llm, synth2, kana_romaji, train_llm, decode):
        assert Path(m.__file__).resolve().is_relative_to(ROOT.resolve()), m.__file__       # 写しの中のプログラムを読んでいること
    out = {}
    test = encoder.Corpus("test")
    readings = [c["reading"] for s in test.sents for c in s["chunks"]] + ["".join(c["reading"] for c in s["chunks"]) for s in test.sents]
    out["kana_to_romaji"] = h(*[kana_romaji.kana_to_romaji(r, st) for r in readings for st in ("hepburn", "kunrei")])

    # synth_stroke：1 キー・重なる文字・長い綴りを含む 500 本 × 止まりの設定 3 つ
    keys = ["a", "k", "nn", "aa", "kitte", "kite", "gakkounihaitta", "to-kyo-", "oo", "ppp", "nnn", "sshi"]
    keys += [kana_romaji.kana_to_romaji("".join(c["reading"] for c in s["chunks"]), "hepburn") for s in test.sents[:88]]      # 長い綴り（文全体）
    keys += [c[st] for s in test.sents[100:] for c in s["chunks"] for st in ("hepburn", "kunrei")][: 500 - len(keys)]
    assert len(keys) == 500
    for name, cfg in (("default", synth2.DwellConfig()), ("no_dwell", synth2.NO_DWELL), ("always_pause", synth2.ALWAYS_PAUSE)):
        rng = np.random.default_rng(5)
        out["synth_stroke_" + name] = h(*[synth2.synth_stroke(k, encoder.POS, rng, dwell=cfg, **synth2.random_style(rng)) for k in keys])

    rng = np.random.default_rng(99)                                   # eval_decode.py・eval_llm.py と同じ流れ（800 文を全部）
    trs = [swipe_llm.synth_sentence(s, rng, dwell=synth2.DwellConfig()) for s in test.sents]
    ends = trs[:5] + trs[-5:]
    out["synth_sentence_rng99_first5"] = h(*[t for tr in trs[:5] for t in tr])
    out["synth_sentence_rng99_last5"] = h(*[t for tr in trs[-5:] for t in tr])
    out["featurize"] = h(*[feats.featurize(t) for tr in ends for t in tr])
    out["featurize_no_dwell"] = h(*[feats.featurize(t, no_dwell=True) for tr in ends for t in tr])
    out["dev_items_50"] = h(*[x for it in encoder.dev_items(50) for x in (it["keys"], it["traj"])])
    out["futo_dev_items_20"] = h(*[x for it in encoder.futo_dev_items(20) for x in (it["keys"], it["traj"])])
    for name, mk in (("StrokeSamples", lambda: encoder.StrokeSamples(seed=1)), ("FutoSamples", lambda: encoder.FutoSamples(seed=1)),
                     ("MixSamples", lambda: encoder.MixSamples(seed=1, p_futo=0.5))):
        for w in (0, 2):
            it = iter(DataLoader(mk(), batch_size=None, num_workers=w))
            out[f"{name}_w{w}"] = h(*[np.asarray(x) for _ in range(30) for x in next(it)])
            del it
    random.seed(0); it = encoder.bucketed_batches(iter(encoder.StrokeSamples(seed=3)), 16, pool=4)
    out["bucketed_batches_3"] = h(*[np.asarray(t) for _ in range(3) for t in next(it)])
    for msf in (440, 800):
        it = iter(swipe_llm.SentenceSamples("small", seed=134, max_sent_frames=msf))
        out[f"SentenceSamples_{msf}"] = h(*[x for _ in range(30) for fs, tg in [next(it)] for x in (*fs, np.asarray(tg))])
    tok = swipe_llm.load_tokenizer("small")
    out["dev_set_5_5"] = h(*[x for fs, tg in train_llm.dev_set(tok, 5, 5) for x in (*fs, np.asarray(tg))])
    random.seed(0); it = train_llm.batches_from(iter(swipe_llm.SentenceSamples("small", seed=134, max_sent_frames=800)), 4, pool=4)
    bs = [next(it) for _ in range(3)]
    out["batches_from_3"] = h(*[np.asarray(b[0]) for b in bs], *[np.asarray(b[1]) for b in bs], json.dumps([[b[2], b[3]] for b in bs]))
    lp = torch.tensor(np.random.default_rng(0).normal(size=(60, 28))).log_softmax(-1).numpy()
    g = decode.CTCGuide([lp[:25], lp[25:]])
    out["CTCGuide_score"] = h(np.array([g.score(r, d) for r in ["キッテ", "キョウハ", "シンブンヲヨム", "ガッコウ"] for d in (False, True)]))
    out["safe_prefix"] = h(json.dumps([decode.safe_prefix(k[:n], st) for k in ["キッテ", "シンブン", "コーヒー", "チャント", "ティッシュ"]
                                       for n in range(len(k) + 1) for st in ("hepburn", "kunrei")]))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
'''

BC3_KEYS = ["kana_to_romaji", "synth_stroke_default", "synth_stroke_no_dwell", "synth_stroke_always_pause",
            "synth_sentence_rng99_first5", "synth_sentence_rng99_last5", "featurize", "featurize_no_dwell", "dev_items_50", "futo_dev_items_20",
            "StrokeSamples_w0", "StrokeSamples_w2", "FutoSamples_w0", "FutoSamples_w2", "MixSamples_w0", "MixSamples_w2",
            "bucketed_batches_3", "SentenceSamples_440", "SentenceSamples_800", "dev_set_5_5", "batches_from_3", "CTCGuide_score", "safe_prefix"]


def bc3(c: Check, ctx: dict) -> None:
    run = ctx["run"]
    probe = run / "bc3_probe.py"
    probe.write_text(PROBE_SRC, encoding="utf-8")
    res = {}
    for key in ("old", "new"):
        out = run / f"bc3_{key}.json"
        r = run_py(probe, ["--root", ctx[key], "--out", out], cwd=run)
        if not c.ok(r.returncode == 0 and out.is_file(), f"指紋のスクリプトが {key} の写しで動く（終了コード {r.returncode}）\n{tail(r)}"):
            return
        res[key] = json.loads(out.read_text(encoding="utf-8"))
    c.eq(sorted(res["old"]), sorted(BC3_KEYS), "指紋の項目（控えの写し）")
    c.eq(sorted(res["new"]), sorted(BC3_KEYS), "指紋の項目（今の写し）")
    for k in BC3_KEYS:
        c.ok(res["old"].get(k) is not None and res["old"].get(k) == res["new"].get(k), f"指紋 {k}: 控え {res['old'].get(k)} ／ 今 {res['new'].get(k)}")
    c.ok(len({res["new"][k] for k in ("StrokeSamples_w0", "StrokeSamples_w2", "FutoSamples_w0", "MixSamples_w0", "SentenceSamples_440",
                                      "SentenceSamples_800", "synth_stroke_default", "synth_stroke_no_dwell", "featurize", "featurize_no_dwell")}) == 10,
         "違うはずの指紋どうしは違う（指紋が中身を見ていること）")


# ---------------------------------------------------------------- BC4 train_llm.py を通しで比べる

LOAD_SRC = r'''"""控えの写しの eval_llm.load で、今のプログラムが作った重みを読む（test_backcompat.py の BC4 が書き出す）。

  python -B bc4_old_load.py <控えの写しの nazori フォルダ> <重みのファイル…>
"""
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root / "llm"))
    import torch
    import eval_llm
    import swipe_llm
    for m in (eval_llm, swipe_llm):
        assert Path(m.__file__).resolve().is_relative_to(root), m.__file__          # 控えの写しの中のプログラムを読んでいること
    assert not (root / "llm" / "onestroke.py").exists()                             # 控えには、新しいプログラムはない
    out = {}
    for p in sys.argv[2:]:
        ck = torch.load(p, map_location="cpu")
        model, tok = eval_llm.load(Path(p), "cpu")
        sd = dict(model.named_parameters())
        want = {k for k, v in sd.items() if v.requires_grad}
        out[Path(p).name] = {"keys": sorted(ck), "step": int(ck["step"]), "n": len(ck["trainable"]),
                             "names_match": want == set(ck["trainable"]),
                             "loaded": all(k in sd and torch.equal(sd[k].detach().cpu(), v) for k, v in ck["trainable"].items()),
                             "eval_mode": not model.training}
    print("BC4_LOAD " + json.dumps(out))
'''

CKPT_KEYS = ["args", "encoder", "hybrid", "lora", "lora_r", "size", "step", "trainable"]     # 重みのファイルの形式（これまでと同じ）
NEW_ARG_DEFAULTS = {"forms": "", "max_stroke_frames": 256, "save": "best", "out_dir": "", "overwrite": False, "synth": "v1", "proj": "plain", "lead": "none",
                    "merge_p": "0.1,0.9", "p_iphone": 0.0, "corpus": ""}
# ①〜③ の共通の引数。--warmup 1 は、重みを大きく動かすため（既定の --warmup 100 だと、4 ステップの学習率は 3e-6〜1.2e-5 で、段階③の重みの動きが
# 約 8e-6 にしかならず、合格の幅 1e-6 と同じ桁になる。BC5 と同じ理由。--warmup 1 なら動きは約 1e-3 で、データが 1 例違うだけでも差がはっきり見える）
BC4_COMMON = ["--steps", 4, "--batch", 2, "--workers", 2, "--eval_every", 2, "--dev_sent", 8, "--dev_word", 8, "--device", "cpu", "--seed", 1, "--warmup", 1]
LLM_SUFFIXES = (".pt", ".log", "_history.json")                                               # これまでの道が書くファイル
FORMS_SUFFIXES = (".pt", ".log", "_history.json", "_lengths.jsonl", "_manifest.json")         # --forms の道が書くファイル


def log_body(path: Path) -> list[str]:
    """ログの、1 行目（引数の一覧が入る）を除いた行。秒数（…  12s）は消す。"""
    import re
    return [re.sub(r" \d+s\b", " <秒>", x) for x in path.read_text(encoding="utf-8").splitlines()[1:]]


def bc4(c: Check, ctx: dict) -> None:
    import torch
    run, res = ctx["run"], NOW / "llm" / "results"
    fix, enc = res / "llm_s3_small_en_mix_rw_fix.pt", res / "enc_en_mix_rw.pt"
    old_r, new_r = ctx["old"] / "llm" / "results", ctx["new"] / "llm" / "results"
    s2 = ["--stage", 2, "--encoder", enc, *BC4_COMMON]
    s3 = ["--stage", 3, "--init", fix, "--encoder", enc, "--max_sent_frames", 800, *BC4_COMMON]
    load = lambda p: torch.load(p, map_location="cpu")                 # noqa: E731
    wdiff = lambda a, b: max(float((a[k].double() - b[k].double()).abs().max()) for k in a)   # noqa: E731

    def train(key: str, args: list, name: str, label: str, out_dir: Path | None = None, suffixes=LLM_SUFFIXES) -> bool:
        t = time.time()
        r = run_py(ctx[key] / "llm" / "train_llm.py", [*args, "--name", name], cwd=run)
        where = out_dir or ctx[key] / "llm" / "results"
        ok = c.ok(r.returncode == 0 and all((where / f"{name}{s}").is_file() for s in suffixes),
                  f"{label}：{key} の写しの train_llm.py が動く（終了コード {r.returncode}、{time.time() - t:.0f} 秒）" + ("" if r.returncode == 0 else "\n" + tail(r)))
        if ok:
            c.ok("device=cpu" in (where / f"{name}.log").read_text(encoding="utf-8").splitlines()[0], f"{label}：{key} の写しの学習は CPU で動いた")
        return ok

    # ①②：控えの写しと今の写しで、同じ引数（これまでの道）
    for label, args, name in (("① 段階②", s2, "bc_s2"), ("② 段階③", s3, "bc_s3")):
        if not (train("old", args, name, label) and train("new", args, name, label)):
            return
        a, b = load(old_r / f"{name}.pt"), load(new_r / f"{name}.pt")
        c.ok(sorted(a) == sorted(b) == CKPT_KEYS and sorted(a["trainable"]) == sorted(b["trainable"]), f"{label}：重みのファイルのキーと、重みの名前が同じ（{len(a['trainable'])} 個）")
        diff = wdiff(a["trainable"], b["trainable"])
        exact = all(torch.equal(a["trainable"][k], b["trainable"][k]) for k in a["trainable"])
        c.ok(diff <= 1e-6, f"{label}：重みの差の最大 {diff:.3e}（1e-6 以下のはず）")
        c.note(f"{label}：重みは完全に同じ: {'はい' if exact else 'いいえ'}（差の最大 {diff:.3e}、保存された step {a['step']}）")
        c.ok(all(a[k] == b[k] for k in CKPT_KEYS if k not in ("trainable", "args")), f"{label}：step・size・lora・lora_r・encoder・hybrid が同じ")
        c.ok(all(k in b["args"] and b["args"][k] == v for k, v in a["args"].items()), f"{label}：args は、控えのキーと値が今にすべてある")
        c.eq({k: v for k, v in b["args"].items() if k not in a["args"]}, NEW_ARG_DEFAULTS, f"{label}：今の args に増えたのは、新しい引数 11 個（既定の値）")
        ha, hb = (json.loads((d / f"{name}_history.json").read_text(encoding="utf-8")) for d in (old_r, new_r))
        c.ok(ha == hb and [h["step"] for h in ha] == [2, 4], f"{label}：_history.json が同じ（確認は step 2 と 4）")
        la, lb = log_body(old_r / f"{name}.log"), log_body(new_r / f"{name}.log")
        c.ok(la == lb and len(la) == 2, f"{label}：ログが、1 行目と秒数を除いて同じ（{len(la)} 行）")
        first_a, first_b = ((d / f"{name}.log").read_text(encoding="utf-8").splitlines()[0] for d in (old_r, new_r))
        c.ok(first_a.split(" args=")[0] == first_b.split(" args=")[0] and first_b.startswith(first_a[:-1]),
             f"{label}：ログの 1 行目は、args に新しい引数が増えただけ")
        if name == "bc_s3":
            moved = wdiff(a["trainable"], load(fix)["trainable"])
            c.ok(moved > 1e-4, f"{label}：重みは初期値（_fix）から動いている（最大 {moved:.3e}。差の基準 1e-6 より十分大きい）")
    c.eq(sorted(p.name for p in old_r.iterdir()), sorted(f"{n}{s}" for n in ("bc_s2", "bc_s3") for s in LLM_SUFFIXES), "控えの写しの results に書かれたのは、①② の 6 つだけ")

    # ③：今の写しで、② に --save last を足す
    if not train("new", [*s3, "--save", "last"], "bc_s3_last", "③ --save last"):
        return
    b, last = load(new_r / "bc_s3.pt"), load(new_r / "bc_s3_last.pt")
    c.ok(last["step"] == 4 and last["args"]["save"] == "last" and sorted(last) == CKPT_KEYS, f"③：--save last の重みの step は 4（最後の更新。② の「最も良い時点」は step {b['step']}）")
    h2, h3 = (json.loads((new_r / f"{n}_history.json").read_text(encoding="utf-8")) for n in ("bc_s3", "bc_s3_last"))
    c.eq(h3, h2, "③：_history.json は ② と同じ（保存の形を変えても、学習は同じ）")
    lb, ll = log_body(new_r / "bc_s3.log"), log_body(new_r / "bc_s3_last.log")
    c.ok(ll == lb + ["  最後の重みを保存: step 4"], "③：ログは、② の行 ＋「最後の重みを保存: step 4」")
    d_last = wdiff(b["trainable"], last["trainable"])
    if b["step"] == 4:
        c.ok(d_last <= 1e-6, f"③：② の保存も step 4 なので、重みは同じ（差の最大 {d_last:.3e}）")
    else:
        c.ok(d_last > 0, f"③：② の保存は step {b['step']} なので、最後の重みとは違う（差の最大 {d_last:.3e}）")

    # ③b（追加）：今の写しで、② に --save last と --out_dir を足す（--forms なしでも出力先を選べる。任意の段 ctrl_old の形）
    out_b = run / "last_out"
    if not train("new", [*s3, "--save", "last", "--out_dir", out_b], "bc_s3_out", "③b --save last --out_dir", out_dir=out_b):
        return
    ob = load(out_b / "bc_s3_out.pt")
    hb = json.loads((out_b / "bc_s3_out_history.json").read_text(encoding="utf-8"))
    c.ok(hb == h2 and ob["step"] == 4 and wdiff(ob["trainable"], last["trainable"]) == 0.0,
         "③b：--out_dir を付けても学習は同じ（履歴は ② と、重みは ③ と完全に同じ）")
    c.eq(sorted(p.name for p in out_b.iterdir()), sorted(f"bc_s3_out{s}" for s in LLM_SUFFIXES),
         "③b：出力は --out_dir の下に 3 つ（長さの記録と manifest は、--forms のときだけ）")
    c.eq(sorted(p.name for p in new_r.iterdir()), sorted(f"{n}{s}" for n in ("bc_s2", "bc_s3", "bc_s3_last") for s in LLM_SUFFIXES),
         "今の写しの results に書かれたのは、①②③ の 9 つだけ")

    # ④：今の写しで、--forms の道（3 ステップ。出力先は、まだないフォルダ）
    forms_out = run / "forms"
    f_args = ["--stage", 3, "--init", fix, "--encoder", enc, "--forms", "one:0.5,chunk:0.5", "--max_stroke_frames", 1024, "--max_sent_frames", 1024,
              "--lr", "2e-4", "--save", "last", "--out_dir", forms_out,
              "--steps", 3, "--batch", 2, "--workers", 2, "--eval_every", 2, "--dev_sent", 8, "--dev_word", 8, "--device", "cpu", "--seed", 1]
    before = sorted(p.name for p in new_r.iterdir())
    if not train("new", f_args, "bc_s3_forms", "④ --forms", out_dir=forms_out, suffixes=FORMS_SUFFIXES):
        return
    fm = load(forms_out / "bc_s3_forms.pt")
    c.ok(fm["step"] == 3 and sorted(fm) == CKPT_KEYS and sorted(fm["trainable"]) == sorted(b["trainable"]) and fm["args"]["forms"] == "one:0.5,chunk:0.5",
         "④：--forms の重みは、これまでと同じ形式で、step は 3")
    c.eq(sorted(p.name for p in forms_out.iterdir()), sorted(f"bc_s3_forms{s}" for s in FORMS_SUFFIXES), "④：出力は --out_dir の下に 5 つ")
    c.eq(sorted(p.name for p in new_r.iterdir()), before, "④：--out_dir を付けると、写しの results には何も書かない")
    man = json.loads((forms_out / "bc_s3_forms_manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (forms_out / "bc_s3_forms_lengths.jsonl").read_text(encoding="utf-8").splitlines()]
    c.ok(man["files"]["init"]["sha256"] == runlog.sha256_file(fix) and man["files"]["encoder"]["sha256"] == runlog.sha256_file(enc)
         and man["extra"]["step"] == 3 and man["extra"]["encoder_hash_before"] == man["extra"]["encoder_hash_after"] and man["workers"] == 2,
         "④：manifest に、--init・--encoder の sha256、保存された更新数、読み取り部の前後のハッシュ")
    c.ok(len(rows) == 3 and set(rows[-1]["emitted"]) <= {"word", "one", "chunk"} and max(x["max_ctx"] for x in rows) <= 1024,
         f"④：_lengths.jsonl が 3 行。出た形は word・one・chunk だけ（{rows[-1]['emitted']}）")
    hf = json.loads((forms_out / "bc_s3_forms_history.json").read_text(encoding="utf-8"))
    c.eq(sorted({h["dev_form"] for h in hf if "dev_form" in h}), ["chunk", "lift1", "one"], "④：_history.json に、形ごとの開発用の成績")

    # ⑤：控えの写しの eval_llm.load で、今のプログラムが作った重みを読む（重みのファイルの形式が変わっていないこと）
    probe = run / "bc4_old_load.py"
    probe.write_text(LOAD_SRC, encoding="utf-8")
    targets = [new_r / "bc_s3_last.pt", forms_out / "bc_s3_forms.pt"]
    r = run_py(probe, [ctx["old"], *targets], cwd=run)
    line = [x for x in r.stdout.splitlines() if x.startswith("BC4_LOAD ")]
    if not c.ok(r.returncode == 0 and len(line) == 1, f"⑤：控えの写しの eval_llm.load が動く（終了コード {r.returncode}）\n{tail(r)}"):
        return
    got = json.loads(line[0][len("BC4_LOAD "):])
    for p, step in zip(targets, (4, 3)):
        g = got.get(p.name, {})
        c.ok(g.get("keys") == CKPT_KEYS and g.get("step") == step and g.get("n") == 101 and g.get("names_match") and g.get("loaded") and g.get("eval_mode"),
             f"⑤：控えの写しの eval_llm.load で {p.name} を読める（101 個の重みが、そのままモデルに入る）: {g}")


# ---------------------------------------------------------------- BC5 train_encoder_os.py を縮めると、既存の学習と同じ

ENTRY_SRC = r'''"""控えの写しの train_encoder.py を、CPU で動かすための入口（test_backcompat.py の BC5 が書き出す）。控えには --device がない。

  python -B bc5_old_entry.py <控えの写しの llm フォルダ> <train_encoder.py の引数…>
Mac の子プロセスは spawn で、入口のスクリプトを読み直す。下の 3 行を if の外に書くと、子プロセスの中で学習がもう一度始まる。
runpy.run_path は、スクリプトのフォルダを sys.path に足さないので、先に足す。
"""
import runpy
import sys

if __name__ == "__main__":
    old_llm = sys.argv.pop(1)
    sys.path.insert(0, old_llm)
    import torch
    torch.backends.mps.is_available = lambda: False
    runpy.run_path(old_llm + "/train_encoder.py", run_name="__main__")
'''

BC5_COMMON = ["--seed", 0, "--lr", "5e-4", "--warmup", 1, "--steps", 3, "--eval_every", 3, "--workers", 2, "--name", "bc_enc"]
DEV_KEYS = ("dev_loss_per_token", "dev_greedy_exact", "en_dev_loss_per_token", "en_dev_greedy_exact")


def bc5(c: Check, ctx: dict) -> None:
    import torch
    run, init = ctx["run"], NOW / "llm" / "results" / "enc_en_mix.pt"
    entry = run / "bc5_old_entry.py"
    entry.write_text(ENTRY_SRC, encoding="utf-8")
    old_llm, new_llm, new_out = ctx["old"] / "llm", ctx["new"] / "llm", run / "bc5_new"
    c.ok(not (old_llm / "train_encoder_os.py").exists() and (new_llm / "train_encoder_os.py").is_file(), "控えの写しに train_encoder_os.py はなく、今の写しにある")

    r_old = run_py(entry, [old_llm, "--data", "mix", "--init", init, *BC5_COMMON], cwd=run)
    if not c.ok(r_old.returncode == 0 and (old_llm / "results" / "bc_enc.pt").is_file(), f"控えの写しの train_encoder.py --data mix が動く（終了コード {r_old.returncode}）\n{tail(r_old)}"):
        return
    c.ok("device=cpu" in r_old.stdout, "控えの写しの学習は CPU で動いた")
    r_new = run_py(new_llm / "train_encoder_os.py", ["--init", init, "--ja_mix", "short:1", "--max_frames", 256, *BC5_COMMON,
                                                     "--device", "cpu", "--out_dir", new_out], cwd=run)
    if not c.ok(r_new.returncode == 0 and (new_out / "bc_enc.pt").is_file(), f"今の写しの train_encoder_os.py（short だけ・上限 256）が動く（終了コード {r_new.returncode}）\n{tail(r_new)}"):
        return

    a = torch.load(old_llm / "results" / "bc_enc.pt", map_location="cpu")
    b = torch.load(new_out / "bc_enc.pt", map_location="cpu")
    w0 = torch.load(init, map_location="cpu")["model"]
    c.ok(set(a["model"]) == set(b["model"]) == set(w0) and a["arch"] == b["arch"] and a["step"] == b["step"] == 3, "重みの名前・形（arch）・step が同じ")
    diff = max(float((a["model"][k].double() - b["model"][k].double()).abs().max()) for k in a["model"])
    moved = max(float((a["model"][k].double() - w0[k].double()).abs().max()) for k in a["model"])
    exact = all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    c.ok(diff <= 1e-6, f"重みの差の最大 {diff:.3e}（1e-6 以下のはず）")
    c.ok(moved > 1e-4, f"重みは初期値から動いている（最大 {moved:.3e}。差の基準 1e-6 より十分大きい）")
    c.note(f"重みは完全に同じ: {'はい' if exact else 'いいえ'}（差の最大 {diff:.3e}、初期値からの動き {moved:.3e}）")
    ha = json.loads((old_llm / "results" / "bc_enc_history.json").read_text(encoding="utf-8"))
    hb = json.loads((new_out / "bc_enc_history.json").read_text(encoding="utf-8"))
    c.ok(len(ha) == len(hb) == 1 and ha[0]["step"] == hb[0]["step"] == 3, "開発用の成績は、どちらも step 3 の 1 回")
    for k in DEV_KEYS:
        c.ok(round(ha[0][k], 6) == round(hb[0][k], 6), f"これまでと同じ開発用の値 {k}: 控え {ha[0][k]:.6f} ／ 今 {hb[0][k]:.6f}")
    c.ok(round(ha[0]["train_loss"], 6) == round(hb[0]["train_loss"], 6), f"学習の損失（移動平均）: 控え {ha[0]['train_loss']:.6f} ／ 今 {hb[0]['train_loss']:.6f}")
    rows = [json.loads(line) for line in (new_out / "bc_enc_lengths.jsonl").read_text(encoding="utf-8").splitlines()]
    c.ok(len(rows) == 3 and all(x["B"] == 128 and x["T"] <= 256 and set(x["kinds"]) <= {"futo", "short"} for x in rows),
         f"今の側のバッチは、128 件・256 フレーム以下・英語と short だけ（{[(x['B'], x['T']) for x in rows]}）")


# ---------------------------------------------------------------- BC6 （--slow のときだけ）eval_decode.py

def bc6(c: Check, ctx: dict) -> None:
    """_fix の文節ごとの復号を、控えの写しと今の写しで比べる（これまで何度も測った条件。値は表示しない）。"""
    fix = NOW / "llm" / "results" / "llm_s3_small_en_mix_rw_fix.pt"
    args = ["--ckpt", fix, "--n_dev", 2, "--n_test", 3, "--alphas", "0,0.5", "--device", "cpu"]
    res = {}
    for key in ("old", "new"):
        t = time.time()
        r = run_py(ctx[key] / "llm" / "eval_decode.py", args, cwd=ctx["run"])
        out = ctx[key] / "llm" / "results" / f"{fix.stem}_decode.json"
        if not c.ok(r.returncode == 0 and out.is_file(), f"{key} の写しの eval_decode.py が動く（終了コード {r.returncode}、{time.time() - t:.0f} 秒）"
                                                         + ("" if r.returncode == 0 else "\n" + r.stderr[-1500:])):
            return
        res[key] = json.loads(out.read_text(encoding="utf-8"))
    a, b = res["old"], res["new"]
    c.ok(set(a) == set(b), "結果の項目が同じ")
    for part in ("synth_dev", "synth_test", "alpha", "beams"):
        c.ok(part in a and a[part] == b.get(part), f"JSON の合成の部分 {part} が、控えの写しと今の写しで同じ")
    c.ok(a["synth_dev"] and set(a["synth_dev"]) == {"0.0", "0.5"} and all(v["n"] == 2 for v in a["synth_dev"].values())
         and all(v["n"] == 3 for v in a["synth_test"].values()), "α を決める文 2・測る文 3（どちらも、これまでと同じ文節ごとの軌跡）")
    same_real = a.get("real") == b.get("real") and a.get("real_rows") == b.get("real_rows")
    c.note(f"文章モードの実データの部分も同じ: {'はい' if same_real else 'いいえ'}（合否は付けない。値は表示しない）")


# ---------------------------------------------------------------- BC7 触っていないこと

def snapshot(backup: Path) -> dict:
    snap = {rel: runlog.snapshot_dir(NOW / rel) for rel in WATCHED}
    snap["backup"] = runlog.snapshot_dir(backup)
    return snap


def bc7(c: Check, ctx: dict) -> None:
    before, after = ctx["before"], snapshot(ctx["backup"])
    for name in list(WATCHED) + ["backup"]:
        a, b = before[name], after[name]
        new, gone = sorted(set(b) - set(a)), sorted(set(a) - set(b))
        changed = sorted(k for k in a if k in b and a[k] != b[k])
        label = "控えのフォルダ" if name == "backup" else f"今のフォルダの {name}"
        c.ok(len(a) > 0 and not new and not gone and not changed,
             f"{label}：検査の前後で、ファイルの名前・大きさ・更新時刻が同じ（{len(a)} 個。増えた {new[:5]}、消えた {gone[:5]}、変わった {changed[:5]}）")
    n_before = sum("__pycache__" in Path(k).parts for k in before["backup"])
    n_after = sum("__pycache__" in Path(k).parts for k in after["backup"])
    c.ok(n_before == n_after == 0, f"控えの中の __pycache__ が 0 個のまま（前 {n_before}、後 {n_after}）")


# ---------------------------------------------------------------- 入口

TESTS = [
    ("BC0", "変えないはずのファイルが控えと同じ", bc0),
    ("BC1", "足しただけ", bc1),
    ("BC2", "引数の既定", bc2),
    ("BC3", "データ生成の指紋", bc3),
    ("BC4", "train_llm.py を通しで比べる", bc4),
    ("BC5", "train_encoder_os.py を縮めると、既存の学習と同じ", bc5),
    ("BC6", "（--slow のときだけ）eval_decode.py", bc6),
    ("BC7", "触っていないこと", bc7),                # BC7 は最後のままにする（ほかの検査の前後を比べるため）
]
SLOW = ("BC6",)                                      # --slow を付けたときだけ動かす検査
COPY_TESTS = ("BC3", "BC4", "BC5", "BC6")            # 写しを使う検査


def main() -> int:
    ap = argparse.ArgumentParser(description="後方互換の検査（控えと今のプログラムを比べる）")
    ap.add_argument("--backup", default=str(DEFAULT_BACKUP), help="控えの nazori フォルダ（読むだけ）")
    ap.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "nazori_onestroke" / "bc"), help="検査が書いてよい場所（old・new・run を作り直す）")
    ap.add_argument("--only", default="", help="動かす検査の名前（例 BC0,BC3）。空なら全部")
    ap.add_argument("--slow", action="store_true", help="時間のかかる検査（BC6）も動かす")
    ap.add_argument("--list", action="store_true", help="検査の一覧を表示して終わる")
    args = ap.parse_args()
    if args.list:
        for name, title, _ in TESTS:
            print(name, title)
        print("まだない検査:", "、".join(PLANNED) or "なし")
        return 0
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    unknown = [x for x in only if x not in [t[0] for t in TESTS]]
    if unknown:
        ap.error(f"知らない検査: {unknown}（--list で一覧）")
    if not args.slow and any(x in SLOW for x in only):
        ap.error(f"{'・'.join(SLOW)} は --slow を付けたときだけ動かせる")
    tests = [t for t in TESTS if args.slow or t[0] not in SLOW]
    backup, work = Path(args.backup).expanduser(), Path(args.work).expanduser()
    if not (backup / "llm" / "train_llm.py").is_file():
        ap.error(f"--backup に控えの nazori フォルダがない: {backup}")

    t_all = time.time()
    ctx = {"backup": backup, "before": snapshot(backup)}           # BC7 のための控え（写しを作る前にとる）
    need_copies = not only or any(x in COPY_TESTS for x in only)
    if need_copies:
        ctx.update(make_copies(backup, work))
        print(f"写し: {work}/old/nazori（控え {len(code_files(backup))} 個）、{work}/new/nazori（今 {len(code_files(NOW))} 個）。検査が書く場所: {work}/run", flush=True)

    results = []
    for name, title, fn in tests:
        if only and name not in only:
            continue
        print(f"[{name}] {title}", flush=True)
        c, t_start = Check(name), time.time()
        try:
            fn(c, ctx)
        except Exception:                            # noqa: BLE001
            c.ok(False, "検査の途中で例外が出た\n" + traceback.format_exc())
        sec = time.time() - t_start
        print(f"  → {'合格' if not c.fails else '不合格'}（確かめた数 {c.n}、不合格 {len(c.fails)}、{sec:.1f} 秒）", flush=True)
        results.append((name, title, c, sec))

    print("\n==== まとめ ====")
    for name, title, c, sec in results:
        print(f"  {name:4s} {'合格  ' if not c.fails else '不合格'} {sec:6.1f} 秒  {title}")
    if not only:
        if PLANNED:
            print("  まだない検査:", "、".join(PLANNED))
        if not args.slow:
            print(f"  動かしていない検査（--slow で動く）: {'・'.join(SLOW)}")
    n_fail = sum(bool(c.fails) for _, _, c, _ in results)
    print(f"合計 {time.time() - t_all:.1f} 秒。{'すべて合格' if not n_fail else f'不合格 {n_fail} 件'}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
