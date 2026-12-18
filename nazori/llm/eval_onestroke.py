"""一筆入力の実験 1 の評価：測る（run）、読み取り部だけ（enc）、対応のある比較（compare）、決めごとの固定（plan）、設定の照合（guard）。

  python eval_onestroke.py plan --out results/onestroke/os1_plan.json --K 4000 --N 2500 --lr_enc 2e-4 --lr_llm 2e-4 \
      --forms one:0.5,lift1:0.15,lift2:0.1,chunk:0.25 --ja_mix short:0.4,span:0.2,whole:0.3,piece:0.1 --seed 1
  python eval_onestroke.py run --ckpt results/llm_s3_small_en_mix_rw_fix.pt --tag A --plan results/onestroke/os1_plan.json
  python eval_onestroke.py enc --encoders results/enc_en_mix_rw.pt,results/os1_enc_rw.pt --sets mon --tag mon
  python eval_onestroke.py compare --runs A=…/os1_eval_A.json,Bboth=…/os1_eval_Bboth_s1.json --plan … --out exp1
  python eval_onestroke.py guard vars|run|real|rw|chosen …
  → results/onestroke/os1_eval_<名前>.json・.md、os1_enceval_<名前>.json・.md、os1_compare_<名前>.json・.md、os1_plan.json など

run（一体型を測る）:
  ・評価用の 800 文を、重ならない組に分けて使う：主 m1（0〜199）、副 m2（400〜599）、α を決める alpha（700〜799）、監視 mon、予備。
  ・条件：chunk（文節ごと。eval_decode.py と同じ軌跡）、one（一筆）、lift1・lift2（途中で 1・2 回離れる）。
    参考の条件（最初の組だけ）：lift1r（置き直して続ける）、cut1（一筆の軌跡そのものを途中で切る）、onep（一筆の軌跡に後から止まりを入れる）。
  ・α（CTC の重み）は、モデルごと・モードごと（chunk／one）に alpha の文で決める。選ばれた α が候補の上の端なら、1.5・2.0 を足して選び直す。
    lift1・lift2・参考の条件・実際の一筆（--pilot）には one の α を使う。
  ・復号は既存の eval_llm.load・eval_decode.run（decode.beam_decode）をそのまま呼ぶ。長い文も外さない（印を付ける）。
    文脈の上限（これから書く 80 トークンも入れて 1,024）を超える文だけ、復号せずに不正解に数える。
  ・読み取り部だけの値（LLM を使わない）：なぞりごとの greedy の綴りの文字誤り率、つないだ値、正解の読みの CTC の点数。
  ・測る文（m1・m2）に触るときは --plan が要る。評価の設定は plan から読む（コマンドで別の値を書くと止まる。--offplan で印を付けて進む）。
compare（対応のある比較）:
  ・文の番号で突き合わせる。軌跡の指紋が違えば止まる。McNemar の正確検定（+a／−b、p）、対応のある差と 95% 区間、
    文字誤り率（合計）の差と、文を単位にしたブートストラップの区間、符号検定。主な比較（plan の表）には Holm の補正も付ける。
  ・比べる前に、各結果の学習の記録（train の欄）と評価の設定を plan と照合する。1 つでも違えば、違う所を表示して終了コード 2。
    役の名前で渡す結果・読み取り部だけの評価・選んだ記録は、渡した plan そのもの（sha256）で測ったものでなければ止まる
    （幅・範囲・主な比較の表を、測ったあとに作った plan で差し替えられないように）。
  ・「モデルどうし」の向きは、plan の表にある組は plan の向き（新 対 基準）。「主な比較」の印は、向き・条件・組が plan の行と合うものだけ。
    --allow_diff_traj で進めた、軌跡が違う文のある比較は「事後」。共通の α（--also_alpha）の値は、参考として並べる。
plan（決めごとの固定）: 測る文を見る前に 1 回だけ作る。あれば作り直さない（変えるときは、札 TAG を付けた新しい名前で作る）。
guard（設定の照合。食い違えば終了コード 2）:
  vars   run_onestroke.sh の変数が plan と同じか
  run    残っている出力（学習の記録、評価の結果）の設定が、plan のその役の設定と同じか
         （役 rw は --before で「この実行の os1_enc.pt から作ったものか」、役 compare は --runs で「今ある結果を全部比べたものか」も見る）
  real   P01 の追加学習が読む実データ（webapp/data/traces の単語モード）が、enc_en_mix_rw のときと同じ件数か。同じなら sha256 を記録する
  rw     P01 の追加学習で長いなぞりを忘れたかを、前もって決めた基準で判定して、使う読み取り部を選ぶ（判定に使う結果が、plan の設定で測ったものでなければ止まる）
  chosen 選ばれた読み取り部の場所を 1 行で出す

plan・compare・guard vars・guard run・guard chosen は、torch も transformers も読み込まない（run_onestroke.sh が段のたびに呼ぶため）。
onestroke.py の定数と小さな関数は、onestroke を読み込まずに、ソースから取り出して使う（light）。
同じ名前の出力があれば、始める前に止まる（--overwrite で解除）。なぞりの座標は、結果に書かない。
"""

from __future__ import annotations

import __future__ as _future
import argparse
import ast
import json
import math
import os
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # transformers を読み込む前に置く（保存済みのモデルだけを使う）
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.path.insert(0, str(HERE))
import runlog  # noqa: E402

R = HERE / "results"
OUT_DEFAULT = R / "onestroke"
PLAN_SCHEMA, EVAL_SCHEMA, ENC_SCHEMA, CMP_SCHEMA = "os1-plan-v1", "os1-eval-v1", "os1-enceval-v1", "os1-compare-v1"
CHOICE_SCHEMA, INPUTS_SCHEMA = "os1-enc-choice-v1", "os1-rw-inputs-v1"
ACCESS_LOG = "os1_eval_access.log"
Z95 = 1.959963984540054                              # 正規分布の 97.5% 点
MIN_CELL = 20                                        # これより文の少ないますは「参考」
BOOT_REPS, BOOT_SEED = 10000, 20261213               # ブートストラップの回数と種（固定）
MIN_DISCORD = 10                                     # 入れ替わる文がこれより少なければ、差の区間は出さない
CHECK_TOL = 2                                        # --check_against：読みの一致で、ここまでの文のずれは「一致」
RUNAWAY = 1.5                                        # 暴走：出した読みの長さが、正解のこの倍を超えた
ALPHAS_DEFAULT, ALPHA_EXTEND_DEFAULT = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0), (1.5, 2.0)
CONDS2_DEFAULT = ("chunk", "one")
COND_PAIRS = (("one", "chunk"), ("lift1", "one"), ("lift2", "one"), ("lift1r", "lift1"), ("cut1", "one"), ("cut1", "lift1"), ("onep", "one"))   # 条件どうし（新, 基準）
ROLE_ORDER = ("A", "B0", "Bllm", "ctrl", "Bboth", "ctlnew")
GUARD_ROLES = ROLE_ORDER + ("enc", "rw", "rwl", "compare")
MEASURED = ("m1", "m2")                              # 測る文の組（plan がなければ触らない）
EXTEND_RULE = ("更新数（K・N）を延ばすかどうかは、監視の文（mon）の成績で決める。学習率は余弦で 0 まで下がるので、曲線は終わりで必ず平らになる。"
               "「終わりでまだ下がっているか」では判断しない。判断は、学習率がまだ高い中ほど（更新の 4〜6 割）の mon の成績の傾きか、"
               "N を変えた 2 本の mon の値で行う。延ばすときは、新しい N で、新しい札（TAG）の plan を作り、"
               "B と対照（と ctlnew）をどれも最初から回し直す（続きからは回さない）。測る文は見ない。")


class Stop(Exception):
    """設定の食い違いや入口の検査で止まるとき（終了コード 2）。"""


def note(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_json(path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise Stop(f"ファイルがない: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def file_rec(path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise Stop(f"ファイルがない: {p}")
    return {"path": str(p.resolve()), "sha256": runlog.sha256_file(p)}


def access_log(out_dir: Path, *cols) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / ACCESS_LOG, "a", encoding="utf-8") as f:
        f.write("\t".join([time.strftime("%Y-%m-%d %H:%M:%S")] + [str(c) for c in cols]) + "\n")


def floats(text) -> list[float]:
    return [float(x) for x in str(text).split(",") if x.strip() != ""]


def names(text) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip() != ""]


def akey(a) -> str:
    """α の値 → 表のキー（eval_decode.py の str(float) と同じ形。"0.0"・"0.5"・"1.0"）。"""
    return str(float(a))


# ---------------------------------------------------------------- onestroke.py の定数を、読み込まずに取り出す（torch を読み込まないため）

LIGHT_CONSTS = ("OS_MAX_FRAMES", "FORMS", "REF_CONDS", "N_LIFT", "KINDS", "ENC_COST", "DEFAULT_FORMS", "DEFAULT_JA_MIX", "SPLITS",
                "EVAL_SEED", "COND_CODE", "MAX_NEW", "N_PROMPT", "MAX_CTX")
LIGHT_FUNCS = ("parse_idx", "parse_mix", "kana_band")
LIGHT_OPTS = ("LiftOpts", "CutOpts", "PauseOpts")
_LIGHT: dict = {}


class _Bag:
    def __init__(self, d: dict):
        self.__dict__.update(d)


def _extract(path: Path, consts=(), funcs=(), opts=(), ns: dict | None = None) -> dict:
    """Python のソースから、モジュールを読み込まずに、定数（数・文字列・タプル・辞書の式）、関数、dataclass の既定の値を取り出す。"""
    ns = dict(ns or {})
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    flags = _future.annotations.compiler_flag
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in consts:
            ns[node.targets[0].id] = eval(compile(ast.Expression(node.value), str(path), "eval", flags), {"__builtins__": {}}, dict(ns))   # noqa: S307
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec", flags), ns)                                               # noqa: S102
        elif isinstance(node, ast.ClassDef) and node.name in opts:
            ns[node.name] = {s.target.id: ast.literal_eval(s.value) for s in node.body if isinstance(s, ast.AnnAssign) and s.value is not None}
    missing = [n for n in tuple(consts) + tuple(funcs) + tuple(opts) if n not in ns]
    if missing:
        raise RuntimeError(f"{Path(path).name} から取り出せない名前: {missing}")
    return ns


def light():
    """onestroke.py の定数（SPLITS・EVAL_SEED・FORMS など）、小さな関数（parse_idx・parse_mix・kana_band）、
    LiftOpts・CutOpts・PauseOpts の既定の値（辞書）。onestroke を読み込まずに、ソースから取り出す。

    onestroke を読み込むと torch も読み込まれ、plan・compare・guard が遅くなる。値を写して持つと、onestroke.py を変えたときに
    食い違う。ソースから取り出せば、もとは 1 つのまま。取り出した値が onestroke の値と同じことは、検査 T12 で確かめる。
    """
    if not _LIGHT:
        ns = _extract(HERE / "onestroke.py", LIGHT_CONSTS, LIGHT_FUNCS, LIGHT_OPTS, {"math": math})
        ns["mcnemar"] = _extract(HERE / "compare_encoders.py", funcs=("mcnemar",), ns={"comb": math.comb})["mcnemar"]
        _LIGHT["v"] = _Bag({k: ns[k] for k in LIGHT_CONSTS + LIGHT_FUNCS + LIGHT_OPTS + ("mcnemar",)})
    return _LIGHT["v"]


def norm_mix(text, allowed) -> list:
    """割合の指定を、比べられる形に直す（合計 1、割合 0 の名前は落とす、書いた順）。読めなければ None。"""
    if text is None or text == "":
        return None
    try:
        return [[k, round(float(v), 9)] for k, v in light().parse_mix(str(text), allowed) if v > 0]
    except ValueError:
        return None


def parse_sets(text) -> list[tuple[str, list[int]]]:
    """--sets の指定 → [(組の名前, 文の番号のリスト), …]。「,」で組を分ける。組は、名前（m1・m2・mon…）か範囲（650:750）。「+」でつなげる（m1+m2）。"""
    L = light()
    out = []
    for part in names(text):
        try:
            out.append((part, L.parse_idx(L.SPLITS[part] if part in L.SPLITS else part)))
        except ValueError as e:
            raise Stop(f"--sets: {e}") from None
    if not out:
        raise Stop("--sets が空")
    seen: set = set()
    for name, idxs in out:
        if seen & set(idxs):
            raise Stop(f"--sets の組どうしが重なっている: {text!r}")
        seen |= set(idxs)
    return out


def measured_idxs() -> set:
    L = light()
    return {i for name in MEASURED for i in L.parse_idx(name)}


# ---------------------------------------------------------------- 統計

def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return int(prev[-1])


def wilson(k: int, n: int, z: float = Z95) -> tuple:
    """割合 k/n の Wilson の 95% 区間。"""
    if n <= 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def holm(pvals: dict) -> dict:
    """Holm の補正。{名前: p} → {名前: 補正した p}。小さい順に (m−i) 倍して、前の値より小さくならないようにする。"""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def diff_ci(only_new: int, only_base: int, n: int, z: float = Z95) -> dict:
    """対応のある割合の差（新 − 基準）と 95% 区間。n 文で、新だけ正解 b、基準だけ正解 c のとき、d = (b−c)/n、
    標準誤差 = sqrt(b + c − (b−c)²/n)/n。b + c が MIN_DISCORD（10）より少なければ、区間は出さない。"""
    if n <= 0:
        return {"diff": None, "lo": None, "hi": None, "se": None}
    b, c = int(only_new), int(only_base)
    d = (b - c) / n
    if b + c < MIN_DISCORD:
        return {"diff": d, "lo": None, "hi": None, "se": None}
    se = math.sqrt(max(b + c - (b - c) ** 2 / n, 0.0)) / n
    return {"diff": d, "lo": d - z * se, "hi": d + z * se, "se": se}


def sign_test(n_up: int, n_down: int) -> float:
    """符号検定（両側・正確）。"""
    n = int(n_up) + int(n_down)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n_up, n_down) + 1)) / 2 ** n) if n else 1.0


def boot_cer_diff(edit_base, edit_new, n_gold, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> tuple:
    """文字誤り率（合計）の差（新 − 基準）の、文を単位にしたブートストラップの 95% 区間。種は固定。"""
    eb, en, g = np.asarray(edit_base, float), np.asarray(edit_new, float), np.asarray(n_gold, float)
    n = len(g)
    if n == 0 or g.sum() <= 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    step = max(1, 2_000_000 // max(n, 1))
    for k in range(0, reps, step):
        idx = rng.integers(n, size=(min(step, reps - k), n))
        den = np.maximum(g[idx].sum(1), 1.0)
        out[k:k + len(idx)] = (en[idx].sum(1) - eb[idx].sum(1)) / den
    lo, hi = np.percentile(out, [2.5, 97.5])
    return (float(lo), float(hi))


def h4_verdict(lo, hi, margin: float) -> str:
    """「文節ごとが落ちない」の判定。差（新 − 基準）の 95% 区間 [lo, hi] と、前もって決めた幅 margin（負の数）から。
    下の端が幅より上なら「落ちていない」、上の端が 0 より下なら「落ちた」、どちらでもなければ「どちらとも言えない」。
    区間がない（入れ替わる文が少ない）ときは「区間なし」。"""
    if lo is None or hi is None:
        return "区間なし"
    if lo > margin:
        return "落ちていない"
    if hi < 0:
        return "落ちた"
    return "どちらとも言えない"


def rw_forgot(before: float, after: float, rel: float = 0.10, abs_: float = 0.005) -> bool:
    """P01 の追加学習で、長いなぞりを「忘れた」か。後が前より、相対で rel（1 割）を超えて悪く、かつ差が abs_（0.005）以上。"""
    eps = 1e-12
    return bool(after > before * (1 + rel) + eps and after - before >= abs_ - eps)


# ---------------------------------------------------------------- 集計（文ごとの記録のリスト → ますごとの数）

def cell(rows: list) -> dict:
    """ます 1 つ：文の数、読みの一致（数・割合・Wilson の 95% 区間）、文の一致、文字誤り率（合計・文ごとの平均）、上位 3 件、暴走、
    読み取り部だけの値。20 文より少ないますは ref（参考）が真。"""
    n = len(rows)
    out: dict = {"n": int(n), "ref": bool(n < MIN_CELL)}
    if not n:
        return out
    if "read" in rows[0]:
        k = int(sum(bool(r["read"]) for r in rows))
        lo, hi = wilson(k, n)
        gold = sum(int(r["n_gold"]) for r in rows)
        out.update({"read_k": k, "read": k / n, "read_ci": [lo, hi],
                    "surf_k": int(sum(bool(r["surf"]) for r in rows)), "surf": sum(bool(r["surf"]) for r in rows) / n,
                    "surf_nfc": sum(bool(r.get("surf_nfc", r["surf"])) for r in rows) / n,
                    "cer_micro": sum(int(r["edit"]) for r in rows) / max(gold, 1), "cer_macro": float(np.mean([r["cer"] for r in rows])),
                    "read3": sum(bool(r["read3"]) for r in rows) / n, "surf3": sum(bool(r["surf3"]) for r in rows) / n,
                    "runaway": int(sum(bool(r.get("runaway")) for r in rows))})
    enc = [r["enc"] for r in rows if r.get("enc")]
    if enc:
        out.update({"enc_n": int(len(enc)),
                    "enc_cer": sum(e["edit"] for e in enc) / max(sum(e["n_keys"] for e in enc), 1),
                    "enc_cer_joined": sum(e["edit_joined"] for e in enc) / max(sum(e["n_keys_joined"] for e in enc), 1),
                    "enc_all_exact": sum(bool(e["all_exact"]) for e in enc) / len(enc),
                    "enc_ctc_median": float(np.median([e["ctc_score"] for e in enc]))})
    return out


def band_of(info: dict) -> str:
    """長さの帯。その他は、5 かな以下と 25 かな以上を分ける。"""
    if info["band"] != "other":
        return info["band"]
    return "<=5" if info["n_kana"] <= 5 else ">=25"


def yn(v) -> str:
    return "yes" if v else "no"


SPLITTERS = (                                        # 分け方の名前 → 文ごとの記録からますの名前を出す関数（None なら、そのますに入れない）
    ("band", lambda r: band_of(r["info"])),
    ("kana6_24", lambda r: yn(r["info"]["kana6_24"])),
    ("boundary_overlap", lambda r: yn(r["info"]["boundary_overlap"])),
    ("n_lift", lambda r: str(int(r["n_lift"]))),
    ("cut_at_boundary", lambda r: (yn(any(r["cut_at_boundary"])) if r.get("cut_at_boundary") else None)),
    ("cut_in_double", lambda r: (yn(any(r["cut_in_double"])) if r.get("cut_in_double") else None)),
    ("max_stroke", lambda r: "<=256" if r["max_frames"] <= 256 else ">256"),
    ("near_train", lambda r: yn(r["info"].get("near_train"))),
    ("read_in_train", lambda r: yn(r["info"].get("read_in_train"))),
    ("romaji_mismatch", lambda r: yn(r["info"]["romaji_mismatch"])),
    ("pair", lambda r: yn(r["info"]["pair"])),
    ("over_cap", lambda r: yn(r["over_cap"])),
    ("ctx_over", lambda r: yn(r["ctx_over"])),
)
SPLIT_LABELS = {"band": "長さの帯（かな）", "kana6_24": "6〜24 かな", "boundary_overlap": "境目の重なり", "n_lift": "離れた回数（実際に切れた数）",
                "cut_at_boundary": "切った位置に、文節の境目がある", "cut_in_double": "切った位置に、同じキーの連続の中がある",
                "max_stroke": "最長の 1 本（フレーム）", "near_train": "文節 1 つだけ違う学習用の文がある", "read_in_train": "読みが同じ学習用の文がある",
                "romaji_mismatch": "綴りが食い違う文", "pair": "最小対の語を含む文", "over_cap": "学習の上限（1,024）を超える", "ctx_over": "文脈の上限を超える"}
CELL_ORDER = ("<=5", "6-10", "11-16", "17-24", ">=25", "yes", "no", "0", "1", "2", "<=256", ">256")


def aggregate(rows: list) -> dict:
    """文ごとの記録のリスト → {"all": ます, "by": {分け方: {ますの名前: ます}}}。集計は、この関数 1 つにまとめてある。"""
    by: dict = {}
    for name, fn in SPLITTERS:
        groups: dict = {}
        for r in rows:
            k = fn(r)
            if k is not None:
                groups.setdefault(k, []).append(r)
        by[name] = {k: cell(groups[k]) for k in sorted(groups, key=lambda k: (CELL_ORDER.index(k) if k in CELL_ORDER else 99, k))}
    return {"all": cell(rows), "by": by}


# ---------------------------------------------------------------- α の決まり

def pick_alpha(table: dict, alphas) -> float:
    """読みの一致が最も高い α（同じなら、文字誤り率（文ごとの平均）が低い方。それも同じなら、候補の並びで先のもの）。eval_decode.py と同じ式。"""
    return float(max(alphas, key=lambda a: (table[akey(a)]["read"], -table[akey(a)]["cer"])))


def alpha_at_edge(best, alphas) -> bool:
    return float(best) == max(float(a) for a in alphas)


def choose_alpha(measure, alphas, extend) -> dict:
    """α を決める。measure(α) → {"read", "cer", …}。選ばれた α が候補の上の端なら、extend の値を足して、同じ式で選び直す。
    足した値でも端が選ばれたら、そのまま使い、edge（端）の印を付ける。"""
    cands = [float(a) for a in alphas]
    table = {akey(a): measure(a) for a in cands}
    best, extended = pick_alpha(table, cands), False
    extra = [float(a) for a in extend if float(a) not in cands]
    if alpha_at_edge(best, cands) and extra:
        for a in extra:
            table[akey(a)] = measure(a)
        cands = cands + extra
        best, extended = pick_alpha(table, cands), True
    return {"chosen": best, "table": table, "candidates": cands, "extended": extended, "edge": bool(alpha_at_edge(best, cands))}


# ---------------------------------------------------------------- --check_against（eval_decode.py の JSON との突き合わせ）

def ref_alpha_label(ref: dict) -> tuple:
    """eval_decode.py の JSON → (突き合わせる α, 合成の表のキー)。α は JSON の "alpha" の値。"""
    a = float(ref["alpha"])
    return a, (f"ビーム探索＋CTC（α={a}）" if a > 0 else "ビーム探索（α=0）")


def check_against(ref: dict, alpha_table: dict, test_cell: dict) -> dict:
    """自分の値を eval_decode.py の JSON と突き合わせる。
    alpha_table：chunk の α の表（α → {"read", "cer", "n"}）。test_cell：最初の組の chunk の、JSON の α での値（{"n", "read", "surf", "cer_macro", "read3", "surf3"}）。
    読みの一致で CHECK_TOL（2）文までのずれは「一致」。文の数が違うときと、3 文以上ずれたときは「食い違い」。"""
    a, label = ref_alpha_label(ref)
    rows, worst, problems = [], 0.0, []
    for key, r in ref["synth_dev"].items():
        m = alpha_table.get(akey(key))
        if m is None:
            problems.append(f"α={key} の値が、自分の側にない")
            continue
        if int(m["n"]) != int(r["n"]):
            problems.append(f"α を決める文の数が違う（自分 {m['n']}、JSON {r['n']}）")
        d = abs(m["read"] * m["n"] - r["read"] * r["n"])
        worst = max(worst, d)
        rows.append({"what": f"α の表 α={key}", "mine_read": m["read"], "ref_read": r["read"], "mine_cer": m["cer"], "ref_cer": r["cer"], "diff_sents": round(d, 6)})
    if label not in ref["synth_test"]:
        problems.append(f"JSON の合成の表に「{label}」の行がない")
    else:
        r = ref["synth_test"][label]
        if int(test_cell["n"]) != int(r["n"]):
            problems.append(f"測る文の数が違う（自分 {test_cell['n']}、JSON {r['n']}）")
        d = abs(test_cell["read"] * test_cell["n"] - r["read"] * r["n"])
        worst = max(worst, d)
        rows.append({"what": f"最初の組の chunk（{label}）", "mine_read": test_cell["read"], "ref_read": r["read"],
                     "mine_cer": test_cell["cer_macro"], "ref_cer": r["cer"], "mine_surf": test_cell["surf"], "ref_surf": r["surf"],
                     "mine_read3": test_cell["read3"], "ref_read3": r["read3"], "mine_surf3": test_cell["surf3"], "ref_surf3": r["surf3"],
                     "diff_sents": round(d, 6)})
    ok = not problems and worst <= CHECK_TOL + 1e-6
    return {"alpha": a, "label": label, "rows": rows, "max_diff_sents": round(worst, 6), "tolerance": CHECK_TOL, "problems": problems, "ok": bool(ok)}


def out_names(out_dir: Path, kind: str, tag: str, mismatch: bool = False) -> tuple:
    stem = f"os1_{kind}_{tag}" + ("_MISMATCH" if mismatch else "")
    return out_dir / f"{stem}.json", out_dir / f"{stem}.md"


# ---------------------------------------------------------------- plan（決めごとの固定）

def comparisons_table(core: bool, sets: list) -> list:
    """主な比較の表（測る前に固定する）。new が新、base が基準。may_differ は、2 つの学習の引数のうち、違ってよいもの。"""
    first, both = [sets[0]], list(sets)
    same = ["forms", "name"]
    rows = [
        {"id": "H1", "new": "Bboth", "base": "A", "cond": "one", "sets": first, "metric": "read", "test": "mcnemar", "holm": True, "may_differ": None,
         "what": "合計の差。読み取り部・更新数・入力の形の 3 つが同時に違う。これだけでは、何が効いたかは言えない"},
        {"id": "H2", "new": "Bllm", "base": "ctrl", "cond": "one", "sets": first, "metric": "read", "test": "mcnemar", "holm": True, "may_differ": same,
         "what": "一筆に合わせた学習の効果（読み取り部は今のまま。違うのは形の割合だけ）"},
        {"id": "H3", "new": "enc_new", "base": "enc_old", "cond": "one", "sets": first, "metric": "enc_cer_sentence", "test": "sign", "holm": True,
         "may_differ": None, "source": "enc_runs",
         "what": "読み取り部が長いなぞりを読めるようになったか。encctl を回していなければ、「長いなぞりを入れた効果＋ K 更新ぶん長く学習した効果」"},
        {"id": "H5", "new": "Bboth", "base": "ctlnew", "cond": "one", "sets": first, "metric": "read", "test": "mcnemar", "holm": True, "may_differ": same,
         "what": "新しい読み取り部の上での、一筆に合わせた学習の効果（違うのは形の割合だけ）"},
        {"id": "H4a_Bboth", "new": "Bboth", "base": "A", "cond": "chunk", "sets": both, "metric": "read", "test": "margin", "holm": False, "may_differ": None,
         "what": "今の使い方（文節ごと）を壊していないか"},
        {"id": "H4a_Bllm", "new": "Bllm", "base": "A", "cond": "chunk", "sets": both, "metric": "read", "test": "margin", "holm": False, "may_differ": None,
         "what": "今の使い方（文節ごと）を壊していないか"},
        {"id": "H4b_Bllm", "new": "Bllm", "base": "ctrl", "cond": "chunk", "sets": both, "metric": "read", "test": "margin", "holm": False, "may_differ": same,
         "what": "一筆を混ぜた代償（同じ更新数どうし）"},
        {"id": "H4b_Bboth", "new": "Bboth", "base": "ctlnew", "cond": "chunk", "sets": both, "metric": "read", "test": "margin", "holm": False, "may_differ": same,
         "what": "一筆を混ぜた代償（同じ更新数どうし。新しい読み取り部）"},
    ]
    if core:
        rows = [r for r in rows if "ctlnew" not in (r["new"], r["base"])]
    return rows


def cmd_plan(args) -> int:
    L = light()
    out = Path(args.out)
    if out.exists():
        raise Stop(f"決めごとのファイルがすでにある（作り直さない）: {out}。変えるときは、札（TAG）を付けた新しい名前で作る")
    try:
        L.parse_mix(args.forms, L.FORMS)
        L.parse_mix(args.ja_mix, L.KINDS)
    except ValueError as e:
        raise Stop(f"--forms／--ja_mix: {e}") from None
    sets = parse_sets(args.sets)
    if args.mini and any(set(idxs) & measured_idxs() for _, idxs in sets):
        raise Stop("--mini（検査用の小さい形）では、測る文（m1・m2）を使わない。--sets mon にする")
    if args.K < 1 or args.N < 1 or args.seed < 0 or args.lr_enc <= 0 or args.lr_llm <= 0 or args.margin <= 0:
        raise Stop("--K・--N は 1 以上、--seed は 0 以上、--lr_enc・--lr_llm・--margin は正の数にする")
    ref = load_json(args.rw_ref) if Path(args.rw_ref).is_file() else None
    ra = (ref or {}).get("args", {})
    rw = {"train": ra.get("train", "words"), "replay": ra.get("replay", "mix"), "steps": int((ref or {}).get("steps", 50)),
          "lr": float(ra.get("lr", 2e-4)), "p_real": float(ra.get("p_real", 0.25)), "batch": int(ra.get("batch", 128)),
          "seed": int(ra.get("seed", 0)), "workers": int(ra.get("workers", 4)), "n_train": int((ref or {}).get("n_train", 217)),
          "ref": str(Path(args.rw_ref).resolve()) if ref else None}
    mini = bool(args.mini)
    plan = {
        "schema": PLAN_SCHEMA, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag or "", "core": bool(args.core), "mini": mini,
        "train": {
            "encoder": {"K": int(args.K), "lr": float(args.lr_enc), "warmup": 200, "sched": "cosine", "ja_mix": args.ja_mix, "p_futo": 0.5,
                        "max_frames": int(L.OS_MAX_FRAMES), "cost": int(L.ENC_COST), "max_batch": 16 if mini else 128,
                        "pool_items": 64 if mini else 4096, "seed": int(args.seed), "workers": 0 if mini else 6},
            "llm": {"N": int(args.N), "lr": float(args.lr_llm), "warmup": 50, "batch": 2 if mini else 8, "forms": args.forms,
                    "max_stroke_frames": int(L.OS_MAX_FRAMES), "max_sent_frames": int(L.OS_MAX_FRAMES), "seed": int(args.seed),
                    "workers": 0 if mini else 6, "stage": 3, "size": "small", "save": "last"},
            "rw": rw,
            "rwl": {"real": "words", "sched": "const", "steps": 3 if mini else rw["steps"], "lr": rw["lr"], "p_real": rw["p_real"], "seed": rw["seed"],
                    "workers": 0 if mini else rw["workers"], "ja_mix": args.ja_mix, "max_frames": int(L.OS_MAX_FRAMES), "n_real": rw["n_train"]},
        },
        "roles": {
            "A": {"weights": "fix", "encoder": "old", "forms": None},
            "B0": {"weights": "fix", "encoder": "new", "forms": None},
            "Bllm": {"weights": "fix から N 更新", "encoder": "old", "forms": args.forms},
            "ctrl": {"weights": "fix から N 更新", "encoder": "old", "forms": "chunk:1"},
            "Bboth": {"weights": "fix から N 更新", "encoder": "new", "forms": args.forms},
            "ctlnew": {"weights": "fix から N 更新", "encoder": "new", "forms": "chunk:1"},
        },
        "inputs": {"fix": file_rec(args.fix), "enc0": file_rec(args.enc0), "enc_rw": file_rec(args.enc_rw),
                   **{n: file_rec(runlog.DATA / n) for n in ("sentences_train.jsonl", "sentences_test.jsonl", "words.jsonl")}},
        "eval": {"sets": [n for n, _ in sets], "conds": list(L.FORMS), "conds_ref": [] if args.core else list(L.REF_CONDS), "conds2": list(CONDS2_DEFAULT),
                 "seed": int(L.EVAL_SEED), "alphas": [0.0, 0.5] if mini else list(ALPHAS_DEFAULT), "alpha_extend": list(ALPHA_EXTEND_DEFAULT),
                 "alpha_mode": "per_mode", "n_alpha": 2 if mini else 100, "beams": 8, "limit": 3 if mini else 0,
                 "lift": dict(L.LiftOpts), "cut": dict(L.CutOpts), "pause": dict(L.PauseOpts)},
        "comparisons": comparisons_table(bool(args.core), [n for n, _ in sets]),
        "cond_pairs": [list(p) for p in COND_PAIRS],
        "margin": {"read": -float(args.margin) / 100.0, "cer": float(args.margin_cer)},
        "scope": args.scope,
        "rw_rule": {"set": "mon", "cond": "one", "metric": "enc_cer", "rel": float(args.rw_rel), "abs": float(args.rw_abs),
                    "text": "mon の一筆（one）の、読み取り部だけの綴りの文字誤り率（合計）が、追加学習の前より、相対で rel を超えて悪く、かつ差が abs 以上なら「忘れた」。"
                            "忘れていたら、代わりの手段（長いなぞりを復習に入れた追加学習）の読み取り部を使う"},
        "extend_rule": EXTEND_RULE,
    }
    if args.core:
        plan["roles"].pop("ctlnew")
    runlog.write_json(out, plan)
    access_log(out.parent, "plan", out.name, f"K={args.K}", f"N={args.N}", f"tag={args.tag}")
    print(f"決めごとを固定した: {out}（札 {args.tag or '（なし）'}、K={args.K}、N={args.N}、主な比較 {len(plan['comparisons'])} 個"
          f"{'、core' if args.core else ''}{'、mini' if mini else ''}）", flush=True)
    return 0


def load_plan(path) -> dict:
    plan = load_json(path)
    if plan.get("schema") != PLAN_SCHEMA:
        raise Stop(f"決めごとのファイルの形式が違う: {path}")
    plan["_path"], plan["_sha256"] = str(Path(path).resolve()), runlog.sha256_file(path)
    return plan


# ---------------------------------------------------------------- 設定の照合（guard と compare が使う）

def _need(bad: list, who: str, label: str, got, want) -> None:
    if got != want:
        bad.append(f"{who}: {label} が plan と違う（今 {got!r}、plan {want!r}）")


def train_record(man: dict, path=None) -> dict:
    """学習の記録（manifest）から、照合に使う所だけを取り出す（評価の結果の train の欄に写す形）。"""
    f = man.get("files", {})
    ex = man.get("extra", {})

    def pick(k):
        return {"path": f[k].get("path"), "sha256": f[k].get("sha256")} if k in f else None
    return {"manifest": str(path) if path else None, "args": man.get("args", {}), "files": {k: pick(k) for k in ("init", "encoder", "out")},
            "step": ex.get("step"), "steps": ex.get("steps"), "save": ex.get("save")}


def check_llm_train(train, plan: dict, role: str, new_sha=None) -> list:
    """一体型の学習の記録（train の欄）を、plan のその役の設定と照合する。食い違いの説明のリストを返す。"""
    L = light()
    bad: list = []
    spec, exp = plan["roles"][role], plan["train"]["llm"]
    if spec["forms"] is None:
        return [f"{role}: この役は学習しない（学習の記録と照合できない）"]
    if not train:
        return [f"{role}: 学習の記録（train の欄。<重みの名前>_manifest.json）がない"]
    a = train.get("args", {})
    _need(bad, role, "更新数（--steps）", a.get("steps"), exp["N"])
    _need(bad, role, "保存された更新数", train.get("step"), exp["N"])
    for key in ("batch", "lr", "warmup", "seed", "workers", "max_stroke_frames", "max_sent_frames", "stage", "size", "save"):
        _need(bad, role, f"--{key}", a.get(key), exp[key])
    if norm_mix(a.get("forms"), L.FORMS) != norm_mix(spec["forms"], L.FORMS):
        bad.append(f"{role}: 形の割合（--forms）が plan と違う（今 {a.get('forms')!r}、plan {spec['forms']!r}）")
    files = train.get("files", {})
    _need(bad, role, "--init の sha256（_fix のはず）", (files.get("init") or {}).get("sha256"), plan["inputs"]["fix"]["sha256"])
    want = plan["inputs"]["enc_rw"]["sha256"] if spec["encoder"] == "old" else new_sha
    if want is not None:
        _need(bad, role, "学習に使った読み取り部の sha256（" + ("今の読み取り部" if spec["encoder"] == "old" else "選ばれた新しい読み取り部") + "のはず）",
              (files.get("encoder") or {}).get("sha256"), want)
    return bad


def check_plan_sha(res: dict, plan: dict, who: str) -> list:
    """結果（評価・読み取り部だけの評価・選んだ記録）を作ったときの plan が、渡された plan と同じか（sha256 で比べる）。
    判定の幅・文の範囲・主な比較の表は plan に書いてある。測ったあとに作った別の plan を渡しても、「主な比較」にならないようにする。"""
    got = (res.get("plan") or {}).get("sha256")
    if got == plan["_sha256"]:
        return []
    if not got:
        return [f"{who}: plan なしで作った結果（結果に、作ったときの plan の sha256 がない）。主な比較には使えない"]
    return [f"{who}: 作ったときの plan が、渡された plan と違う（結果の plan {got[:12]}…、渡された plan {plan['_sha256'][:12]}…）。"
            "幅・範囲・主な比較の表は、測る前に固定した plan のものを使う"]


def check_eval_settings(res: dict, plan: dict, who: str, kind: str = "run") -> list:
    """評価の結果の設定（文の組、条件、種、α の候補と決まり、ビーム幅、加工の値）を、plan と照合する。"""
    bad: list = []
    s, e = res.get("settings", {}), plan["eval"]
    keys = ("sets", "conds", "conds_ref", "conds2", "seed", "alphas", "alpha_extend", "alpha_mode", "n_alpha", "beams", "limit", "lift", "cut", "pause") \
        if kind == "run" else ("conds", "seed", "limit", "lift", "cut", "pause")
    for k in keys:
        _need(bad, who, f"評価の設定 {k}", s.get(k), e[k])
    return bad


def check_result_role(res: dict, plan: dict, role: str, new_sha=None) -> list:
    """評価の結果（os1_eval_*.json）を、plan のその役の設定と照合する。"""
    bad: list = []
    if res.get("schema") != EVAL_SCHEMA:
        return [f"{role}: 評価の結果の形式が違う"]
    if res.get("mismatch"):
        bad.append(f"{role}: --check_against が食い違った結果（_MISMATCH）は使えない")
    bad += check_plan_sha(res, plan, role)
    if res.get("offplan"):
        bad.append(f"{role}: plan と違う設定で測った結果（--offplan）: {res.get('offplan_diffs')}")
    else:
        bad += check_eval_settings(res, plan, role)
    spec = plan["roles"][role]
    if spec["forms"] is None:
        _need(bad, role, "一体型の重みの sha256（_fix のはず）", res["ckpt"]["sha256"], plan["inputs"]["fix"]["sha256"])
        if res.get("train"):
            bad.append(f"{role}: 学習した重みの結果になっている（この役は _fix をそのまま使う）")
    else:
        bad += check_llm_train(res.get("train"), plan, role, new_sha)
    want = plan["inputs"]["enc_rw"]["sha256"] if spec["encoder"] == "old" else new_sha
    if want is not None:
        _need(bad, role, "評価に使った読み取り部の sha256（" + ("今の読み取り部" if spec["encoder"] == "old" else "選ばれた新しい読み取り部") + "のはず）",
              res["encoder"]["sha256"], want)
    return bad


def check_enc_manifest(man: dict, plan: dict, who: str = "enc") -> list:
    """新しい読み取り部の学習の記録（train_encoder_os.py の manifest）を、plan と照合する。"""
    L = light()
    bad: list = []
    a, ex, exp = man.get("args", {}), man.get("extra", {}), plan["train"]["encoder"]
    _need(bad, who, "更新数（--steps）", a.get("steps"), exp["K"])
    _need(bad, who, "保存された更新数", ex.get("step"), exp["K"])
    for key in ("lr", "warmup", "sched", "p_futo", "max_frames", "max_batch", "pool_items", "seed", "workers"):
        _need(bad, who, f"--{key}", a.get(key), exp[key])
    _need(bad, who, "バッチの上限（件数 × 長さ²）", ex.get("cost"), exp["cost"])
    _need(bad, who, "--real（主の読み取り部は、実データを混ぜない）", a.get("real"), None)
    if norm_mix(a.get("ja_mix"), L.KINDS) != norm_mix(exp["ja_mix"], L.KINDS):
        bad.append(f"{who}: 日本語の合成の割合（--ja_mix）が plan と違う（今 {a.get('ja_mix')!r}、plan {exp['ja_mix']!r}）")
    _need(bad, who, "--init の sha256（enc_en_mix.pt のはず）", (man.get("files", {}).get("init") or {}).get("sha256"), plan["inputs"]["enc0"]["sha256"])
    return bad


def check_rw_finetune(fin: dict, plan: dict, who: str = "rw", before_sha=None) -> list:
    """P01 の追加学習の記録（finetune_real.py の _finetune.json）を、plan と照合する。"""
    bad: list = []
    a, exp = fin.get("args", {}), plan["train"]["rw"]
    for key in ("train", "replay", "lr", "p_real", "batch", "seed", "workers"):
        _need(bad, who, f"--{key}", a.get(key), exp[key])
    _need(bad, who, "ステップ数", fin.get("steps"), exp["steps"])
    _need(bad, who, "実データの件数", fin.get("n_train"), exp["n_train"])
    if before_sha is not None:
        init = Path(str(a.get("init", "")))
        got = runlog.sha256_file(init) if init.is_file() else None
        _need(bad, who, "--init の sha256（追加学習の前の新しい読み取り部のはず）", got, before_sha)
    return bad


def check_rwl_manifest(man: dict, plan: dict, who: str = "rwl", before_sha=None) -> list:
    """代わりの手段（train_encoder_os.py --real words）の記録を、plan と照合する。"""
    L = light()
    bad: list = []
    a, ex, exp = man.get("args", {}), man.get("extra", {}), plan["train"]["rwl"]
    for key in ("real", "sched", "steps", "lr", "p_real", "seed", "workers", "max_frames"):
        _need(bad, who, f"--{key}", a.get(key), exp[key])
    _need(bad, who, "保存された更新数", ex.get("step"), exp["steps"])
    _need(bad, who, "実データの件数", (ex.get("real") or {}).get("n_items"), exp["n_real"])
    if norm_mix(a.get("ja_mix"), L.KINDS) != norm_mix(exp["ja_mix"], L.KINDS):
        bad.append(f"{who}: 日本語の合成の割合（--ja_mix）が plan と違う（今 {a.get('ja_mix')!r}、plan {exp['ja_mix']!r}）")
    if before_sha is not None:
        _need(bad, who, "--init の sha256（追加学習の前の新しい読み取り部のはず）", (man.get("files", {}).get("init") or {}).get("sha256"), before_sha)
    return bad


def choice_sha(choice: dict | None):
    """選んだ記録（os1_enc_choice.json）から、選ばれた読み取り部の sha256。記録にまだなければ、ファイルから取る（なければ None）。"""
    if not choice:
        return None
    if choice.get("chosen_sha256"):
        return choice["chosen_sha256"]
    p = Path(choice.get("chosen_path", ""))
    return runlog.sha256_file(p) if p.is_file() else None


# ---------------------------------------------------------------- guard

def cmd_guard_vars(args) -> int:
    L = light()
    plan = load_plan(args.plan)
    bad: list = []
    who = "変数"
    _need(bad, who, "K", int(args.K), plan["train"]["encoder"]["K"])
    _need(bad, who, "N", int(args.N), plan["train"]["llm"]["N"])
    _need(bad, who, "LR_ENC", float(args.lr_enc), plan["train"]["encoder"]["lr"])
    _need(bad, who, "LR_LLM", float(args.lr_llm), plan["train"]["llm"]["lr"])
    _need(bad, who, "SEED", int(args.seed), plan["train"]["llm"]["seed"])
    _need(bad, who, "SEED（読み取り部）", int(args.seed), plan["train"]["encoder"]["seed"])
    _need(bad, who, "TAG", args.tag or "", plan["tag"])
    _need(bad, who, "CORE", bool(args.core), plan["core"])
    _need(bad, who, "MINI", bool(args.mini), plan["mini"])
    if norm_mix(args.forms, L.FORMS) != norm_mix(plan["train"]["llm"]["forms"], L.FORMS):
        bad.append(f"{who}: FORMS が plan と違う（今 {args.forms!r}、plan {plan['train']['llm']['forms']!r}）")
    if norm_mix(args.ja_mix, L.KINDS) != norm_mix(plan["train"]["encoder"]["ja_mix"], L.KINDS):
        bad.append(f"{who}: JA_MIX が plan と違う（今 {args.ja_mix!r}、plan {plan['train']['encoder']['ja_mix']!r}）")
    if args.sets is not None:
        _need(bad, who, "SETS", names(args.sets), plan["eval"]["sets"])
    return report_guard(bad, f"guard vars: 変数は plan（{Path(args.plan).name}）と同じ", "plan を作り直すなら、札（TAG）を変える（前の出力は消さない）")


def report_guard(bad: list, ok_msg: str, hint: str = "") -> int:
    if bad:
        note("設定が食い違っている:")
        for b in bad:
            note(f"  - {b}")
        if hint:
            note(hint)
        return 2
    note(ok_msg)
    return 0


def cmd_guard_run(args) -> int:
    plan = load_plan(args.plan)
    role = args.role
    if role in ROLE_ORDER and role not in plan["roles"]:
        raise Stop(f"この plan に役 {role} はない（core の plan には ctlnew がない）")
    choice = load_json(args.enc_choice) if args.enc_choice else None
    new_sha = choice_sha(choice)
    if args.manifest:
        man = load_json(args.manifest)
        if role in ROLE_ORDER:
            bad = check_llm_train(train_record(man, args.manifest), plan, role, new_sha)
        elif role == "enc":
            bad = check_enc_manifest(man, plan)
        elif role == "rw":
            before_sha = None
            if args.before:                             # 追加学習の前の読み取り部（この実行の os1_enc.pt）。記録の --init が、これと同じ中身かを確かめる
                if not Path(args.before).is_file():
                    raise Stop(f"--before のファイルがない: {args.before}（追加学習の前の読み取り部。先に段 enc を回す）")
                before_sha = runlog.sha256_file(args.before)
            bad = check_rw_finetune(man, plan, before_sha=before_sha)
        elif role == "rwl":
            bad = check_rwl_manifest(man, plan)
        else:
            raise Stop(f"--role {role} は --manifest と一緒に使えない")
        what = args.manifest
    else:
        res = load_json(args.eval)
        if role in ROLE_ORDER:
            bad = check_result_role(res, plan, role, new_sha)
        elif role == "enc":
            bad = [] if res.get("schema") == ENC_SCHEMA else ["enc: 読み取り部だけの評価の結果の形式が違う"]
            bad += check_plan_sha(res, plan, "enc")
            bad += check_eval_settings(res, plan, "enc", kind="enc") if not res.get("offplan") else [f"enc: plan と違う設定で測った結果: {res.get('offplan_diffs')}"]
        elif role == "compare":
            bad = []
            _need(bad, "compare", "比較に使った plan の sha256", (res.get("plan") or {}).get("sha256"), plan["_sha256"])
            if args.runs:                               # 残っている比較が、今ある結果を全部比べたものか（途中で 1 回出した比較を、最後の比較として飛ばさない）
                now = {}
                for part in names(args.runs):
                    n, _, p = part.partition("=")
                    now[n] = str(Path(p).resolve())
                was = {n: r.get("path") for n, r in (res.get("runs") or {}).items()}
                enc_now = str(Path(args.enc_runs).resolve()) if args.enc_runs else None
                enc_was = (res.get("enc_runs") or {}).get("path")
                if not bad and (now != was or enc_now != enc_was):
                    more = sorted(set(now) - set(was)) + (["読み取り部だけの評価（H3）"] if enc_now and not enc_was else [])
                    raise Stop(f"残っている比較（{Path(args.eval).name}）は、今ある結果と違う組み合わせを比べたもの"
                               f"（前に比べた結果: {'、'.join(was) or 'なし'}。今ある結果: {'、'.join(now) or 'なし'}"
                               + (f"。増えたもの: {'、'.join(more)}" if more else "") + "）。"
                               "前の比較は消さずに、名前を変えて比べ直す（例 CMP=exp1b bash run_onestroke.sh compare）")
        else:
            raise Stop(f"--role {role} は --eval と一緒に使えない")
        what = args.eval
    return report_guard(bad, f"guard run: {role} の設定は plan と同じ（{Path(what).name}）",
                        "残っている出力の設定が plan と違う。出力を消さずに、札（TAG）を変えて、最初から回し直す")


def cmd_guard_real(args) -> int:
    import eval_encoder                                # ここで torch が読み込まれる（既存の読み込みをそのまま使うため）
    ref = load_json(args.ref)
    n = len(eval_encoder.load_trials())
    expect = int(args.expect) if args.expect is not None else int(ref["n_train"])
    traces = {p.name: {"size": int(p.stat().st_size), "sha256": runlog.sha256_file(p)} for p in sorted(eval_encoder.TRACES.glob("*.jsonl"))}
    if n != expect:
        raise Stop(f"単語モードの実データが {n} 件（期待 {expect} 件。{Path(args.ref).name} の n_train）。webapp/data/traces の記録が、"
                   "enc_en_mix_rw を作ったときと違う。このまま P01 の追加学習をすると、新しい読み取り部だけが違う実データで調整される。"
                   f"今の記録: {', '.join(f'{k}（{v['size']} バイト）' for k, v in traces.items())}")
    rec = {"schema": INPUTS_SCHEMA, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_words": int(n), "expect": expect,
           "ref": {"path": str(Path(args.ref).resolve()), "n_train": int(ref["n_train"])}, "traces_dir": str(eval_encoder.TRACES), "traces": traces}
    out = Path(args.out)
    if out.exists():
        old = load_json(out)
        if old.get("traces") != traces or old.get("n_words") != n:
            raise Stop(f"実データの記録（{out}）が残っていて、今の webapp/data/traces と中身が違う。前の記録を消さずに、札（TAG）を変える")
        note(f"guard real: 単語モードの実データは {n} 件で、前の記録（{out.name}）と同じ")
        return 0
    runlog.write_json(out, rec)
    access_log(out.parent, "guard_real", out.name, f"n={n}")
    note(f"guard real: 単語モードの実データは {n} 件（期待どおり）。記録: {out}")
    return 0


def enc_entry(res: dict, sha: str, label: str) -> dict:
    for e in res.get("encoders", []):
        if e.get("sha256") == sha:
            return e
    raise Stop(f"読み取り部だけの評価の結果に、{label}（sha256 {sha[:12]}…）がない")


def enc_rows(entry: dict, set_name: str, cond: str) -> list:
    return [r for r in entry.get("rows", []) if r["set"] == set_name and r["cond"] == cond]


def enc_cer_of(rows: list):
    return cell(rows).get("enc_cer") if rows else None


def cmd_guard_rw(args) -> int:
    plan = load_plan(args.plan)
    rule = plan["rw_rule"]
    out = Path(args.out)
    if out.exists():
        raise Stop(f"選んだ記録がすでにある（作り直さない）: {out}")
    res = load_json(args.enc_run)
    if res.get("schema") != ENC_SCHEMA:
        raise Stop(f"読み取り部だけの評価の結果の形式が違う: {args.enc_run}")
    # 選んだ記録は作り直せない。判定に使う結果が、この plan の設定（種・文の数・加工の値）で測ったものかを、先に確かめる
    bad = [f"enc_run: plan と違う設定で測った結果（--offplan）: {res.get('offplan_diffs')}"] if res.get("offplan") else check_eval_settings(res, plan, "enc_run", kind="enc")
    bad += check_plan_sha(res, plan, "enc_run")
    if bad:
        raise Stop("判定に使う読み取り部だけの評価の結果が、plan の設定で測ったものでない（選んだ記録は書かない）: " + "／".join(bad))
    before, after = file_rec(args.before), file_rec(args.after)
    eb, ea = enc_entry(res, before["sha256"], "追加学習の前の読み取り部"), enc_entry(res, after["sha256"], "追加学習の後の読み取り部")
    rb, ra = enc_rows(eb, rule["set"], rule["cond"]), enc_rows(ea, rule["set"], rule["cond"])
    if not rb or not ra:
        raise Stop(f"読み取り部だけの評価の結果に、{rule['set']} の {rule['cond']} の値がない")
    cb, ca = enc_cer_of(rb), enc_cer_of(ra)
    forgot = rw_forgot(cb, ca, rule["rel"], rule["abs"])
    long_b, long_a = [r for r in rb if r["max_frames"] >= 513], [r for r in ra if r["max_frames"] >= 513]
    fb = Path(args.fallback)
    chosen = "fallback" if forgot else "after"
    chosen_path = str(fb.resolve()) if forgot else after["path"]
    fb_sha = runlog.sha256_file(fb) if fb.is_file() else None
    rec = {"schema": CHOICE_SCHEMA, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rule": rule, "n": int(len(rb)),
           "values": {"before": cb, "after": ca, "diff": ca - cb, "rel": (ca - cb) / cb if cb else None},
           "forgot": bool(forgot),
           "also": {"one_513plus": {"n": int(len(long_b)), "before": enc_cer_of(long_b), "after": enc_cer_of(long_a)},
                    "chunk": {"before": enc_cer_of(enc_rows(eb, rule["set"], "chunk")), "after": enc_cer_of(enc_rows(ea, rule["set"], "chunk"))},
                    "note": "513 フレーム以上の帯の値と chunk の値は、並べるだけ（判定には使わない）"},
           "before": before, "after": after, "fallback": {"path": str(fb.resolve()), "sha256": fb_sha},
           "chosen": chosen, "chosen_path": chosen_path, "chosen_sha256": fb_sha if forgot else after["sha256"],
           "enc_run": file_rec(args.enc_run), "plan": {"path": plan["_path"], "sha256": plan["_sha256"]}}
    runlog.write_json(out, rec)
    access_log(out.parent, "guard_rw", out.name, f"forgot={forgot}", f"before={cb:.4f}", f"after={ca:.4f}")
    note(f"guard rw: {rule['set']} の一筆の綴りの文字誤り率（合計）は、追加学習の前 {cb:.4f} → 後 {ca:.4f}"
         f"（差 {ca - cb:+.4f}{f'、相対 {(ca - cb) / cb:+.1%}' if cb else ''}）。基準: 相対 {rule['rel']:.0%} 超 かつ 差 {rule['abs']} 以上 → "
         + ("「忘れた」。代わりの手段の読み取り部を使う（段 rwl を回す）" if forgot else "「忘れていない」。追加学習の後の読み取り部を使う")
         + f"。記録: {out}")
    return 0


def cmd_guard_chosen(args) -> int:
    rec = load_json(args.choice)
    if rec.get("schema") != CHOICE_SCHEMA:
        raise Stop(f"選んだ記録の形式が違う: {args.choice}")
    p = Path(rec["chosen_path"])
    if args.peek:                                     # 読むだけ（ファイルの確認も、書き足しもしない）
        print(p if not args.kind else rec["chosen"])
        return 0
    if not p.is_file():
        raise Stop(f"選ばれた読み取り部のファイルがない: {p}" + ("（代わりの手段が選ばれている。段 rwl を先に回す）" if rec.get("chosen") == "fallback" else ""))
    sha = runlog.sha256_file(p)
    if not rec.get("chosen_sha256"):                  # 代わりの手段は、選んだ時点ではまだない。できてから sha256 を書き足す
        rec["chosen_sha256"] = sha
        if rec.get("chosen") == "fallback":
            rec["fallback"]["sha256"] = sha
        runlog.write_json(args.choice, rec, overwrite=True)
        note(f"guard chosen: 選ばれた読み取り部の sha256 を記録に書き足した（{sha[:12]}…）")
    elif rec["chosen_sha256"] != sha:
        raise Stop(f"選ばれた読み取り部（{p}）の中身が、選んだときの記録と違う（今 {sha[:12]}…、記録 {rec['chosen_sha256'][:12]}…）")
    print(p if not args.kind else rec["chosen"])
    return 0


# ---------------------------------------------------------------- run・enc の入口の検査（モデルを読み込む前）

RUN_KEYS = ("sets", "conds", "conds_ref", "conds2", "seed", "alphas", "alpha_extend", "alpha_mode", "n_alpha", "beams", "limit")
ENC_KEYS = ("conds", "seed", "limit")


def _given(args, key):
    """コマンドに書かれた値（書かれていなければ None）。plan の値と比べられる形に直す。"""
    v = getattr(args, key, None)
    if v is None:
        return None
    if key in ("sets", "conds", "conds_ref", "conds2"):
        return names(v)
    if key in ("alphas", "alpha_extend"):
        return floats(v)
    return v


def eval_settings(args, kind: str) -> dict:
    """run・enc の入口の検査。評価の設定を決めて返す（モデルを読み込む前に呼ぶ。だめなら Stop）。

      ・--plan があれば、評価の設定を plan から読む。コマンドで別の値を書いていたら止まる。
        --offplan を付けると進むが、結果に「plan と違う設定」の印（offplan）が付く。
      ・m1・m2 の文を測るときは --plan が要る。
      ・測る文の番号と、α を決める文の番号が 1 つでも重なれば止まる（run だけ）。
    """
    L = light()
    plan = load_plan(args.plan) if args.plan else None
    defaults = {"sets": ["m1", "m2"] if kind == "run" else ["mon"], "conds": list(L.FORMS), "conds_ref": list(L.REF_CONDS), "conds2": list(CONDS2_DEFAULT),
                "seed": int(L.EVAL_SEED), "alphas": list(ALPHAS_DEFAULT), "alpha_extend": list(ALPHA_EXTEND_DEFAULT), "alpha_mode": "per_mode",
                "n_alpha": 100, "beams": 8, "limit": 0}
    keys = RUN_KEYS if kind == "run" else ENC_KEYS
    st: dict = {}
    diffs: list = []
    for k in keys:
        given = _given(args, k)
        base = plan["eval"][k] if plan else defaults[k]
        if given is None:
            st[k] = base
        else:
            st[k] = given
            if plan and given != base:
                diffs.append(f"{k}（コマンド {given!r}、plan {base!r}）")
    if kind == "enc":                                   # 読み取り部だけの評価は、文の組をコマンドで選ぶ（既定は mon。H3 のときだけ、最初の測る組）
        st["sets"] = _given(args, "sets") or defaults["sets"]
    for k, src in (("lift", L.LiftOpts), ("cut", L.CutOpts), ("pause", L.PauseOpts)):
        st[k] = dict(plan["eval"][k]) if plan else dict(src)
    if diffs and not getattr(args, "offplan", False):
        raise Stop("評価の設定が plan と違う: " + "、".join(diffs) + "。plan の値で測るなら、その引数を書かない。"
                   "わざと変えるなら --offplan（結果に「plan と違う設定」の印が付き、compare では「事後」の扱いになる）")
    st["offplan"], st["offplan_diffs"] = bool(diffs), diffs
    st["plan"] = {"path": plan["_path"], "sha256": plan["_sha256"], "tag": plan["tag"], "mini": plan["mini"], "core": plan["core"]} if plan else None

    all_conds = set(L.COND_CODE)
    for k in ("conds", "conds_ref", "conds2"):
        bad = [c for c in st.get(k, []) if c not in all_conds]
        if bad:
            raise Stop(f"--{k}: 知らない条件 {bad}（選べるのは {', '.join(L.COND_CODE)}）")
    if not st["conds"]:
        raise Stop("--conds が空")
    sets = parse_sets(",".join(st["sets"]))
    st["set_idxs"] = {name: idxs for name, idxs in sets}
    measured = set().union(*[set(idxs) for _, idxs in sets])
    if measured & measured_idxs() and not plan:
        raise Stop("測る文（m1・m2）に触るときは --plan が要る（測る文の値を見てから、判定の幅や主な比較を決められないようにするため）。"
                   "先に run_onestroke.sh plan で決めごとを固定する")
    if st["limit"] < 0 or st["seed"] < 0:
        raise Stop("--limit・--seed は 0 以上にする")
    if kind == "run":
        mode = str(st["alpha_mode"])
        if not (mode == "per_mode" or mode.startswith("fixed:") or mode.startswith("from:")):
            raise Stop(f"--alpha_mode は per_mode・fixed:<値>・from:<結果の json> のどれか: {mode!r}")
        if mode.startswith("fixed:"):
            try:
                float(mode[6:])
            except ValueError:
                raise Stop(f"--alpha_mode fixed:<値> の値が数でない: {mode!r}") from None
        alpha_all = L.parse_idx("alpha")
        if not 1 <= st["n_alpha"] <= len(alpha_all):
            raise Stop(f"--n_alpha は 1〜{len(alpha_all)} にする")
        if st["beams"] < 1 or not st["alphas"] or any(a < 0 for a in st["alphas"] + st["alpha_extend"]):
            raise Stop("--beams は 1 以上、--alphas は 1 つ以上で、α は 0 以上にする")
        st["alpha_idxs"] = alpha_all[len(alpha_all) - st["n_alpha"]:]      # 後ろから n_alpha 文（eval_decode.py と同じ取り方）
        if not mode.startswith("fixed:") and measured & set(st["alpha_idxs"]):
            raise Stop(f"測る文と、α を決める文（{st['alpha_idxs'][0]}〜{st['alpha_idxs'][-1]}）が重なっている: --sets {','.join(st['sets'])}")
        st["also_alpha"] = float(args.also_alpha) if args.also_alpha is not None else None
    return st


def public_settings(st: dict, kind: str) -> dict:
    keys = (RUN_KEYS + ("lift", "cut", "pause", "also_alpha")) if kind == "run" else (("sets",) + ENC_KEYS + ("lift", "cut", "pause"))
    return {k: st[k] for k in keys}


# ---------------------------------------------------------------- run・enc の中身（ここから下は torch を使う）

def encoder_only(encoder, item: dict, device: str) -> dict:
    """読み取り部だけの値（LLM を使わない）。1 文のなぞりだけを pad_feats で 1 つのバッチにして、読み取り部に入れる（beam_decode と同じ入れ方）。

    なぞりごとの greedy の綴りを、目標の綴り（meta["target_keys"]）と比べた編集の数と完全一致。
    なぞりごとの目標がない cut1 は、greedy の綴りをつないで、文全体の綴りと比べる。この「つないだ値」は、ほかの条件でも出す。
    正解の読みの CTC の点数（CTCGuide(lps).score(正解の読み, True)。なぞりの間に blank を 1 つ挟む）。
    """
    import torch
    from decode import CTCGuide
    from encoder import greedy
    from swipe_llm import pad_feats
    x, lens = pad_feats(item["feats"])
    with torch.no_grad():
        lp, ol = encoder(x.to(device), lens.to(device))
    lp = lp.float().cpu()
    n = len(item["feats"])
    preds = [greedy(lp[j], int(ol[j])) for j in range(n)]
    meta = item["meta"]
    targets = meta.get("target_keys")
    whole = "".join(targets) if targets is not None else "".join(meta["keys"])
    joined = "".join(preds)
    e_joined = edit_distance(joined, whole)
    if targets is not None and len(targets) == n:
        edits = [edit_distance(p, t) for p, t in zip(preds, targets)]
        e_sum, n_keys, exact = sum(edits), sum(len(t) for t in targets), all(p == t for p, t in zip(preds, targets))
    else:                                             # cut1：切る位置がキーの間なので、なぞりごとの目標がない
        e_sum, n_keys, exact = e_joined, len(whole), joined == whole
    guide = CTCGuide([lp[j, : int(ol[j])].numpy() for j in range(n)])
    return {"greedy": preds, "edit": int(e_sum), "n_keys": int(n_keys), "all_exact": bool(exact),
            "edit_joined": int(e_joined), "n_keys_joined": int(len(whole)), "ctc_score": float(guide.score(item["gold_r"], True))}


def base_row(set_name: str, item: dict) -> dict:
    """文ごとの記録のうち、モデルによらない部分。なぞりの座標・特徴量は入れない。"""
    meta = item["meta"]
    proc = meta.get("cut") or meta.get("pause")
    return {"set": set_name, "cond": item["cond"], "idx": int(item["idx"]), "info": item["info"], "sp": item["sp"],
            "n_strokes": int(len(item["frames"])), "frames": [int(f) for f in item["frames"]], "max_frames": int(item["max_frames"]),
            "over_cap": bool(item["over_cap"]), "ctx_over": bool(item["ctx_over"]), "fp": item["fp"],
            "n_lift": int(meta.get("n_lift", 0)), "cut_at_boundary": [bool(v) for v in meta.get("cut_at_boundary", [])],
            "cut_in_double": [bool(v) for v in meta.get("cut_in_double", [])], "proc": proc,
            "gold_r": item["gold_r"], "gold_s": item["gold_s"]}


def decoded_fields(dec: dict | None, gold_r: str, gold_s: str) -> dict:
    """復号の結果（eval_decode.run の 1 件。None なら「復号せずに不正解」）→ 文ごとの記録に足す項目。"""
    if dec is None:
        pred_r, pred_s, cands, read3, surf3 = "", "", [], False, False
    else:
        pred_r, pred_s, cands, read3, surf3 = dec["pred_reading"], dec["pred"], list(dec["cands"]), bool(dec["read3"]), bool(dec["surf3"])
    nfc = unicodedata.normalize
    e = edit_distance(pred_r, gold_r)
    return {"pred_r": pred_r, "pred_s": pred_s, "cands": cands, "read": bool(pred_r == gold_r), "surf": bool(pred_s == gold_s),
            "surf_nfc": bool(nfc("NFC", pred_s) == nfc("NFC", gold_s)), "read3": read3, "surf3": surf3,
            "edit": int(e), "n_gold": int(len(gold_r)), "cer": float(e / max(len(gold_r), 1)),
            "runaway": bool(len(pred_r) > RUNAWAY * len(gold_r)), "decoded": dec is not None}


def decode_items(decode_run, model, tok, device, its: list, a: float, beams: int) -> list:
    """項目のリストを α で復号する（decode_run は eval_decode.run）。返り値は、項目ごとの復号の結果（its の順）。
    文脈の上限を超える項目（ctx_over）は、復号せずに None を返す（不正解に数える）。"""
    todo = [it for it in its if not it["ctx_over"]]
    got = iter(decode_run(model, tok, device, [(it["feats"], it["gold_r"], it["gold_s"]) for it in todo], a, beams))
    return [None if it["ctx_over"] else next(got) for it in its]


def build_items(osk, st: dict, groups: list, flags: list) -> dict:
    """評価用の軌跡を作る。groups：[(組の名前, 文の番号, 条件)]。返り値は (組, 条件) → 項目のリスト。info に、学習用の文との近さの印を足す。"""
    opts = (osk.LiftOpts(**st["lift"]), osk.CutOpts(**st["cut"]), osk.PauseOpts(**st["pause"]))
    out = {}
    for name, idxs, conds in groups:
        if not idxs or not conds:
            continue
        made = osk.make_eval_items(idxs, conds, seed=st["seed"], lift=opts[0], cut=opts[1], pause=opts[2])
        for cond, items in made.items():
            for it in items:
                it["info"] = dict(it["info"], **flags[it["idx"]])
            out[(name, cond)] = items
    return out


def limited(idxs: list, limit: int) -> list:
    return idxs[:limit] if limit else idxs


def load_model(args, device: str):
    """重みを読む（eval_llm.load）。重みの名前の照合、最後の重みかどうか、記録（manifest）との照合をして、結果に書く欄を返す。"""
    import torch
    import onestroke as osk
    from eval_llm import load
    from swipe_llm import resolve_encoder
    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        raise Stop(f"重みのファイルがない: {ckpt}")
    ck = torch.load(ckpt, map_location="cpu")
    if args.encoder and not Path(args.encoder).is_file():
        raise Stop(f"--encoder のファイルがない: {args.encoder}")
    enc_path = Path(args.encoder) if args.encoder else resolve_encoder(ck["encoder"])
    if not Path(enc_path).is_file():
        raise Stop(f"読み取り部のファイルがない: {enc_path}")
    cargs = ck.get("args", {})
    if cargs.get("save") == "last" and ck.get("step") != cargs.get("steps"):
        raise Stop(f"最後の重みでない: {ckpt.name} の step は {ck.get('step')}（予定の更新数 {cargs.get('steps')}）。途中で止まった学習の重みは使わない")
    model, tok = load(ckpt, device, Path(args.encoder) if args.encoder else None)
    try:
        osk.check_trainable(model, ck, mode="eval")
    except RuntimeError as e:
        raise Stop(str(e)) from None
    ck_rec, enc_rec = file_rec(ckpt), file_rec(enc_path)
    enc_rec["swapped"] = bool(args.encoder)
    train = None
    man_path = ckpt.with_name(ckpt.stem + "_manifest.json")
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        train = train_record(man, man_path.resolve())
        out_sha = (train["files"].get("out") or {}).get("sha256")
        if out_sha and out_sha != ck_rec["sha256"]:
            raise Stop(f"学習の記録（{man_path.name}）が、この重みのものでない（記録の sha256 {out_sha[:12]}…、重み {ck_rec['sha256'][:12]}…）")
        rec_sha = (train["files"].get("encoder") or {}).get("sha256")
        if not args.encoder and rec_sha != enc_rec["sha256"]:
            raise Stop(f"読み取り部が、学習の記録と違う: 記録（{man_path.name}）の sha256 {str(rec_sha)[:12]}…、読み込んだファイル（{enc_path}）{enc_rec['sha256'][:12]}…。"
                       "わざと差し替えるなら --encoder を書く")
    return model, tok, {"ckpt": ck_rec, "encoder": enc_rec, "train": train, "ckpt_step": int(ck.get("step", -1)), "ckpt_args": cargs}


def cmd_run(args) -> int:
    t0 = time.time()
    st = eval_settings(args, "run")
    out_dir = Path(args.out_dir)
    for p in out_names(out_dir, "eval", args.tag):
        if p.exists() and not args.overwrite:
            raise Stop(f"同じ名前の出力がある: {p}（名前を変えるか、--overwrite を付ける）")
    ref = load_json(args.check_against) if args.check_against else None
    if ref is not None and ("chunk" not in st["conds"] or st["alpha_mode"] != "per_mode"):
        raise Stop("--check_against は、chunk の条件を per_mode の α で測るときに使う")
    for p in args.pilot or []:
        if not Path(p).is_file():
            raise Stop(f"--pilot のファイルがない: {p}")
    from_res = load_json(st["alpha_mode"][5:]) if str(st["alpha_mode"]).startswith("from:") else None

    import torch                                       # ここで初めて torch・transformers を読み込む
    import onestroke as osk
    from encoder import Corpus
    from eval_decode import run as decode_run
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731
    model, tok, rec = load_model(args, device)
    log(f"重み {Path(args.ckpt).name}（sha256 {rec['ckpt']['sha256'][:12]}…）、読み取り部 {Path(rec['encoder']['path']).name}"
        f"（{rec['encoder']['sha256'][:12]}…{'、差し替え' if rec['encoder']['swapped'] else ''}）、device={device}"
        + ("、学習の記録あり" if rec["train"] else "、学習の記録なし（古い重み）"))

    # 2. 軌跡を作る
    flags = osk.overlap_flags(Corpus("test").sents, Corpus("train").sents)
    set_names = list(st["set_idxs"])
    groups = [(name, limited(st["set_idxs"][name], st["limit"]), (st["conds"] + st["conds_ref"]) if k == 0 else st["conds2"]) for k, name in enumerate(set_names)]
    modes_needed = sorted({"chunk" if c == "chunk" else "one" for _, _, conds in groups for c in conds} | ({"one"} if args.pilot else set()))
    per_mode = st["alpha_mode"] == "per_mode"
    if per_mode:
        groups_all = groups + [("alpha", st["alpha_idxs"], modes_needed)]
    else:
        groups_all = groups
    items = build_items(osk, st, groups_all, flags)
    log(f"軌跡を作った: {', '.join(f'{n}/{c} {len(v)}' for (n, c), v in items.items())}")

    def decode(its: list, a: float) -> list:
        return decode_items(decode_run, model, tok, device, its, a, st["beams"])

    # 3. α を決める
    alpha: dict = {"mode": st["alpha_mode"], "n": int(len(st.get("alpha_idxs", []))) if per_mode else 0}
    for mode in modes_needed:
        if per_mode:
            def measure(a, mode=mode):
                rows = [decoded_fields(d, it["gold_r"], it["gold_s"]) for it, d in zip(items[("alpha", mode)], decode(items[("alpha", mode)], a))]
                c = cell(rows)
                log(f"α を決める {mode} {c['n']} 文  α={a}: 読みの一致 {c['read']:.1%}  文字誤り率（文ごとの平均）{c['cer_macro']:.3f}")
                return {"read": c["read"], "cer": c["cer_macro"], "surf": c["surf"], "read3": c["read3"], "surf3": c["surf3"], "n": c["n"]}
            alpha[mode] = choose_alpha(measure, st["alphas"], st["alpha_extend"])
        elif from_res is not None:
            if mode not in from_res.get("alpha", {}):
                raise Stop(f"--alpha_mode from: の結果に、モード {mode} の α がない: {st['alpha_mode'][5:]}")
            alpha[mode] = {"chosen": float(from_res["alpha"][mode]["chosen"]), "from": st["alpha_mode"][5:], "table": {}, "extended": False, "edge": False}
        else:
            alpha[mode] = {"chosen": float(st["alpha_mode"][6:]), "table": {}, "extended": False, "edge": False}
        log(f"→ {mode} の α = {alpha[mode]['chosen']}" + ("（候補の上の端だったので、足して選び直した）" if alpha[mode].get("extended") else "")
            + ("（足した値でも端）" if alpha[mode].get("edge") else ""))
    alpha_of = lambda cond: alpha["chunk" if cond == "chunk" else "one"]["chosen"]   # noqa: E731

    # 4. 測る ＋ 5. 読み取り部だけの値
    rows: list = []
    summary: dict = {}
    for name, idxs, conds in groups:
        summary[name] = {}
        for cond in conds:
            its = items[(name, cond)]
            a = alpha_of(cond)
            part = []
            for it, d in zip(its, decode(its, a)):
                r = base_row(name, it)
                r.update(decoded_fields(d, it["gold_r"], it["gold_s"]))
                r.update({"alpha": float(a), "alpha_kind": "main", "enc": encoder_only(model.encoder, it, device)})
                part.append(r)
            rows += part
            summary[name][cond] = aggregate(part)
            c = summary[name][cond]["all"]
            log(f"{name} {cond:6s} α={a}: 読みの一致 {c['read']:.1%}（{c['read_k']}/{c['n']}） 文の一致 {c['surf']:.1%} 文字誤り率（合計）{c['cer_micro']:.3f}"
                f" ｜読み取り部だけ: 綴りの文字誤り率 {c['enc_cer']:.3f}")

    def extra_rows(kind: str, a: float, name: str, cond: str) -> list:
        """最初の組の条件を、別の α でも測る（--also_alpha・--check_against）。"""
        its = items[(name, cond)]
        part = []
        for it, d in zip(its, decode(its, a)):
            r = base_row(name, it)
            r.update(decoded_fields(d, it["gold_r"], it["gold_s"]))
            r.update({"alpha": float(a), "alpha_kind": kind})
            part.append(r)
        return part

    first = groups[0][0]
    also: dict = {}
    if st["also_alpha"] is not None:
        also = {"alpha": st["also_alpha"], "set": first, "conds": {}}
        for cond in st["conds"]:
            if float(alpha_of(cond)) == st["also_alpha"]:
                also["conds"][cond] = "same"            # 選ばれた α と同じ（測り直さない。主の値が、その α の値）
                continue
            part = extra_rows("also", st["also_alpha"], first, cond)
            rows += part
            also["conds"][cond] = cell(part)
            log(f"{first} {cond:6s} 共通の α={st['also_alpha']}: 読みの一致 {also['conds'][cond]['read']:.1%}")

    # 6. --check_against
    check = None
    if ref is not None:
        a_ref, _ = ref_alpha_label(ref)
        if float(alpha_of("chunk")) == a_ref:
            mine = summary[first]["chunk"]["all"]
        elif st["also_alpha"] == a_ref and isinstance(also.get("conds", {}).get("chunk"), dict):
            mine = also["conds"]["chunk"]
        else:
            part = extra_rows("check", a_ref, first, "chunk")
            rows += part
            mine = cell(part)
        check = check_against(ref, alpha["chunk"]["table"], mine)
        check["ref"] = file_rec(args.check_against)
        for r in check["rows"]:
            log(f"突き合わせ {r['what']}: 読みの一致 自分 {r['mine_read']:.1%}／これまで {r['ref_read']:.1%}（{r['diff_sents']:.0f} 文のずれ）"
                f"  文字誤り率 {r['mine_cer']:.3f}／{r['ref_cer']:.3f}")
        log("突き合わせ: " + ("一致（読みの一致で 2 文までのずれは一致とする）" if check["ok"] else f"食い違い（{'; '.join(check['problems']) or '3 文以上のずれ'}）"))

    # 7. --pilot（試し画面の記録）
    pilot = run_pilot(osk, model, tok, device, args.pilot, alpha["one"]["chosen"], st["beams"], decode_run) if args.pilot else None
    if pilot:
        log(f"試し画面: 確定した線での読みの一致 {pilot['n_read_ok']}/{pilot['n_confirmed']}、初回で確定して読みも合った {pilot['n_first_ok']}/{pilot['n_items']}")

    # 8. 書き出す
    mismatch = bool(check and not check["ok"])
    res = {"schema": EVAL_SCHEMA, "kind": "run", "tag": args.tag, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": [str(a) for a in sys.argv],
           "ckpt": rec["ckpt"], "encoder": rec["encoder"], "ckpt_step": rec["ckpt_step"], "train": rec["train"],
           "plan": st["plan"], "offplan": st["offplan"], "offplan_diffs": st["offplan_diffs"], "mismatch": mismatch,
           "settings": public_settings(st, "run"),
           "sets": {name: {"n": int(len(idxs)), "idxs": [int(i) for i in idxs], "conds": list(conds)} for name, idxs, conds in groups},
           "alpha": alpha, "summary": summary, "also_alpha": also or None, "check_against": check, "pilot": pilot,
           "rows": rows, "versions": runlog.versions(), "device": device, "seconds": round(time.time() - t0, 1)}
    jp, mp = out_names(out_dir, "eval", args.tag, mismatch)
    runlog.write_json(jp, res, overwrite=bool(args.overwrite or mismatch))
    mp.write_text(run_md(res), encoding="utf-8")
    access_log(out_dir, "run", args.tag, ",".join(f"{n}({len(i)})" for n, i, _ in groups), ",".join(st["conds"] + st["conds_ref"]),
               rec["ckpt"]["sha256"][:12], rec["encoder"]["sha256"][:12], "MISMATCH" if mismatch else "ok")
    log(f"書き出し: {jp}, {mp.name}")
    if mismatch:
        note(f"--check_against が食い違った（読みの一致で 3 文以上のずれ、または文の数の違い）。結果は {jp.name} に書いた。原因を調べてから、もう一度測る")
        return 2
    return 0


def run_pilot(osk, model, tok, device, paths, a, beams, decode_run) -> dict:
    """試し画面（一筆の試し入力）の記録を、確定した線で復号する。割合では比べず、数だけを出す。1 本が 1,024 フレームを超えても外さない。"""
    import jaconv
    from collections import Counter
    from encoder import Corpus
    from feats import featurize
    its = osk.load_pilot([Path(p) for p in paths])
    train = Corpus("train").sents
    surf_set, read_set = {s["surface"] for s in train}, {osk.sentence_reading(s) for s in train}
    rows, reasons = [], Counter()
    for it in its:
        for r in it["retries"]:
            reasons[str(r["reason"])] += 1
        gold_r = jaconv.hira2kata(it["reading"])
        row = {"id": it["id"], "band": it["band"], "session_id": it.get("session_id"), "confirmed": bool(it["strokes"]), "first_try": bool(it["first_try"]),
               "n_attempts": int(it["n_attempts"]), "n_retries": int(len(it["retries"])), "n_pending": int(it["n_pending"]),
               "gold_r": gold_r, "gold_s": it["surface"], "surface_in_train": bool(it["surface"] in surf_set), "reading_in_train": bool(it["reading"] in read_set)}
        if it["strokes"]:
            feats = [featurize(s) for s in it["strokes"]]
            frames = [int(len(f)) for f in feats]
            ctx_over = bool(osk.context_len(frames, osk.MAX_NEW, osk.N_PROMPT) > osk.MAX_CTX)
            dec = None if ctx_over else decode_run(model, tok, device, [(feats, gold_r, it["surface"])], a, beams)[0]
            row.update({"frames": frames, "over_cap": bool(max(frames) > osk.OS_MAX_FRAMES), "ctx_over": ctx_over, "alpha": float(a)})
            row.update(decoded_fields(dec, gold_r, it["surface"]))
        rows.append(row)
    conf = [r for r in rows if r["confirmed"]]
    return {"files": [str(p) for p in paths], "alpha": float(a), "n_items": int(len(rows)), "n_confirmed": int(len(conf)),
            "n_read_ok": int(sum(r["read"] for r in conf)), "n_surf_ok": int(sum(r["surf"] for r in conf)),
            "n_first_ok": int(sum(r["first_try"] and r["read"] for r in conf)),
            "retry_reasons": dict(sorted(reasons.items())),
            "n_surface_in_train": int(sum(r["surface_in_train"] for r in rows)), "n_reading_in_train": int(sum(r["reading_in_train"] for r in rows)),
            "cut_stats": osk.pilot_cut_stats(its), "pause_stats": osk.pilot_pause_stats(its), "rows": rows,
            "note": "確定していない文・初回でない文は、「初回で確定して読みも合った数」では失敗に数える（分母は出題した文の数）"}


def cmd_enc(args) -> int:
    t0 = time.time()
    st = eval_settings(args, "enc")
    out_dir = Path(args.out_dir)
    for p in out_names(out_dir, "enceval", args.tag):
        if p.exists() and not args.overwrite:
            raise Stop(f"同じ名前の出力がある: {p}（名前を変えるか、--overwrite を付ける）")
    paths: list = []
    for p in names(args.encoders):
        rp = Path(p).resolve()
        if not rp.is_file():
            raise Stop(f"--encoders のファイルがない: {p}")
        if rp not in paths:                             # 同じ場所が 2 回出たら、1 回だけ測る
            paths.append(rp)
    if not paths:
        raise Stop("--encoders が空")

    import torch
    import onestroke as osk
    from encoder import Corpus, load_encoder
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731
    flags = osk.overlap_flags(Corpus("test").sents, Corpus("train").sents)
    groups = [(name, limited(idxs, st["limit"]), st["conds"]) for name, idxs in st["set_idxs"].items()]
    items = build_items(osk, st, groups, flags)
    encoders = []
    for p in paths:
        enc = load_encoder(p).to(device)
        sha = runlog.sha256_file(p)
        rows, summary = [], {}
        for name, _, conds in groups:
            summary[name] = {}
            for cond in conds:
                part = []
                for it in items[(name, cond)]:
                    r = base_row(name, it)
                    r["enc"] = encoder_only(enc, it, device)
                    part.append(r)
                rows += part
                summary[name][cond] = aggregate(part)
                c = summary[name][cond]["all"]
                log(f"{p.name}（{sha[:12]}…） {name} {cond:6s}: 綴りの文字誤り率 {c['enc_cer']:.4f}（つないだ値 {c['enc_cer_joined']:.4f}）"
                    f" 全部のなぞりが合った {c['enc_all_exact']:.1%}  CTC の点数（中央値）{c['enc_ctc_median']:.2f}  {c['n']} 文")
        encoders.append({"path": str(p), "name": p.stem, "sha256": sha, "summary": summary, "rows": rows})
        del enc
    res = {"schema": ENC_SCHEMA, "kind": "enc", "tag": args.tag, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": [str(a) for a in sys.argv],
           "plan": st["plan"], "offplan": st["offplan"], "offplan_diffs": st["offplan_diffs"], "settings": public_settings(st, "enc"),
           "sets": {name: {"n": int(len(idxs)), "idxs": [int(i) for i in idxs], "conds": list(conds)} for name, idxs, conds in groups},
           "encoders": encoders, "versions": runlog.versions(), "device": device, "seconds": round(time.time() - t0, 1)}
    jp, mp = out_names(out_dir, "enceval", args.tag)
    runlog.write_json(jp, res, overwrite=bool(args.overwrite))
    mp.write_text(enc_md(res), encoding="utf-8")
    access_log(out_dir, "enc", args.tag, ",".join(f"{n}({len(i)})" for n, i, _ in groups), ",".join(st["conds"]), ",".join(e["sha256"][:12] for e in encoders))
    log(f"書き出し: {jp}, {mp.name}")
    return 0


# ---------------------------------------------------------------- 表（.md）

def pct(v, digits: int = 1) -> str:
    return "—" if v is None else f"{100 * v:.{digits}f}%"


def num(v, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def ci_text(ci) -> str:
    return "" if not ci or ci[0] is None else f"［{100 * ci[0]:.1f}, {100 * ci[1]:.1f}］"


def read_text(c: dict) -> str:
    if not c.get("n") or "read" not in c:
        return "—"
    return f"{pct(c['read'])}（{c['read_k']}/{c['n']}）{ci_text(c['read_ci'])}" + ("（参考）" if c["ref"] else "")


def table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def run_md(res: dict) -> str:
    s = res["settings"]
    md = [f"# 一筆入力の実験 1：評価（{res['tag']}）" + ("　**--check_against が食い違った結果（_MISMATCH）**" if res.get("mismatch") else ""), "",
          f"- 一体型の重み: `{res['ckpt']['path']}`（sha256 {res['ckpt']['sha256'][:12]}…、step {res['ckpt_step']}）",
          f"- 読み取り部: `{res['encoder']['path']}`（sha256 {res['encoder']['sha256'][:12]}…{'、差し替え' if res['encoder']['swapped'] else ''}）",
          "- 学習の記録: " + (f"あり（更新数 {res['train']['step']}/{res['train']['steps']}、形の割合 {res['train']['args'].get('forms')!r}）" if res["train"] else "なし（古い重み）"),
          "- plan: " + (f"`{res['plan']['path']}`（sha256 {res['plan']['sha256'][:12]}…）" if res["plan"] else "なし（測る文には触っていない）")
          + ("　**plan と違う設定（--offplan）: " + "、".join(res["offplan_diffs"]) + "**" if res["offplan"] else ""),
          f"- 軌跡の種 {s['seed']}、ビーム幅 {s['beams']}、装置 {res['device']}、{res['seconds']:.0f} 秒", ""]
    al = res["alpha"]
    md += ["## α（CTC の重み）", ""]
    if al["mode"] == "per_mode":
        md.append(f"モデルごと・モードごとに、alpha の {al['n']} 文で決めた。lift1・lift2・参考の条件・試し画面には one の α を使う。")
        md.append("")
        for mode in ("chunk", "one"):
            if mode not in al:
                continue
            t = al[mode]
            md += table(["α（" + mode + "）"] + [str(a) for a in t["candidates"]],
                        [["読みの一致"] + [pct(t["table"][akey(a)]["read"]) for a in t["candidates"]],
                         ["文字誤り率（文ごとの平均）"] + [num(t["table"][akey(a)]["cer"]) for a in t["candidates"]]])
            md.append(f"→ **{mode} の α = {t['chosen']}**" + ("（候補の上の端が選ばれたので、1.5・2.0 を足して選び直した）" if t["extended"] else "")
                      + ("　**足した値でも端**" if t["edge"] else ""))
            md.append("")
    else:
        md += [f"α の決め方: {al['mode']}（" + "、".join(f"{m} {al[m]['chosen']}" for m in ("chunk", "one") if m in al) + "）", ""]

    for name, info in res["sets"].items():
        md += [f"## 組 {name}（{info['n']} 文）", ""]
        body = []
        for cond in info["conds"]:
            c = res["summary"][name][cond]["all"]
            a = next((r["alpha"] for r in res["rows"] if r["set"] == name and r["cond"] == cond and r["alpha_kind"] == "main"), None)
            body.append([cond, a, c["n"], read_text(c), pct(c.get("surf")), pct(c.get("surf_nfc")), num(c.get("cer_micro")), num(c.get("cer_macro")),
                         f"{pct(c.get('read3'))}／{pct(c.get('surf3'))}", c.get("runaway", "—"),
                         num(c.get("enc_cer"), 4), num(c.get("enc_cer_joined"), 4), pct(c.get("enc_all_exact")), num(c.get("enc_ctc_median"), 2)])
        md += table(["条件", "α", "文の数", "読みの一致（95% 区間）", "文の一致", "文の一致（NFC）", "文字誤り率（合計）", "同（文ごとの平均）", "上位 3 件（読み／文）", "暴走",
                     "読み取り部だけ：綴りの文字誤り率", "同（つないだ値）", "全部のなぞりが合った", "CTC の点数（中央値）"], body)
        md.append("")
        md += ["読みの一致を分けた値（合った数／文の数と 95% 区間。20 文より少ないますは「参考」）", ""]
        body = []
        for split, _ in SPLITTERS:
            keys = sorted({k for cond in info["conds"] for k in res["summary"][name][cond]["by"][split]},
                          key=lambda k: (CELL_ORDER.index(k) if k in CELL_ORDER else 99, k))
            for k in keys:
                body.append([SPLIT_LABELS[split], k] + [read_text(res["summary"][name][cond]["by"][split].get(k, {"n": 0})) for cond in info["conds"]])
        md += table(["分け方", "ます"] + list(info["conds"]), body)
        md.append("")
    if res.get("also_alpha"):
        al2 = res["also_alpha"]
        md += [f"## 共通の α = {al2['alpha']} での値（組 {al2['set']}）", ""]
        body = []
        for cond, c in al2["conds"].items():
            if c == "same":
                c = res["summary"][al2["set"]][cond]["all"]
                body.append([cond, read_text(c) + "（選ばれた α と同じ）", pct(c["surf"]), num(c["cer_micro"])])
            else:
                body.append([cond, read_text(c), pct(c["surf"]), num(c["cer_micro"])])
        md += table(["条件", "読みの一致（95% 区間）", "文の一致", "文字誤り率（合計）"], body)
        md.append("")
    if res.get("check_against"):
        ck = res["check_against"]
        md += [f"## これまでの結果（eval_decode.py）との突き合わせ：{'一致' if ck['ok'] else '**食い違い**'}", "",
               f"突き合わせた α は {ck['alpha']}（JSON の alpha）。読みの一致で {ck['tolerance']} 文までのずれは一致とする。いちばん大きいずれ {ck['max_diff_sents']:.0f} 文。"
               + (" 問題: " + "; ".join(ck["problems"]) if ck["problems"] else ""), ""]
        md += table(["何を", "読みの一致（自分）", "同（これまで）", "ずれ（文）", "文字誤り率（自分）", "同（これまで）"],
                    [[r["what"], pct(r["mine_read"]), pct(r["ref_read"]), f"{r['diff_sents']:.0f}", num(r["mine_cer"]), num(r["ref_cer"])] for r in ck["rows"]])
        md.append("")
    if res.get("pilot"):
        p = res["pilot"]
        md += ["## 試し画面（一筆の試し入力）の記録", "",
               f"- 出題した文 {p['n_items']}、確定した線のある文 {p['n_confirmed']}。確定した線での読みの一致 {p['n_read_ok']}/{p['n_confirmed']}（文の一致 {p['n_surf_ok']}/{p['n_confirmed']}）",
               f"- 初回で確定して、読みも合った数 {p['n_first_ok']}/{p['n_items']}（確定していない文・初回でない文は失敗）",
               "- やり直しの理由: " + ("、".join(f"{k} {v}" for k, v in p["retry_reasons"].items()) or "なし"),
               f"- お題の文が学習用の文と重なる数: 表記 {p['n_surface_in_train']}、読み {p['n_reading_in_train']}",
               f"- 途中で離れた線（cut）{len(p['cut_stats'])} 本、止まりのあった確定した線 {sum(1 for x in p['pause_stats'] if x['n_pauses'])}/{len(p['pause_stats'])} 本"
               f"（止まり {sum(x['n_pauses'] for x in p['pause_stats'])} か所、うち重なる文字のキーの近く {sum(x['n_near_double'] for x in p['pause_stats'])}）", ""]
        if p["cut_stats"]:
            md += table(["文", "終点に最も近いキー", "距離（キー幅）", "終点の速さ ÷ 中央値", "道のり ÷ 綴りの折れ線"],
                        [[x["id"], x["end_key"], num(x["end_dist"], 2), num(x["speed_ratio"], 2), num(x["path_ratio"], 2)] for x in p["cut_stats"]])
            md.append("")
    md += ["文ごとの記録は、同じ名前の .json の rows にある（なぞりの座標は書いていない）。", ""]
    return "\n".join(md)


def enc_md(res: dict) -> str:
    md = [f"# 一筆入力の実験 1：読み取り部だけの評価（{res['tag']}）", "",
          "LLM を使わない。1 文のなぞりだけを 1 つのバッチにして読み取り部に入れ、greedy の綴りを目標の綴りと比べる。",
          f"軌跡の種 {res['settings']['seed']}、装置 {res['device']}、{res['seconds']:.0f} 秒。"
          + ("　**plan と違う設定: " + "、".join(res["offplan_diffs"]) + "**" if res["offplan"] else ""), ""]
    for name, info in res["sets"].items():
        md += [f"## 組 {name}（{info['n']} 文）", ""]
        body = []
        for e in res["encoders"]:
            for cond in info["conds"]:
                c = e["summary"][name][cond]["all"]
                long = e["summary"][name][cond]["by"]["max_stroke"].get(">256", {})
                body.append([e["name"], e["sha256"][:12], cond, c["n"], num(c["enc_cer"], 4), num(c["enc_cer_joined"], 4), pct(c["enc_all_exact"]),
                             num(c["enc_ctc_median"], 2), f"{num(long.get('enc_cer'), 4)}（{long.get('n', 0)} 文）"])
        md += table(["読み取り部", "sha256", "条件", "文の数", "綴りの文字誤り率（合計）", "同（つないだ値）", "全部のなぞりが合った", "CTC の点数（中央値）",
                     "最長の 1 本が 256 超の文だけの文字誤り率"], body)
        md.append("")
    return "\n".join(md)


# ---------------------------------------------------------------- compare（対応のある比較）

def result_rows(res: dict, set_name: str, cond: str, alpha=None) -> dict | None:
    """評価の結果から、(組, 条件) の文ごとの記録を 文の番号 → 記録 で返す。alpha が None なら、そのモデル用に決めた α の値。
    alpha を指定したら、その α で測った値（主の値がその α なら主の値）。なければ None。"""
    main = {r["idx"]: r for r in res["rows"] if r["set"] == set_name and r["cond"] == cond and r["alpha_kind"] == "main"}
    if alpha is None or not main:
        return main or None
    if all(float(r["alpha"]) == float(alpha) for r in main.values()):
        return main
    other = {r["idx"]: r for r in res["rows"] if r["set"] == set_name and r["cond"] == cond and r["alpha_kind"] != "main" and float(r["alpha"]) == float(alpha)}
    return other or None


def paired(base: dict, new: dict, allow_diff_traj: bool = False, keep=None, what: str = "") -> dict:
    """対応のある比較。base・new は 文の番号 → 文ごとの記録。両方にある文だけで比べる。keep（記録 → 真偽）で文を絞れる。

    先に、軌跡の指紋が同じことを確かめる（違えば Stop。allow_diff_traj なら、違う文の数を書いて進む）。
    読みの一致：McNemar の正確検定（only_new＝新だけ正解、only_base＝基準だけ正解）、差（新 − 基準）と 95% 区間。
    文字誤り率（合計）：差と、文を単位にしたブートストラップの区間。文字誤り率が下がった文／上がった文の符号検定。
    """
    common = sorted(set(base) & set(new))
    n_only_base, n_only_new = len(set(base) - set(new)), len(set(new) - set(base))
    if keep is not None:
        common = [i for i in common if keep(base[i])]
    diff_fp = [i for i in common if base[i]["fp"] != new[i]["fp"]]
    if diff_fp and not allow_diff_traj:
        raise Stop(f"軌跡の指紋が違う文が {len(diff_fp)} 文ある（{what}。文 {diff_fp[:5]}…）。同じ軌跡を測った結果どうしで比べる"
                   "（軌跡の種を変えた比較だけは --allow_diff_traj）")
    n = len(common)
    out: dict = {"n": int(n), "n_only_base": int(n_only_base), "n_only_new": int(n_only_new), "diff_traj": int(len(diff_fp))}
    if not n:
        return out
    a, b = [bool(base[i]["read"]) for i in common], [bool(new[i]["read"]) for i in common]
    mc = light().mcnemar(a, b)
    ci = diff_ci(mc["only_new"], mc["only_base"], n)
    eb, en, g = [base[i]["edit"] for i in common], [new[i]["edit"] for i in common], [base[i]["n_gold"] for i in common]
    lo, hi = boot_cer_diff(eb, en, g)
    lower = sum(new[i]["cer"] < base[i]["cer"] for i in common)
    higher = sum(new[i]["cer"] > base[i]["cer"] for i in common)
    sa, sb = [bool(base[i]["surf"]) for i in common], [bool(new[i]["surf"]) for i in common]
    ms = light().mcnemar(sa, sb)
    out.update({"read_base": sum(a) / n, "read_new": sum(b) / n, "only_new": int(mc["only_new"]), "only_base": int(mc["only_base"]), "p": float(mc["p"]),
                "diff": ci["diff"], "diff_lo": ci["lo"], "diff_hi": ci["hi"],
                "surf_only_new": int(ms["only_new"]), "surf_only_base": int(ms["only_base"]), "surf_p": float(ms["p"]),
                "cer_base": sum(eb) / max(sum(g), 1), "cer_new": sum(en) / max(sum(g), 1), "cer_diff": (sum(en) - sum(eb)) / max(sum(g), 1),
                "cer_diff_lo": lo, "cer_diff_hi": hi, "cer_lower": int(lower), "cer_higher": int(higher), "cer_sign_p": sign_test(lower, higher)})
    return out


def merged_rows(res: dict, sets: list, cond: str, alpha=None) -> dict | None:
    out: dict = {}
    for s in sets:
        part = result_rows(res, s, cond, alpha)
        if part is None:
            return None
        out.update(part)
    return out or None


def variants(base: dict, new: dict, allow_diff_traj: bool, what: str, extra: dict | None = None) -> dict:
    """同じ比較を、文の範囲を変えて並べる：all（全部の文）、kana6_24（6〜24 かなの文）、no_near_train（学習用の文と近い文を除く）。"""
    out = {"all": paired(base, new, allow_diff_traj, None, what),
           "kana6_24": paired(base, new, allow_diff_traj, lambda r: r["info"]["kana6_24"], what),
           "no_near_train": paired(base, new, allow_diff_traj, lambda r: not r["info"].get("near_train"), what)}
    for k, fn in (extra or {}).items():
        out[k] = paired(base, new, allow_diff_traj, fn, what)
    return out


def enc_sentence_cer(rows: list) -> dict:
    return {r["idx"]: r for r in rows}


def h3_compare(enc_res: dict, old_sha: str, new_sha: str, set_name: str, cond: str) -> dict:
    """H3：新しい読み取り部 対 今の読み取り部。文ごとの綴りの文字誤り率（読み取り部だけ）の符号検定。"""
    eo, en = enc_entry(enc_res, old_sha, "今の読み取り部（enc_en_mix_rw）"), enc_entry(enc_res, new_sha, "選ばれた新しい読み取り部")
    ro, rn = enc_sentence_cer(enc_rows(eo, set_name, cond)), enc_sentence_cer(enc_rows(en, set_name, cond))
    if not ro or not rn:
        raise Stop(f"読み取り部だけの評価の結果に、{set_name} の {cond} の値がない（H3）")

    def one(keep=None):
        common = sorted(set(ro) & set(rn))
        if keep is not None:
            common = [i for i in common if keep(ro[i])]
        bad = [i for i in common if ro[i]["fp"] != rn[i]["fp"]]
        if bad:
            raise Stop(f"H3: 軌跡の指紋が違う文が {len(bad)} 文ある")
        co = [ro[i]["enc"]["edit"] / max(ro[i]["enc"]["n_keys"], 1) for i in common]
        cn = [rn[i]["enc"]["edit"] / max(rn[i]["enc"]["n_keys"], 1) for i in common]
        lower, higher = sum(x < y for x, y in zip(cn, co)), sum(x > y for x, y in zip(cn, co))
        return {"n": int(len(common)), "cer_base": enc_cer_of([ro[i] for i in common]), "cer_new": enc_cer_of([rn[i] for i in common]),
                "cer_lower": int(lower), "cer_higher": int(higher), "p": sign_test(lower, higher)}
    return {"all": one(), "kana6_24": one(lambda r: r["info"]["kana6_24"]), "no_near_train": one(lambda r: not r["info"].get("near_train"))}


def check_new_encoder_records(choice: dict, plan: dict) -> list:
    """選んだ記録（os1_enc_choice.json）と、その横にある新しい読み取り部の学習の記録・P01 の追加学習の記録（・代わりの手段の記録）を、plan と照合する。"""
    eb: list = check_plan_sha(choice, plan, "選んだ記録（os1_enc_choice）")
    before = choice["before"]
    mpath = Path(before["path"]).with_name(Path(before["path"]).stem + "_manifest.json")
    if not mpath.is_file():
        eb.append(f"新しい読み取り部の学習の記録がない: {mpath}")
    else:
        man = load_json(mpath)
        eb += check_enc_manifest(man, plan, "新しい読み取り部")
        _need(eb, "新しい読み取り部", "学習の記録の重みの sha256", (man.get("files", {}).get("out") or {}).get("sha256"), before["sha256"])
    if not plan["mini"]:                                # 小さい形では、P01 の追加学習は回さない（照合を飛ばす）
        after = choice["after"]
        fpath = Path(after["path"]).with_name(Path(after["path"]).stem + "_finetune.json")
        if not fpath.is_file():
            eb.append(f"P01 の追加学習の記録がない: {fpath}")
        else:
            eb += check_rw_finetune(load_json(fpath), plan, "P01 の追加学習", before["sha256"])
    if choice.get("chosen") == "fallback":
        fb = choice["fallback"]
        rpath = Path(fb["path"]).with_name(Path(fb["path"]).stem + "_manifest.json")
        if not rpath.is_file():
            eb.append(f"代わりの手段の学習の記録がない: {rpath}")
        else:
            eb += check_rwl_manifest(load_json(rpath), plan, "代わりの手段", before["sha256"])
    return eb


def common_alpha_cmp(rb: dict, rn: dict, sets: list, cond: str, allow_diff_traj: bool, what: str, keep=None) -> dict | None:
    """共通の α（--also_alpha）での比較（rb が基準、rn が新）。両方の結果に、その α の値がある組だけで比べる（使った組を sets に書く）。なければ None。
    --also_alpha が測るのは最初の組だけ。ほかの組は、両方のモデルの α がたまたま共通の α と同じときだけ入る。"""
    a = next((r["also_alpha"]["alpha"] for r in (rb, rn) if r.get("also_alpha")), None)
    if a is None:
        return None
    base, new, used = {}, {}, []
    for s in sets:
        b2, n2 = result_rows(rb, s, cond, a), result_rows(rn, s, cond, a)
        if b2 and n2:
            base.update(b2)
            new.update(n2)
            used.append(s)
    if not used:
        return None
    return dict(paired(base, new, allow_diff_traj, keep, f"{what} 共通の α"), alpha=a, sets=used)


def cmd_compare(args) -> int:
    t0 = time.time()
    plan = load_plan(args.plan)
    out_dir = Path(args.out_dir)
    jp, mp = out_names(out_dir, "compare", args.out)
    for p in (jp, mp):
        if p.exists() and not args.overwrite:
            raise Stop(f"同じ名前の出力がある: {p}（名前を変えるか、--overwrite を付ける）")
    runs: dict = {}
    for part in names(args.runs):
        name, sep, path = part.partition("=")
        if not sep or not name or name in runs:
            raise Stop(f"--runs は「名前=結果の json」を「,」でつなぐ（名前は重ならないように）: {part!r}")
        if "_MISMATCH" in Path(path).name:
            raise Stop(f"--check_against が食い違った結果（_MISMATCH）は、比較に渡せない: {path}")
        res = load_json(path)
        if res.get("schema") != EVAL_SCHEMA:
            raise Stop(f"評価の結果（os1_eval_*.json）でない: {path}")
        if res.get("mismatch"):
            raise Stop(f"--check_against が食い違った結果（_MISMATCH）は、比較に渡せない: {path}")
        res["_path"] = str(Path(path).resolve())
        runs[name] = res
    if len(runs) < 2:
        raise Stop("--runs には、結果を 2 つ以上渡す")
    choice = load_json(args.enc_choice) if args.enc_choice else None
    if choice is not None and (choice.get("schema") != CHOICE_SCHEMA or not all(isinstance(choice.get(k), dict) for k in ("before", "after"))
                               or (choice.get("chosen") == "fallback" and not isinstance(choice.get("fallback"), dict))):
        raise Stop(f"選んだ記録（os1_enc_choice）の形式が違う: {args.enc_choice}（guard rw が作ったものを渡す）")
    enc_res = load_json(args.enc_runs) if args.enc_runs else None
    new_sha, old_sha = choice_sha(choice), plan["inputs"]["enc_rw"]["sha256"]

    # 設定の照合（比べる前に）
    bad: list = []                                      # (関わる名前の集合（None なら全部）, 説明)
    for name, res in runs.items():
        if name in plan["roles"]:
            bad += [({name}, b) for b in check_result_role(res, plan, name, new_sha)]
        elif not res.get("offplan"):
            bad += [({name}, b) for b in check_eval_settings(res, plan, name)]
    new_roles = [n for n in runs if n in plan["roles"] and plan["roles"][n]["encoder"] == "new"]
    if new_roles:
        shas = {n: runs[n]["encoder"]["sha256"] for n in new_roles}
        if len(set(shas.values())) > 1:
            bad.append((set(new_roles), "新しい読み取り部を使う条件（B0・Bboth・ctlnew）の読み取り部の sha256 が、そろっていない: "
                        + "、".join(f"{n} {s[:12]}…" for n, s in shas.items())))
        if new_sha is None:
            bad.append((set(new_roles), "新しい読み取り部を使う条件があるのに、選んだ記録（--enc_choice）がない（選ばれた読み取り部と照合できない）"))
    for cmp_ in plan["comparisons"]:
        if cmp_.get("may_differ") and cmp_["new"] in runs and cmp_["base"] in runs:
            ta, tb = (runs[cmp_["new"]].get("train") or {}).get("args"), (runs[cmp_["base"]].get("train") or {}).get("args")
            if ta is not None and tb is not None:
                diff = sorted(k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k) and k not in cmp_["may_differ"])
                if diff:
                    bad.append(({cmp_["new"], cmp_["base"]}, f"{cmp_['id']}（{cmp_['new']} 対 {cmp_['base']}）: 学習の引数が、違ってよいもの"
                                f"（{', '.join(cmp_['may_differ'])}）のほかにも違う: " + "、".join(f"{k}（{ta.get(k)!r}／{tb.get(k)!r}）" for k in diff)))
    if enc_res is not None:
        if enc_res.get("schema") != ENC_SCHEMA:
            raise Stop(f"読み取り部だけの評価の結果（os1_enceval_*.json）でない: {args.enc_runs}")
        eb = [] if not enc_res.get("offplan") else [f"enc_runs: plan と違う設定で測った結果: {enc_res.get('offplan_diffs')}"]
        eb += check_eval_settings(enc_res, plan, "enc_runs", kind="enc") if not enc_res.get("offplan") else []
        eb += check_plan_sha(enc_res, plan, "enc_runs")
        if choice is None:
            eb.append("enc_runs: 選んだ記録（--enc_choice）がない（新しい読み取り部の記録と照合できない）")
        bad += [({"enc_new", "enc_old"}, b) for b in eb]
    if choice is not None and (enc_res is not None or new_roles):
        # 新しい読み取り部の学習の記録（K・学習率・ja_mix・--init）と P01 の追加学習の記録。--enc_runs がなくても、新しい読み取り部を使う役があれば照合する
        bad += [(set(new_roles) | {"enc_new", "enc_old"}, b) for b in check_new_encoder_records(choice, plan)]
    if bad:
        note("設定が食い違っている:")
        for _, b in bad:
            note(f"  - {b}")
        if not args.allow_mismatch:
            note("比べる前に止まる。わざと比べるなら --allow_mismatch（関わる比較に「設定が違う」の印が付き、「事後」の扱いになる）")
            return 2
    bad_names = set().union(*[s for s, _ in bad]) if bad else set()
    offplan_names = {n for n, r in runs.items() if r.get("offplan")}

    def flags_of(a: str, b: str, planned: bool, n_diff_traj: int = 0) -> dict:
        """扱いの印。「主な比較」は、plan の表にあり、設定が plan と合い、同じ軌跡どうしで比べたときだけ（--allow_diff_traj で進めた、軌跡が違う比較は「事後」）。"""
        mism = bool({a, b} & bad_names)
        off = bool({a, b} & offplan_names)
        main_ok = bool(planned and not mism and not off and not n_diff_traj)
        return {"planned": main_ok, "mismatch": mism, "offplan": off, "diff_traj_allowed": bool(args.allow_diff_traj), "diff_traj": int(n_diff_traj or 0),
                "status": "主な比較" if main_ok else "事後"}

    scope = plan["scope"]
    other_scope = "kana6_24" if scope == "all" else "all"
    scope_keep = (lambda r: r["info"]["kana6_24"]) if scope == "kana6_24" else None
    margin = plan["margin"]
    main: list = []
    for cmp_ in plan["comparisons"]:
        entry = {k: cmp_[k] for k in ("id", "new", "base", "cond", "sets", "metric", "test", "holm", "what")}
        if cmp_.get("source") == "enc_runs":
            if enc_res is None or new_sha is None:
                entry["missing"] = "読み取り部だけの評価の結果（--enc_runs）か、選んだ記録（--enc_choice）がない"
            else:
                entry["by_scope"] = h3_compare(enc_res, old_sha, new_sha, cmp_["sets"][0], cmp_["cond"])
                entry.update(flags_of("enc_new", "enc_old", True))
                entry["p"] = entry["by_scope"][scope]["p"]
            main.append(entry)
            continue
        if cmp_["new"] not in runs or cmp_["base"] not in runs:
            entry["missing"] = "結果がない（" + "、".join(n for n in (cmp_["new"], cmp_["base"]) if n not in runs) + "）"
            main.append(entry)
            continue
        base, new = merged_rows(runs[cmp_["base"]], cmp_["sets"], cmp_["cond"]), merged_rows(runs[cmp_["new"]], cmp_["sets"], cmp_["cond"])
        if base is None or new is None:
            entry["missing"] = f"結果に、{'+'.join(cmp_['sets'])} の {cmp_['cond']} の値がない"
            main.append(entry)
            continue
        what = f"{cmp_['id']} {cmp_['new']} 対 {cmp_['base']}"
        entry["by_scope"] = variants(base, new, args.allow_diff_traj, what)
        entry.update(flags_of(cmp_["new"], cmp_["base"], True, entry["by_scope"]["all"].get("diff_traj", 0)))
        entry["p"] = entry["by_scope"][scope].get("p")
        # 共通の α（--also_alpha）での値（参考。判定にも Holm の補正にも使わない）。文の範囲は plan の scope。H4（m1＋m2）では、値のある組だけ（ふつうは最初の組）
        ca = common_alpha_cmp(runs[cmp_["base"]], runs[cmp_["new"]], cmp_["sets"], cmp_["cond"], args.allow_diff_traj, what, scope_keep)
        if ca is not None:
            entry["common_alpha"] = dict(ca, scope=scope)
        if cmp_["test"] == "margin":                    # H4：前もって決めた幅との比較。m1 と m2 を分けた値も必ず並べる
            v = entry["by_scope"][scope]
            entry["verdict"] = h4_verdict(v.get("diff_lo"), v.get("diff_hi"), margin["read"])
            entry["also_below_zero"] = bool(entry["verdict"] == "落ちていない" and v.get("diff_hi") is not None and v["diff_hi"] < 0)
            lo, hi = v.get("cer_diff_lo"), v.get("cer_diff_hi")
            entry["verdict_cer"] = "区間なし" if lo is None else "落ちていない" if hi < margin["cer"] else "落ちた" if lo > 0 else "どちらとも言えない"
            entry["by_set"] = {}
            for s in cmp_["sets"]:
                bs, ns = result_rows(runs[cmp_["base"]], s, cmp_["cond"]), result_rows(runs[cmp_["new"]], s, cmp_["cond"])
                if bs and ns:
                    entry["by_set"][s] = variants(bs, ns, args.allow_diff_traj, f"{what} {s}")
                    vs = entry["by_set"][s][scope]
                    entry["by_set"][s]["verdict"] = h4_verdict(vs.get("diff_lo"), vs.get("diff_hi"), margin["read"])
        main.append(entry)
    holm_in = {e["id"]: e["p"] for e in main if e.get("holm") and e.get("p") is not None}
    holm_all = [c["id"] for c in plan["comparisons"] if c.get("holm")]
    adj = holm(holm_in)
    for e in main:
        if e["id"] in adj:
            e["p_holm"], e["holm_complete"] = adj[e["id"]], bool(len(holm_in) == len(holm_all))

    # モデルどうし（同じ組・同じ条件）。向き：plan の表にある組は、plan の向き（new が新、base が基準）。ほかは、役の並びで前が基準・後が新。
    # 「主な比較」の印は、向き・条件・組の 3 つが plan の表の行と合うときだけ付ける（plan の表にない条件・組は「事後」）
    plan_rows = [c for c in plan["comparisons"] if c.get("source") != "enc_runs"]
    plan_dir: dict = {}
    for c in plan_rows:
        plan_dir.setdefault(frozenset((c["new"], c["base"])), (c["new"], c["base"]))
    order = [n for n in ROLE_ORDER if n in runs] + [n for n in runs if n not in ROLE_ORDER]
    models: list = []
    for i, first in enumerate(order):
        for second in order[i + 1:]:
            nname, bname = plan_dir.get(frozenset((first, second)), (second, first))
            for s in [x for x in runs[bname]["sets"] if x in runs[nname]["sets"]]:
                for cond in [c for c in runs[bname]["sets"][s]["conds"] if c in runs[nname]["sets"][s]["conds"]]:
                    base, new = result_rows(runs[bname], s, cond), result_rows(runs[nname], s, cond)
                    if not base or not new:
                        continue
                    ids = [c["id"] for c in plan_rows if (c["new"], c["base"], c["cond"]) == (nname, bname, cond) and s in c["sets"]]
                    what = f"{nname} 対 {bname} {s} {cond}"
                    e = {"new": nname, "base": bname, "set": s, "cond": cond, "plan_ids": ids, "by_scope": variants(base, new, args.allow_diff_traj, what)}
                    e.update(flags_of(nname, bname, bool(ids), e["by_scope"]["all"].get("diff_traj", 0)))
                    ca = common_alpha_cmp(runs[bname], runs[nname], [s], cond, args.allow_diff_traj, what)      # 共通の α での値（両方にあるときだけ）
                    if ca is not None:
                        e["common_alpha"] = ca
                    models.append(e)

    # 条件どうし（同じモデル）
    conds_out: list = []
    for name in order:
        res = runs[name]
        for s in res["sets"]:
            for new_c, base_c in [tuple(p) for p in plan.get("cond_pairs", COND_PAIRS)]:
                base, new = result_rows(res, s, base_c), result_rows(res, s, new_c)
                if not base or not new:
                    continue
                extra = {"no_romaji_mismatch": lambda r: not r["info"]["romaji_mismatch"]} if (new_c, base_c) == ("one", "chunk") else None
                if new_c in ("lift1", "lift2", "lift1r", "cut1"):
                    extra = {"max_stroke<=256": lambda r, new=new: new[r["idx"]]["max_frames"] <= 256 if r["idx"] in new else False,
                             "max_stroke>256": lambda r, new=new: new[r["idx"]]["max_frames"] > 256 if r["idx"] in new else False}
                conds_out.append({"run": name, "set": s, "new": new_c, "base": base_c, "mismatch": bool(name in bad_names), "offplan": bool(name in offplan_names),
                                  "by_scope": variants(base, new, True, f"{name} {s} {new_c} 対 {base_c}", extra)})

    out = {"schema": CMP_SCHEMA, "name": args.out, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": [str(a) for a in sys.argv],
           "plan": {"path": plan["_path"], "sha256": plan["_sha256"], "tag": plan["tag"], "core": plan["core"], "mini": plan["mini"]},
           "scope": scope, "other_scope": other_scope, "margin": margin,
           "runs": {n: {"path": r["_path"], "tag": r["tag"], "ckpt": r["ckpt"], "encoder": r["encoder"], "offplan": bool(r.get("offplan")),
                        "alpha": {m: r["alpha"][m]["chosen"] for m in ("chunk", "one") if m in r["alpha"]}} for n, r in runs.items()},
           "enc_runs": file_rec(args.enc_runs) if args.enc_runs else None, "enc_choice": file_rec(args.enc_choice) if args.enc_choice else None,
           "settings_check": {"ok": not bad, "allow_mismatch": bool(args.allow_mismatch), "problems": [b for _, b in bad]},
           "allow_diff_traj": bool(args.allow_diff_traj), "main": main, "models": models, "conds": conds_out, "seconds": round(time.time() - t0, 1)}
    runlog.write_json(jp, out, overwrite=bool(args.overwrite))
    mp.write_text(compare_md(out), encoding="utf-8")
    access_log(out_dir, "compare", args.out, ",".join(runs), f"settings_ok={not bad}")
    for e in main:
        if "by_scope" in e:
            v = e["by_scope"][scope]
            if e["test"] == "sign":
                print(f"  {e['id']:10s} {e['new']} 対 {e['base']}: 文字誤り率が下がった文 {v['cer_lower']}／上がった文 {v['cer_higher']}、p={v['p']:.4f}  [{e['status']}]")
            else:
                vals = (f"+{v['only_new']}／−{v['only_base']}、p={v['p']:.4f}、差 {100 * v['diff']:+.1f} ポイント" if v.get("n")
                        else "主な比較の文の範囲に、文がない（0 文）")
                print(f"  {e['id']:10s} {e['new']} 対 {e['base']}（{e['cond']}、{'+'.join(e['sets'])}）: {vals}"
                      + (f"  判定: {e['verdict']}" if "verdict" in e else "") + f"  [{mark(e)}]")
        else:
            print(f"  {e['id']:10s} {e['new']} 対 {e['base']}: {e['missing']}")
    print(f"書き出し: {jp}, {mp.name}（設定の照合: {'合っている' if not bad else '食い違いあり（--allow_mismatch）'}）", flush=True)
    return 0


def pm(v: dict) -> str:
    if not v or not v.get("n"):
        return "—"
    return f"+{v['only_new']}／−{v['only_base']}（p={v['p']:.4f}）"


def diff_text(v: dict) -> str:
    if not v or not v.get("n") or v.get("diff") is None:
        return "—"
    ci = f"［{100 * v['diff_lo']:+.1f}, {100 * v['diff_hi']:+.1f}］" if v.get("diff_lo") is not None else "（区間なし：入れ替わる文が 10 未満）"
    return f"{100 * v['diff']:+.1f}{ci}"


def cer_text(v: dict) -> str:
    if not v or not v.get("n") or v.get("cer_diff") is None:
        return "—"
    ci = f"［{v['cer_diff_lo']:+.3f}, {v['cer_diff_hi']:+.3f}］" if v.get("cer_diff_lo") is not None else ""
    return f"{v['cer_diff']:+.3f}{ci}、下がった {v['cer_lower']}／上がった {v['cer_higher']}（p={v['cer_sign_p']:.3f}）"


def mark(e: dict) -> str:
    out = e.get("status", "")
    if e.get("mismatch"):
        out += "・設定が違う"
    if e.get("offplan"):
        out += "・plan と違う設定"
    if e.get("diff_traj"):
        out += f"・軌跡が違う文 {e['diff_traj']}"
    return out


def ca_text(e: dict) -> str:
    """共通の α（--also_alpha）での値（参考）。"""
    ca = e.get("common_alpha")
    if not ca:
        return "—"
    return f"{pm(ca)}、{ca['n']} 文（α={ca['alpha']}、{'+'.join(ca['sets'])}）"


def compare_md(out: dict) -> str:
    scope, other = out["scope"], out["other_scope"]
    label = {"all": "全部の文", "kana6_24": "6〜24 かなの文"}
    md = [f"# 一筆入力の実験 1：対応のある比較（{out['name']}）", "",
          f"- plan: `{out['plan']['path']}`（sha256 {out['plan']['sha256'][:12]}…{'、core' if out['plan']['core'] else ''}{'、mini（検査用の小さい形）' if out['plan']['mini'] else ''}）",
          "- 設定の照合: " + ("**合っている**" if out["settings_check"]["ok"] else "**食い違いあり**（--allow_mismatch で進めた。関わる比較は「事後」）"),
          f"- 主な比較の文の範囲: {label[scope]}（{label[other]}の値も並べる）。新 − 基準。+a は新だけ正解、−b は基準だけ正解。p は McNemar の正確検定（両側）。",
          "- 比べているのは「モデル＋そのモデル用に決めた α」。「共通の α」の欄は、どのモデルも同じ α（--also_alpha）で測った値（参考。判定にも Holm の補正にも使わない）。"
          + ("　**軌跡の指紋が違う文があっても進めた（--allow_diff_traj）。軌跡が違う文のある比較は「事後」**" if out["allow_diff_traj"] else ""), ""]
    if out["settings_check"]["problems"]:
        md += ["設定の食い違い:", ""] + [f"- {b}" for b in out["settings_check"]["problems"]] + [""]
    md += ["## 結果の一覧", ""]
    md += table(["名前", "結果", "一体型の重み", "読み取り部", "α（chunk／one）"],
                [[n, Path(r["path"]).name, r["ckpt"]["sha256"][:12], r["encoder"]["sha256"][:12] + ("（差し替え）" if r["encoder"].get("swapped") else ""),
                  f"{r['alpha'].get('chunk', '—')}／{r['alpha'].get('one', '—')}" + ("（plan と違う設定）" if r["offplan"] else "")] for n, r in out["runs"].items()])
    md += ["", "## 主な比較（測る前に plan に固定したもの）", ""]
    body = []
    for e in out["main"]:
        if e["test"] == "margin":
            continue
        if "by_scope" not in e:
            body.append([e["id"], f"{e['new']} 対 {e['base']}", e["cond"], "+".join(e["sets"]), e["missing"], "", "", "", "", "", e["what"]])
            continue
        v, w = e["by_scope"][scope], e["by_scope"][other]
        if e["test"] == "sign":
            body.append([e["id"], f"{e['new']} 対 {e['base']}", e["cond"], "+".join(e["sets"]),
                         f"綴りの文字誤り率 {num(v['cer_base'], 4)} → {num(v['cer_new'], 4)}。下がった文 {v['cer_lower']}／上がった文 {v['cer_higher']}（p={v['p']:.4f}、{v['n']} 文）",
                         "—", "" if "p_holm" not in e else f"{e['p_holm']:.4f}" + ("" if e["holm_complete"] else "（そろっていない）"),
                         f"下がった {w['cer_lower']}／上がった {w['cer_higher']}（p={w['p']:.4f}、{w['n']} 文）", "—", mark(e), e["what"]])
        else:
            body.append([e["id"], f"{e['new']} 対 {e['base']}", e["cond"], "+".join(e["sets"]),
                         f"{pct(v.get('read_base'))} → {pct(v.get('read_new'))}。{pm(v)}、{v['n']} 文", diff_text(v),
                         "" if "p_holm" not in e else f"{e['p_holm']:.4f}" + ("" if e["holm_complete"] else "（そろっていない）"),
                         f"{pm(w)}、{w['n']} 文", ca_text(e), mark(e), e["what"]])
    md += table(["番号", "比べるもの（新 対 基準）", "入力", "文", f"読みの一致（{label[scope]}）", "差（ポイント）と 95% 区間", "Holm の補正をした p",
                 f"{label[other]}", f"共通の α（参考。{label[scope]}）", "扱い", "何が分かるか"], body)
    md += ["", f"## 「文節ごとが落ちない」の判定（H4。幅：読みの一致 {100 * out['margin']['read']:+.1f} ポイント、文字誤り率 {out['margin']['cer']:+.3f}）", "",
           "下の端が幅より上なら「落ちていない」、上の端が 0 より下なら「落ちた」、どちらでもなければ「どちらとも言えない」。組を分けた値も並べる。", "",
           "- 「どちらとも言えない」は、落ちたとも、落ちていないとも言えない（区間が、幅か 0 をまたいでいる）。文の数と入れ替わる文の数で、区間の広さが決まる"
           "（400 文で入れ替わる文が 80 文なら、半幅は約 4.4 ポイント）。",
           "- 「区間なし」は、入れ替わる文が 10 未満で、差の区間を出していない（+0／−0 でもこうなる）。+a／−b の数そのものを見る。",
           "- 「共通の α」の行は、--also_alpha の値がある組だけの値（ふつうは最初の組だけ。参考で、判定はしない）。", ""]
    body = []
    for e in out["main"]:
        if e["test"] != "margin":
            continue
        if "by_scope" not in e:
            body.append([e["id"], f"{e['new']} 対 {e['base']}", "+".join(e["sets"]), e["missing"], "", "", "", "", e["what"]])
            continue
        v = e["by_scope"][scope]
        body.append([e["id"], f"{e['new']} 対 {e['base']}", "+".join(e["sets"]) + "（合計）", f"{pm(v)}、{v['n']} 文", diff_text(v),
                     "**" + e["verdict"] + "**" + ("（幅の中。ただし差の区間は 0 より下）" if e.get("also_below_zero") else ""),
                     cer_text(v) + f"　判定 {e['verdict_cer']}", mark(e), e["what"]])
        for s, vs in e.get("by_set", {}).items():
            body.append(["", "", s, f"{pm(vs[scope])}、{vs[scope]['n']} 文", diff_text(vs[scope]), vs["verdict"], cer_text(vs[scope]), "", ""])
        w = e["by_scope"][other]
        body.append(["", "", f"{label[other]}（合計）", f"{pm(w)}、{w['n']} 文", diff_text(w), h4_verdict(w.get("diff_lo"), w.get("diff_hi"), out["margin"]["read"]),
                     cer_text(w), "", ""])
        ca = e.get("common_alpha")
        if ca:
            body.append(["", "", f"共通の α={ca['alpha']}（{'+'.join(ca['sets'])}。参考）", f"{pm(ca)}、{ca['n']} 文", diff_text(ca), "—", cer_text(ca), "", ""])
    md += table(["番号", "比べるもの（新 対 基準）", "文", "読みの一致", "差（ポイント）と 95% 区間", "判定", "文字誤り率（合計）の差と区間、符号検定", "扱い", "何が分かるか"], body)
    md += ["", "## モデルどうし（同じ組・同じ条件）", ""]
    body = []
    for e in out["models"]:
        v, w, x = e["by_scope"]["all"], e["by_scope"]["kana6_24"], e["by_scope"]["no_near_train"]
        ca = e.get("common_alpha")
        body.append([f"{e['new']} 対 {e['base']}", e["set"], e["cond"], v["n"], f"{pct(v.get('read_base'))} → {pct(v.get('read_new'))}", pm(v), diff_text(v), cer_text(v),
                     pm(w) + f"（{w['n']} 文）", pm(x) + f"（{x['n']} 文）", f"{pm(ca)}（α={ca['alpha']}）" if ca else "—",
                     mark(e) + (f"（{'・'.join(e['plan_ids'])}）" if e.get("plan_ids") else "")])
    md += ["向きは「新 対 基準」（+a は新だけ正解）。plan の表にある組は plan の向き、ほかは役の並び（A・B0・Bllm・ctrl・Bboth・ctlnew）で前が基準・後が新。"
           "「主な比較」の印は、向き・条件・組が plan の表の行と合うものだけ（かっこの中は、その行の番号）。", ""]
    md += table(["新 対 基準", "組", "条件", "文の数", "読みの一致", "+a／−b", "差（ポイント）と 95% 区間", "文字誤り率（合計）の差、符号検定", "6〜24 かなの文",
                 "学習用の文と近い文を除く", "共通の α", "扱い"], body)
    md += ["", "## 条件どうし（同じモデル）", "",
           "離れた形（lift・cut1）は、離れるほど 1 本が短くなり、今の読み取り部が見てきた長さ（256 フレーム以下）に戻る。「最長の 1 本が 256 以下／超」で分けた値を見る。", ""]
    body = []
    for e in out["conds"]:
        v = e["by_scope"]["all"]
        ext = "、".join(f"{k}: {pm(x)}（{x['n']} 文）" for k, x in e["by_scope"].items() if k not in ("all", "kana6_24", "no_near_train"))
        body.append([e["run"], e["set"], f"{e['new']} 対 {e['base']}", v["n"], f"{pct(v.get('read_base'))} → {pct(v.get('read_new'))}", pm(v), diff_text(v),
                     pm(e["by_scope"]["kana6_24"]), pm(e["by_scope"]["no_near_train"]), ext or "—",
                     "・".join(t for t, on in (("設定が違う", e.get("mismatch")), ("plan と違う設定", e.get("offplan"))) if on) or "—"])
    md += table(["モデル", "組", "新 対 基準", "文の数", "読みの一致", "+a／−b", "差（ポイント）と 95% 区間", "6〜24 かなの文", "学習用の文と近い文を除く", "分けた値",
                 "設定の印"], body)
    md.append("")
    return "\n".join(md)


# ---------------------------------------------------------------- 入口

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="一筆入力の実験 1 の評価（run・enc・compare・plan・guard）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def eval_args(p, kind):
        p.add_argument("--plan", default="", help="決めごとのファイル（os1_plan.json）。測る文（m1・m2）に触るときは必ず要る")
        p.add_argument("--sets", default=None, help="文の組（, で分ける）。組の名前（m1・m2・mon…）か範囲（650:750）。"
                       + ("既定は plan の値（plan がなければ m1,m2）" if kind == "run" else "既定は mon"))
        p.add_argument("--conds", default=None, help="条件（既定は chunk,one,lift1,lift2）")
        p.add_argument("--seed", type=int, default=None, help="軌跡の種（既定は 20261213）")
        p.add_argument("--limit", type=int, default=None, help="各組の先頭から、この数の文だけ測る（0 なら全部）")
        p.add_argument("--offplan", action="store_true", help="plan と違う値をわざと使う（結果に「plan と違う設定」の印が付く）")
        p.add_argument("--out_dir", default=str(OUT_DEFAULT))
        p.add_argument("--device", default="", help="空なら自動（mps → cuda → cpu）")
        p.add_argument("--overwrite", action="store_true", help="同じ名前の出力があっても上書きする")

    p = sub.add_parser("run", help="一体型を測る")
    p.add_argument("--ckpt", required=True, help="一体型の重み")
    p.add_argument("--encoder", default="", help="読み取り部を差し替える（空なら、重みに記録された読み取り部）")
    p.add_argument("--tag", required=True, help="出力の名前（os1_eval_<名前>.json）")
    eval_args(p, "run")
    p.add_argument("--conds_ref", default=None, help="評価だけの参考の条件（最初の組だけ。既定は lift1r,cut1,onep。空の文字列で外す）")
    p.add_argument("--conds2", default=None, help="2 つ目以降の組の条件（既定は chunk,one）")
    p.add_argument("--alphas", default=None, help="α の候補（既定は 0,0.1,0.2,0.3,0.5,1.0）")
    p.add_argument("--alpha_extend", default=None, help="選ばれた α が候補の上の端だったときに足す値（既定は 1.5,2.0）")
    p.add_argument("--alpha_mode", default=None, help="per_mode（既定。モードごとに決める）・fixed:<値>・from:<前の結果の json>")
    p.add_argument("--also_alpha", type=float, default=None, help="最初の組の条件を、この α でも測る（共通の α の値を並べるため）")
    p.add_argument("--beams", type=int, default=None, help="ビーム幅（既定 8）")
    p.add_argument("--n_alpha", type=int, default=None, help="α を決める文の数（alpha の組の後ろから。既定 100）")
    p.add_argument("--check_against", default="", help="eval_decode.py の JSON。chunk の値を突き合わせる")
    p.add_argument("--pilot", nargs="*", default=None, help="試し画面（一筆の試し入力）が保存した JSON")

    p = sub.add_parser("enc", help="読み取り部だけを測る（LLM を読まない）")
    p.add_argument("--encoders", required=True, help="読み取り部の重み（, で分ける）")
    p.add_argument("--tag", required=True, help="出力の名前（os1_enceval_<名前>.json）")
    eval_args(p, "enc")

    p = sub.add_parser("compare", help="対応のある比較")
    p.add_argument("--runs", required=True, help="名前=結果の json を , でつなぐ（例 A=…,Bboth=…）。名前が plan の役（A・B0・Bllm・ctrl・Bboth・ctlnew）なら、その役の設定と照合する")
    p.add_argument("--enc_runs", default="", help="読み取り部だけの評価の結果（H3）")
    p.add_argument("--enc_choice", default="", help="選んだ記録（os1_enc_choice.json）")
    p.add_argument("--plan", required=True)
    p.add_argument("--allow_diff_traj", action="store_true", help="軌跡の指紋が違っても比べる（軌跡の種を変えた比較だけ）")
    p.add_argument("--allow_mismatch", action="store_true", help="設定が plan と違っても比べる（「設定が違う」の印が付き、「事後」の扱い）")
    p.add_argument("--out", required=True, help="出力の名前（os1_compare_<名前>.json）")
    p.add_argument("--out_dir", default=str(OUT_DEFAULT))
    p.add_argument("--overwrite", action="store_true")

    def plan_vars(p, required=True):
        p.add_argument("--K", type=int, required=required, help="読み取り部の更新数")
        p.add_argument("--N", type=int, required=required, help="一体型の更新数")
        p.add_argument("--lr_enc", type=float, required=required)
        p.add_argument("--lr_llm", type=float, required=required)
        p.add_argument("--forms", required=required, help="一体型の形の割合（B-llm・B-both）")
        p.add_argument("--ja_mix", required=required, help="読み取り部の、日本語の合成の中の割合")
        p.add_argument("--seed", type=int, required=required)
        p.add_argument("--core", action="store_true", help="ctlnew と参考の条件を外した形")
        p.add_argument("--mini", action="store_true", help="検査用の小さい形（3 更新・3 文・CPU）")

    p = sub.add_parser("plan", help="決めごとを固定する（測る文を見る前に 1 回だけ）")
    p.add_argument("--out", required=True, help="決めごとのファイル（例 results/onestroke/os1_plan.json）。あれば作り直さない")
    p.add_argument("--tag", default="", help="名前の札（TAG）")
    plan_vars(p)
    p.add_argument("--margin", type=float, default=5.0, help="「文節ごとが落ちない」の幅（読みの一致。ポイント）")
    p.add_argument("--margin_cer", type=float, default=0.01, help="同、文字誤り率の幅")
    p.add_argument("--scope", choices=["all", "kana6_24"], default="all", help="主な比較の文の範囲")
    p.add_argument("--sets", default="m1,m2", help="測る文の組")
    p.add_argument("--fix", default=str(R / "llm_s3_small_en_mix_rw_fix.pt"), help="今の一体型の重み（_fix）")
    p.add_argument("--enc0", default=str(R / "enc_en_mix.pt"), help="P01 で調整する前の読み取り部")
    p.add_argument("--enc_rw", default=str(R / "enc_en_mix_rw.pt"), help="今の読み取り部")
    p.add_argument("--rw_ref", default=str(R / "enc_en_mix_rw_finetune.json"), help="今の読み取り部を作ったときの、P01 の追加学習の記録")
    p.add_argument("--rw_rel", type=float, default=0.10, help="P01 の追加学習の判定：相対でこれを超えて悪い")
    p.add_argument("--rw_abs", type=float, default=0.005, help="同：差がこれ以上")

    g = sub.add_parser("guard", help="設定の照合").add_subparsers(dest="guard", required=True)
    p = g.add_parser("vars", help="run_onestroke.sh の変数が plan と同じか")
    p.add_argument("--plan", required=True)
    plan_vars(p)
    p.add_argument("--tag", default="")
    p.add_argument("--sets", default=None)
    p = g.add_parser("run", help="残っている出力の設定が、plan のその役の設定と同じか")
    p.add_argument("--plan", required=True)
    p.add_argument("--role", required=True, choices=list(GUARD_ROLES))
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", default="", help="学習の記録（<名前>_manifest.json。役 rw では _finetune.json）")
    src.add_argument("--eval", default="", help="評価の結果（os1_eval_*.json・os1_enceval_*.json・os1_compare_*.json）")
    p.add_argument("--enc_choice", default="", help="選んだ記録（新しい読み取り部を使う役の照合に使う）")
    p.add_argument("--before", default="", help="役 rw：追加学習の前の読み取り部（この実行の os1_enc.pt）。記録の --init が、これと同じ中身かを確かめる")
    p.add_argument("--runs", default="", help="役 compare：今ある結果（compare に渡すのと同じ「名前=json」の並び）。残っている比較が、同じ結果を比べたものかを確かめる")
    p.add_argument("--enc_runs", default="", help="役 compare：今ある、読み取り部だけの評価の結果（H3）")
    p = g.add_parser("real", help="P01 の追加学習が読む実データが、前と同じ件数か")
    p.add_argument("--ref", required=True, help="今の読み取り部を作ったときの記録（results/enc_en_mix_rw_finetune.json）")
    p.add_argument("--out", required=True, help="実データの記録（os1_enc_rw_inputs.json）")
    p.add_argument("--expect", type=int, default=None, help="期待する件数（検査で、わざと変えるためのもの。既定は --ref の n_train）")
    p = g.add_parser("rw", help="P01 の追加学習で長いなぞりを忘れたかを判定して、使う読み取り部を選ぶ")
    p.add_argument("--plan", required=True)
    p.add_argument("--enc_run", required=True, help="mon の文での、読み取り部だけの評価の結果")
    p.add_argument("--before", required=True, help="追加学習の前の読み取り部（os1_enc.pt）")
    p.add_argument("--after", required=True, help="追加学習の後の読み取り部（os1_enc_rw.pt）")
    p.add_argument("--fallback", required=True, help="代わりの手段の読み取り部（os1_enc_rwl.pt。まだなくてよい）")
    p.add_argument("--out", required=True, help="選んだ記録（os1_enc_choice.json）")
    p = g.add_parser("chosen", help="選ばれた読み取り部の場所を 1 行で出す")
    p.add_argument("--choice", required=True)
    p.add_argument("--peek", action="store_true", help="読むだけ（ファイルがあるかの確認も、sha256 の書き足しもしない）")
    p.add_argument("--kind", action="store_true", help="場所の代わりに、どちらが選ばれたか（after／fallback）を出す")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "run":
            return cmd_run(args)
        if args.cmd == "enc":
            return cmd_enc(args)
        if args.cmd == "compare":
            return cmd_compare(args)
        if args.cmd == "plan":
            return cmd_plan(args)
        return {"vars": cmd_guard_vars, "run": cmd_guard_run, "real": cmd_guard_real, "rw": cmd_guard_rw, "chosen": cmd_guard_chosen}[args.guard](args)
    except Stop as e:
        note(f"止まる: {e}")
        return 2
    except FileExistsError as e:
        note(f"止まる: 同じ名前の出力がある（{e.filename}）")
        return 2


if __name__ == "__main__":
    sys.exit(main())
