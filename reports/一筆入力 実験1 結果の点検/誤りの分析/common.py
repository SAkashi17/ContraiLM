"""errors: 読むだけの点検用の共通部品。プロジェクトの中には何も書かない。"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import jaconv

PROJ = Path(__file__).resolve().parents[3] / "nazori/llm"
RES = PROJ / "results" / "onestroke"
OUT = Path("/private/tmp/claude-501/s/624378577884/scratchpad/onestroke/verify_run/errors")
MODELS = {"A": "os1_eval_A.json", "B0": "os1_eval_B0.json", "Bllm": "os1_eval_Bllm_s1.json", "ctrl": "os1_eval_ctrl_s1.json",
          "Bboth": "os1_eval_Bboth_s1.json", "ctlnew": "os1_eval_ctlnew_s1.json"}
ORDER = ["A", "B0", "ctrl", "Bllm", "ctlnew", "Bboth"]

sys.path.insert(0, str(PROJ.parent / "common"))
from kana_romaji import kana_to_romaji  # noqa: E402  （純粋な Python。読むだけ）


def load_all() -> dict:
    """model → {(set, cond): {idx: row}}（alpha_kind == main だけ）と、meta。"""
    out, meta = {}, {}
    for m, f in MODELS.items():
        d = json.loads((RES / f).read_text(encoding="utf-8"))
        tab: dict = {}
        for r in d["rows"]:
            if r["alpha_kind"] != "main":
                continue
            tab.setdefault((r["set"], r["cond"]), {})[r["idx"]] = r
        out[m] = tab
        meta[m] = {k: d[k] for k in d if k != "rows"}
        meta[m]["also_rows"] = [r for r in d["rows"] if r["alpha_kind"] != "main"]
    return out, meta


@functools.lru_cache(maxsize=1)
def load_sents() -> list:
    return [json.loads(line) for line in (PROJ / "data" / "sentences_test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def bounds_keys(i: int, sp: str) -> tuple[str, list[int]]:
    """文 i の、文全体の綴りと、文節の境目の位置（綴りの文字の番号）。"""
    chunks = load_sents()[i]["chunks"]
    whole = kana_to_romaji("".join(c["reading"] for c in chunks), sp)
    return whole, [len(whole) - len(kana_to_romaji("".join(c["reading"] for c in chunks[j:]), sp)) for j in range(1, len(chunks))]


def pred_keys(pred_r: str, sp: str) -> str | None:
    """モデルが出した読み（カタカナ）の綴り。ローマ字にできなければ None。"""
    try:
        return kana_to_romaji(jaconv.kata2hira(pred_r), sp)
    except Exception:
        return None


def align(gold: str, pred: str) -> list:
    """編集距離の経路。返り値は [(op, gi, pi)]。op は '=', 'S'（置き換え）, 'D'（脱落＝gold にあって pred にない）, 'I'（挿入）。"""
    n, m = len(gold), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (gold[i - 1] != pred[j - 1]))
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (gold[i - 1] != pred[j - 1]):
            ops.append(("=" if gold[i - 1] == pred[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", i - 1, j))
            i -= 1
        else:
            ops.append(("I", i, j - 1))
            j -= 1
    return ops[::-1]


def edit_distance(a: str, b: str) -> int:
    return sum(op != "=" for op, _, _ in align(a, b))


def pct(k, n) -> str:
    return "—" if not n else f"{100 * k / n:.1f}%（{k}/{n}）"


def wilson(k, n, z=1.959964):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def table(head: list, rows: list) -> str:
    lines = ["| " + " | ".join(str(h) for h in head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)
