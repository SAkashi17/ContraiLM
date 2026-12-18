"""一筆の試し（計画書 第 2 版の実験 0）の記録をまとめる：最後までなぞれたか、かかった時間、離れた位置、モデルの読み。

  python eval_pilot.py ../webapp/data_pilot/nazori-pilot-<session_id>.json --tag P01a
  python eval_pilot.py <記録の JSON…> --tag P01a --models none        # モデルを使わない（数秒）
  python eval_pilot.py <記録の JSON…> --tag P01a --models A,Bboth      # 読ませるモデルを選ぶ
  python eval_pilot.py --synth 10 --tag synth10                        # 同じ 12 文の合成の一筆を 10 回ぶん作って読ませる（比べる相手）
  python eval_pilot.py --synth 10 --tag synth10_set2 --page ../webapp/pilot/onestroke_pilot_set2.html   # 2 組目の文で
  → results/onestroke/os1_pilot_<tag>.json・.md（同じ名前があれば止まる。--overwrite で上書き）

読むのは、試しの画面（webapp/pilot/onestroke_pilot.html）が保存した JSON（schema が nazori-one-stroke-v1）。
場所は必ず引数で受け取る（フォルダを探して読まない）。同じ試し（session_id）のファイルが複数あれば、1 つだけを使う
（なぞりの多い方 → 最後まで終えた方 → 確定前のなぞりが少ない方 → 最後の確定が遅い方）。使わなかったファイルは表示する。練習の 2 文は数えない。

1. 最後までなぞれたか（モデルを使わない）
   ・「初回で確定」は 2 通りに数える。
       実質：短すぎる接触（too_short）と、ほとんど進まないうちの中断（cancel・multitouch など。道のりが SKIP_PATH＝1 キー幅未満）を飛ばして、
             最初の本当のなぞりを、本人が「この線で確定」とした文。進んでから中断された線は、本当のなぞりとして数える（初回ではない方）。
             計画書 6.3 の判断の目安（仮）には、こちらを使う（知りたいのは「人が最後までなぞれるか」なので）。
       厳しい：その文の 1 回目の記録が確定だった文（短すぎる接触や中断が先にあれば、初回ではない方に数える）。
     2 つで目安が変わるときは、そう表示する。1 回目の結果の内訳（確定／途中で離れた／ほかの理由／短すぎる接触／中断）も、長さ別に出す。
   ・本人の申告だけに頼らないように、確定した線を、線そのものでも確かめる：
       通り方＝綴りのキーを、順番どおりに線の上の点に割り当てたとき、いちばん遠いキーまでの距離（キー幅）。1 文の中で綴りを混ぜてもよい。
       これが COVER_OK（1.0）以下で、道のり÷理想が RATIO_MIN（0.8）以上なら「線でも確かめられた」。
       値の根拠：P01 の単語モード 217 本の通り方は最大 0.97。文章モードで途中で切れていた文節は 1.86 以上。途中で切った本物の線の見逃しは 2%。
   ・時間：確定した線の時間（指を置いてから離すまで）、やり直しも入れた時間（その文で最初に指を置いてから、確定のボタンまで）、
     準備の時間（前の文の確定から、指を置くまで。一筆では、読みを確かめる時間がここに入る）。
   ・途中で離れた線（やり直しの理由が cut）と中断された線：綴りのどこまで進んでいたか。
2. モデルの読み（eval_onestroke.run_pilot をそのまま呼ぶ）
   ・重み・読み取り部・α（一筆の α）・ビーム幅は、実験 1 の結果（os1_eval_<名前>.json）に書いてあるものを使う。
     ファイルの sha256 が結果の記録と違えば止まる。ここでは何も選び直さない。
   ・数だけを出す（12 文なので、割合では比べない）。「初回で確定して読みも合った数」の分母は、出題した文の数。
   ・読み取り部だけの値：確定した線の greedy の綴りと、読みの綴り（文の中で混ぜた綴りも含めて、いちばん近いもの）との編集の数。
   ・比べる相手は、同じ 12 文の合成の一筆（--synth で作った結果。--synth_ref で渡す。既定は results/onestroke/os1_pilot_synth*.json から、記録と同じ文のものを探す）。
     実験 1 の割合（最小対の文で 41.5% など）とは、文が違うので比べない。

なぞりの座標は、結果に書かない。
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_onestroke as ev  # noqa: E402  （torch は読み込まない。HF_HUB_OFFLINE もここで決まる）
import runlog  # noqa: E402

OUT_DEFAULT = ev.OUT_DEFAULT
PAGE_DEFAULT = HERE.parent / "webapp" / "pilot" / "onestroke_pilot.html"
PILOT_EVAL_SCHEMA = "os1-pilot-v2"
BANDS = (("short", "短い（6〜10 かな）"), ("medium", "中くらい（11〜16 かな）"), ("long", "長い（17〜24 かな）"))
N_PLANNED = 12                                       # 本番の文の数（短・中・長が 4 文ずつ）
END_TOL = 2.0                                        # 始点・終点が、最初・最後のキーからこれより遠い（--check_cut と同じ 2.0 キー幅）
COVER_OK, COVER_BAD = 1.0, 1.5                       # 通り方（いちばん遠いキーまでの距離）：これ以下なら合格／これを超えたら「届いていない疑い」
RATIO_MIN, RATIO_BAD = 0.8, 0.6                      # 道のり÷理想：これ以上なら合格／これ未満なら「届いていない疑い」（--check_cut は 0.6）
RULE2_SM, RULE3_SHORT, WEAK_BAND = 7, 2, 2           # 目安 2・3 と注意に使う数（計画書にはない。プログラムが仮に置いた）
INTERRUPTS = ("cancel", "multitouch", "lostcapture", "hidden", "resize", "blur")
AUTO = ("too_short",) + INTERRUPTS                   # 本人がボタンで決めたのではない、自動のやり直し
SKIP_PATH = 1.0                                      # 中断された線のうち、道のりがこれ（キー幅）未満のものだけを、実質の数え方で飛ばす
KINDS = (("accepted", "確定"), ("cut", "途中で離れた"), ("manual", "ほかの理由"), ("too_short", "短すぎる接触"), ("interrupt", "中断"), ("pending", "確定前"),
         ("auto_only", "自動のやり直しだけ（本当のなぞりなし）"))
SYNTH_SEED = 20261214
# 実験 1 の役の名前 → その結果（重み・読み取り部・一筆の α が書いてある）
DEFAULT_EVALS = {"A": "os1_eval_A.json", "B0": "os1_eval_B0.json", "Bllm": "os1_eval_Bllm_s1.json", "ctrl": "os1_eval_ctrl_s1.json",
                 "Bboth": "os1_eval_Bboth_s1.json", "ctlnew": "os1_eval_ctlnew_s1.json",
                 # 本物の線に近づけた合成で学習し直したもの（run_realsynth.sh。2026-12-14 追加）
                 "B0r": "os1_eval_B0r.json", "Breal": "os1_eval_Breal_s1.json"}
DEFAULT_MODELS = "A,B0,Bllm,ctrl,Bboth,ctlnew"         # 既定で読ませるモデル（実験 1 の 6 つ）
MODEL_LABEL = {"A": "今のモデル", "B0": "読み取り部だけ新しい", "ctrl": "対照：文節ごとだけで同じ回数", "Bllm": "一筆を混ぜて学習（読み取り部は今のまま）",
               "ctlnew": "新しい読み取り部＋文節ごとだけ", "Bboth": "新しい読み取り部＋一筆を混ぜて学習",
               "B0r": "読み取り部だけ新しい（本物に近い合成で学習）", "Breal": "本物に近い合成で、読み取り部も一体型も学習"}
FINGER = {"one_thumb": "片手の親指", "index": "人差し指", "other": "その他", "": "記録なし"}


# ---------------------------------------------------------------- 綴り（1 文の中で、ヘボン式と訓令式を混ぜてもよい）

def spellings(reading: str, cap: int = 256) -> list[str]:
    """読みの綴りの候補。かなごとに、ヘボン式と訓令式のどちらでもよいとした全部の組み合わせ（多すぎれば、文全体が同じ方式の 2 通りだけ）。"""
    import kana_romaji as kr
    pure = [kr.kana_to_romaji(reading, sp) for sp in ("hepburn", "kunrei")]
    hira = kr.to_hiragana(reading)
    a, b = kr._syllables(hira, "hepburn"), kr._syllables(hira, "kunrei")

    def join(syl: list[str]) -> str:                      # kana_to_romaji の後半と同じ（っ は次の子音を重ねる、ん は n か nn）
        res = []
        for j, s in enumerate(syl):
            nxt = syl[j + 1] if j + 1 < len(syl) else ""
            if s == "ー":
                res.append("-")
            elif s == "っ":
                res.append(nxt[0] if nxt and nxt not in ("っ", "ん", "ー") and nxt[0] not in "aiueo" else "xtu")
            elif s == "ん":
                res.append("nn" if (not nxt) or nxt in ("ん", "っ", "ー") or nxt[0] in "aiueo" or nxt[0] in ("y", "n") else "n")
            else:
                res.append(s)
        return "".join(res)

    if len(a) != len(b) or join(a) != pure[0] or join(b) != pure[1]:
        return list(dict.fromkeys(pure))                  # 作りが kana_to_romaji と食い違ったら、混ぜた綴りは作らない
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if 2 ** len(diff) > cap:
        return list(dict.fromkeys(pure))
    out = []
    for pick in itertools.product((0, 1), repeat=len(diff)):
        syl = list(a)
        for i, p in zip(diff, pick):
            if p:
                syl[i] = b[i]
        out.append(join(syl))
    return list(dict.fromkeys(out))


def collapse(keys: str) -> str:
    return "".join(c for i, c in enumerate(keys) if i == 0 or keys[i - 1] != c)


def _cover_steps(pts: np.ndarray, keys: str) -> list[float]:
    """keys の先頭から k 個のキーを、順番どおりに線の上の点に割り当てたとき、いちばん遠いキーまでの距離（の最小）を、k = 1…len(keys) について。"""
    import onestroke as osk
    K = np.stack([np.asarray(osk.POS[c], dtype=float) for c in keys])
    D = np.linalg.norm(pts[:, None, :2] - K[None], axis=2)
    cur = np.minimum.accumulate(D[:, 0])
    out = [float(cur[-1])]
    for i in range(1, D.shape[1]):
        cur = np.minimum.accumulate(np.maximum(cur, D[:, i]))
        out.append(float(cur[-1]))
    return out


def line_check(pts: np.ndarray, reading: str) -> dict:
    """確定した線を、線そのもので確かめる：通り方（cover）、道のり÷理想、始点・終点のずれ。綴りは、通り方がいちばん良いものを採る。"""
    import onestroke as osk
    path = float(osk._cum_path(pts)[-1])
    best = None
    for keys in spellings(reading):
        ck = collapse(keys)
        cover = _cover_steps(pts, ck)[-1]
        if best is None or cover < best["cover"]:
            P = np.stack([np.asarray(osk.POS[c], dtype=float) for c in ck])
            ideal = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
            best = {"cover": cover, "keys": keys, "ideal_path": ideal,
                    "start_dist": float(np.linalg.norm(pts[0, :2] - P[0])), "end_dist": float(np.linalg.norm(pts[-1, :2] - P[-1]))}
    ratio = float(path / best["ideal_path"]) if best["ideal_path"] > 0 else None
    ok = bool(best["cover"] <= COVER_OK and ratio is not None and ratio >= RATIO_MIN)
    bad = bool(best["cover"] > COVER_BAD or ratio is None or ratio < RATIO_BAD or best["start_dist"] > END_TOL or best["end_dist"] > END_TOL)
    return {"cover": best["cover"], "cover_keys": best["keys"], "path": path, "ideal_path": best["ideal_path"], "path_ratio": ratio,
            "start_dist": best["start_dist"], "end_dist": best["end_dist"], "line_ok": ok, "line_level": "ok" if ok else "bad" if bad else "check"}


def progress(pts: np.ndarray, reading: str) -> dict:
    """途中で終わった線が、綴りのどこまで進んでいたか：先頭から順に、COVER_OK 以内で通れたキーの数（いちばん進んだ綴りを採る）。"""
    best = None
    for keys in spellings(reading):
        ck = collapse(keys)
        steps = _cover_steps(pts, ck)
        n = 0
        while n < len(steps) and steps[n] <= COVER_OK:
            n += 1
        if best is None or n / len(ck) > best["frac"]:
            best = {"keys": ck, "n_done": int(n), "n_keys": int(len(ck)), "frac": float(n / len(ck)), "done": ck[:n], "rest": ck[n:]}
    return best


# ---------------------------------------------------------------- 記録を読む（モデルを使わない）

def load_sessions(paths, log=None) -> list[dict]:
    """記録の JSON を読み、試し（session_id）ごとに 1 つにする。使わなかったファイルは dropped に残す。"""
    cands: dict[str, list[tuple]] = {}
    for path in paths:
        p = Path(path)
        if not p.is_file():
            raise ev.Stop(f"記録のファイルがない（フォルダは読まない）: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise ev.Stop(f"{p.name}: JSON として読めない（{e}）。試しの記録は nazori-pilot-<session_id>.json（received.jsonl ではない）") from None
        if not isinstance(data, dict) or data.get("schema") != "nazori-one-stroke-v1" or data.get("layout") != "qwerty-v1":
            raise ev.Stop(f"{p.name}: 試しの画面の記録ではない（schema か layout が違う）")
        att = data.get("attempts")
        if not isinstance(att, list) or not isinstance(data.get("session_id"), str) or not all(isinstance(a, dict) for a in att):
            raise ev.Stop(f"{p.name}: session_id か attempts がない（または形が違う）")
        try:
            rank = (len(att), bool(data.get("completed")), -sum(a.get("status") == "pending" for a in att),
                    max([float(a.get("decision_s") or 0) for a in att] or [0.0]))
        except (TypeError, ValueError) as e:
            raise ev.Stop(f"{p.name}: 記録の項目の形が違う（{e}）") from None
        cands.setdefault(data["session_id"], []).append((rank, p, data))
    out = []
    for sid, lst in cands.items():
        lst.sort(key=lambda x: x[0], reverse=True)                # 同じ順位なら、先に渡した方（sort は順番を保つ）
        rank, p, data = lst[0]
        dropped = [str(q) for _, q, _ in lst[1:]]
        if dropped and log:
            log(f"試し {sid[:8]}… は {p.name} を使う（使わない: {', '.join(Path(d).name for d in dropped)}）")
        out.append({"file": str(p), "sha256": runlog.sha256_file(p), "data": data, "dropped": dropped})
    return out


def med(values):
    values = [v for v in values if v is not None]
    return float(statistics.median(values)) if values else None


def kind_of(row: dict) -> str:
    """1 回のなぞりの結果：accepted・pending・cut・manual・too_short・interrupt。"""
    if row["status"] in ("accepted", "pending"):
        return row["status"]
    reason = str(row.get("reason", ""))
    return reason if reason in ("cut", "manual", "too_short") else "interrupt" if reason in INTERRUPTS else (reason or "retry")


def skippable(row: dict) -> bool:
    """実質の数え方で飛ばす記録か：短すぎる接触（too_short）と、道のりが SKIP_PATH 未満のうちに中断された線。"""
    if row["status"] != "retry":
        return False
    reason = str(row.get("reason", ""))
    if reason == "too_short":
        return True
    if reason not in INTERRUPTS:
        return False
    pts = np.asarray(row.get("points") or [], dtype=float)
    if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] < 2:
        return True
    return float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum()) < SKIP_PATH


def sentence_rows(session: dict) -> list[dict]:
    """試し 1 つ → 本番の文ごとの記録（座標は入れない）。"""
    data = session["data"]
    by: dict[str, list[dict]] = {}
    prep: dict[str, float | None] = {}
    last_decision = None                                  # 直前に確定した文の、確定のボタンの時刻（練習も含めて追う）
    for row in data["attempts"]:
        sid = str(row["sentence_id"])
        if row.get("phase") == "trial":
            if sid not in by:
                prep[sid] = float(row["start_s"] - last_decision) if last_decision is not None else None
            by.setdefault(sid, []).append(row)
        if row["status"] == "accepted" and row.get("decision_s") is not None:
            last_decision = float(row["decision_s"])
    out = []
    for sid, rows in by.items():
        rows = sorted(rows, key=lambda r: int(r["attempt"]))
        reading = rows[0]["reading"]
        acc = next((r for r in rows if r["status"] == "accepted"), None)
        kinds = [kind_of(r) for r in rows]
        skip = [skippable(r) for r in rows]
        real = [(r, k) for r, k, sk in zip(rows, kinds, skip) if not sk]
        first_kind_real = real[0][1] if real else "auto_only"
        rec = {"id": sid, "band": rows[0]["length_group"], "surface": rows[0]["surface"], "reading": reading, "n_kana": int(len(reading)),
               "n_attempts": int(len(rows)), "kinds": kinds, "confirmed": acc is not None,
               "first_try": bool(kinds[0] == "accepted"), "first_kind": kinds[0],
               "first_try_real": bool(first_kind_real == "accepted"), "first_kind_real": first_kind_real,
               "n_auto": int(sum(r["status"] == "retry" and str(r.get("reason", "")) in AUTO for r in rows)),
               "n_skipped": int(sum(skip)),
               "n_interrupt_counted": int(sum(k == "interrupt" and not sk for k, sk in zip(kinds, skip))),
               "reasons": [str(r.get("reason", "")) for r in rows if r["status"] == "retry"],
               "n_pending": int(sum(r["status"] == "pending" for r in rows)),
               "pointer_types": sorted({str(r.get("pointer_type", "")) for r in rows}),
               "key_w": float(rows[0]["canvas"]["keyW"]), "prep_s": prep.get(sid), "line_ok": False}
        if acc is not None:
            pts = np.asarray(acc["points"], dtype=float)
            if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
                raise ValueError(f"{sid}: 確定した線の点が 2 つ未満か、形が [x, y, t] でない")
            stroke_s = float(pts[-1, 2] - pts[0, 2])
            gaps = np.diff(pts[:, 2])
            total_s = float(acc["decision_s"] - rows[0]["start_s"])
            rec.update({"attempt_accepted": int(acc["attempt"]), "stroke_s": stroke_s,
                        "total_s": total_s,                                               # その文で最初に指を置いてから、確定のボタンまで
                        "to_lift_s": float(acc["end_s"] - rows[0]["start_s"]),            # 同じく、確定した線の指を離すまで
                        "n_points": int(len(pts)), "points_per_s": float(len(pts) / stroke_s) if stroke_s > 0 else None,
                        "max_gap_s": float(gaps.max()) if len(gaps) else None,
                        "kana_per_s": float(len(reading) / stroke_s) if stroke_s > 0 else None,
                        "kana_per_s_total": float(len(reading) / total_s) if total_s > 0 else None})
            rec.update(line_check(pts, reading))
        rec["first_real_line_ok"] = bool(rec["first_try_real"] and rec["line_ok"])
        out.append(rec)
    return out


def broken_lines(session: dict) -> list[dict]:
    """途中で終わった線（やり直しの理由が cut か、中断）で、点が 2 つ以上あるもの：どこまで進んでいたか、終点のキーと速さ。"""
    import onestroke as osk
    out = []
    for row in session["data"]["attempts"]:
        if row.get("phase") != "trial" or row["status"] != "retry" or kind_of(row) not in ("cut", "interrupt"):
            continue
        pts = np.asarray(row.get("points") or [], dtype=float)
        if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] < 3:
            continue
        pr = progress(pts, row["reading"])
        key, dist = osk._nearest_key(pts[-1, :2])
        out.append({"id": str(row["sentence_id"]), "attempt": int(row["attempt"]), "reason": str(row.get("reason", "")), "n_points": int(len(pts)),
                    "end_key": key, "end_dist": float(dist), "speed_ratio": float(osk._end_speed(pts) / max(osk._median_speed(pts), 1e-9)),
                    "seconds": float(pts[-1, 2] - pts[0, 2]), **pr})
    return out


def band_table(rows: list[dict]) -> list[dict]:
    out = []
    for band, label in BANDS + ((None, "合わせて"),):
        part = [r for r in rows if band is None or r["band"] == band]
        conf = [r for r in part if r["confirmed"]]
        first = Counter(r["first_kind"] for r in part)
        out.append({"band": band or "all", "label": label, "n": int(len(part)), "confirmed": int(len(conf)),
                    "first_try": int(sum(r["first_try"] for r in part)), "first_try_real": int(sum(r["first_try_real"] for r in part)),
                    "first_real_line_ok": int(sum(r["first_real_line_ok"] for r in part)),
                    "line_ok": int(sum(r["line_ok"] for r in conf)),
                    "retries": int(sum(len(r["reasons"]) for r in part)),
                    "first_kinds": {k: int(first.get(k, 0)) for k, _ in KINDS},
                    "first_kinds_other": int(sum(v for k, v in first.items() if k not in dict(KINDS))),
                    "stroke_s": med([r.get("stroke_s") for r in conf]), "total_s": med([r.get("total_s") for r in conf]),
                    "prep_s": med([r.get("prep_s") for r in conf]),
                    "kana_per_s": med([r.get("kana_per_s") for r in conf]), "kana_per_s_total": med([r.get("kana_per_s_total") for r in conf])})
    return out


def rule_of(first: dict, n: dict, blocker: str = "") -> tuple[str, str]:
    """計画書 6.3 の「順番 0 の判断の基準（仮）」に当てはめる。first・n は、長さ → 初回で確定した文の数・文の数。"""
    total = sum(first.values())
    weak = [label.split("（")[0] for b, label in BANDS if n[b] and first[b] <= WEAK_BAND]
    if blocker:
        return "incomplete", blocker
    if total >= 10:
        return "1", "12 文のうち 10 文以上を、初回で最後までなぞれた → 一筆を主にして進める" + (
            f"（ただし、{'・'.join(weak)}文は 4 文のうち {WEAK_BAND} 文以下）" if weak else "")
    if first["short"] + first["medium"] >= RULE2_SM:
        return "2", "短い文と中くらいの文はなぞれたが、長い文は初回で確定できなかった → 一筆を主にし、長さの上限を下げる"
    if first["short"] <= RULE3_SHORT:
        return "3", "短い文でも初回で確定できなかった → まず画面（キーの大きさ、端の届きやすさ）を直す"
    return "none", "どの目安にも、はっきりとは当てはまらない（数を見て決める）"


def verdict(rows: list[dict]) -> dict:
    """判断の目安。実質の数え方（主）と厳しい数え方の両方で当てはめる。決めるのは人で、これは目安。"""
    n = {b: sum(r["band"] == b for r in rows) for b, _ in BANDS}
    done = sum(r["confirmed"] for r in rows)
    complete = len(rows) == N_PLANNED and done == len(rows)
    blocker = "" if complete else (
        f"本番の文の数が {N_PLANNED} でない（{len(rows)} 文）ので、目安には当てはめない" if len(rows) != N_PLANNED and done == len(rows) else
        "確定していない文がある（途中までの記録）ので、目安には当てはめない（上の数は、終えた所までの参考）")
    out = {"complete": bool(complete), "n": {**{b: int(v) for b, v in n.items()}, "all": int(len(rows))}, "confirmed": int(done)}
    for name, key in (("real", "first_try_real"), ("strict", "first_try"), ("line", "first_real_line_ok")):
        first = {b: sum(r[key] for r in rows if r["band"] == b) for b, _ in BANDS}
        rule, text = rule_of(first, n, blocker)
        lo, hi = ev.wilson(sum(first.values()), len(rows))
        out[name] = {"rule": rule, "text": text, "first": {**{b: int(v) for b, v in first.items()}, "all": int(sum(first.values()))}, "ci": [lo, hi]}
    out["same"] = bool(out["real"]["text"] == out["strict"]["text"] == out["line"]["text"])
    alls = [out[k]["first"]["all"] for k in ("real", "strict", "line")]
    out["spread"] = int(max(alls) - min(alls))
    out["n_skipped_sentences"] = int(sum(r["n_skipped"] > 0 for r in rows))
    out["n_interrupt_counted"] = int(sum(r["n_interrupt_counted"] > 0 for r in rows))
    not_first = Counter(r["first_kind_real"] for r in rows if not r["first_try_real"])
    out["not_first_real"] = dict(sorted(not_first.items()))
    return out


def summarize(session: dict) -> dict:
    """試し 1 つのまとめ（モデルを使わない）。"""
    import onestroke as osk
    from feats import featurize
    data = session["data"]
    its = osk.load_pilot([session["file"]])                    # 形の検査を先にする（確定した線の点・時刻など。違えば ValueError）
    rows = sentence_rows(session)
    unknown = sorted({r["band"] for r in rows} - {b for b, _ in BANDS})
    if unknown:
        raise ValueError(f"知らない長さの帯（length_group）: {unknown}")
    frames = {it["id"]: [int(len(featurize(s))) for s in it["strokes"]] for it in its}
    pauses = {x["id"]: x for x in osk.pilot_pause_stats(its)}
    for r in rows:
        f = frames.get(r["id"]) or []
        r["frames"] = f
        r["over_256"] = bool(f and max(f) > 256)             # 今の読み取り部（enc_en_mix_rw）が学習で見た長さの上限
        r["over_1024"] = bool(f and max(f) > osk.OS_MAX_FRAMES)
        p = pauses.get(r["id"])
        r["n_pauses"] = int(p["n_pauses"]) if p else None
        r["n_pauses_near_double"] = int(p["n_near_double"]) if p else None
    trial = [a for a in data["attempts"] if a.get("phase") == "trial"]
    note = data.get("note") if isinstance(data.get("note"), dict) else {}
    dev = note.get("device") if isinstance(note.get("device"), dict) else {}
    ua = str(dev.get("ua", ""))
    family = "iPhone" if "iPhone" in ua else "iPad" if "iPad" in ua else "Android" if "Android" in ua else "Mac" if "Macintosh" in ua else ("不明" if not ua else "その他")
    return {"file": session["file"], "sha256": session["sha256"], "dropped": session.get("dropped", []),
            "session_id": data["session_id"], "pid": str(data.get("pid") or ""),
            "completed": bool(data.get("completed")), "n_attempts_all": int(len(data["attempts"])), "n_attempts_trial": int(len(trial)),
            "finger": str(note.get("finger", "")), "device": {"family": family, "screen": dev.get("screen"), "dpr": dev.get("dpr")},
            "pointer_types": dict(Counter(str(a.get("pointer_type", "")) for a in trial)),
            "key_w": sorted({round(float(a["canvas"]["keyW"]), 2) for a in trial}),
            "retry_reasons": dict(sorted(Counter(str(a.get("reason", "")) for a in trial if a["status"] == "retry").items())),
            "bands": band_table(rows), "verdict": verdict(rows), "sentences": rows, "broken": broken_lines(session)}


# ---------------------------------------------------------------- モデルの読み

def enc_greedy(model, device, strokes: list[np.ndarray], reading: str) -> dict:
    """読み取り部だけ：確定した線の greedy の綴りと、読みの綴り（混ぜた綴りも含めて、いちばん近いもの）との編集の数。"""
    import torch
    from encoder import greedy
    from feats import featurize
    from swipe_llm import pad_feats
    x, lens = pad_feats([featurize(s) for s in strokes])
    with torch.no_grad():
        lp, ol = model.encoder(x.to(device), lens.to(device))
    lp = lp.float().cpu()
    pred = "".join(greedy(lp[j], int(ol[j])) for j in range(len(strokes)))
    e, gold = min((ev.edit_distance(pred, g), g) for g in spellings(reading))
    return {"greedy": pred, "gold_keys": gold, "edit": int(e), "n_keys": int(len(gold)), "exact": bool(pred == gold)}


def read_with_models(paths: list[str], specs: dict, device: str, log) -> dict:
    """記録（試しごとに 1 ファイル）を、モデルごとに読ませる。返り値は、モデルの名前 → 設定と、文ごとの行。"""
    import gc
    import torch
    import onestroke as osk
    from eval_decode import run as decode_run
    its = osk.load_pilot([Path(p) for p in paths])
    out = {}
    for name, res_path in specs.items():
        res = ev.load_json(res_path)
        if res.get("schema") != ev.EVAL_SCHEMA or res.get("kind") != "run":
            raise ev.Stop(f"{res_path}: 実験 1 の評価の結果（os1_eval_*.json）ではない")
        a, beams = float(res["alpha"]["one"]["chosen"]), int(res["settings"]["beams"])
        args = argparse.Namespace(ckpt=res["ckpt"]["path"], encoder=res["encoder"]["path"] if res["encoder"].get("swapped") else "")
        model, tok, rec = ev.load_model(args, device)
        for what in ("ckpt", "encoder"):
            if rec[what]["sha256"] != res[what]["sha256"]:
                raise ev.Stop(f"{name}: {what} のファイルが、実験 1 の結果の記録と違う（今 {rec[what]['sha256'][:12]}…、記録 {res[what]['sha256'][:12]}…）")
        log(f"{name}: 重み {Path(rec['ckpt']['path']).name}、読み取り部 {Path(rec['encoder']['path']).name}、一筆の α={a}、ビーム幅 {beams}")
        pl = ev.run_pilot(osk, model, tok, device, paths, a, beams, decode_run)
        enc = {(it.get("session_id"), it["id"]): enc_greedy(model, device, it["strokes"], it["reading"]) for it in its if it["strokes"]}
        for r in pl["rows"]:
            r["enc"] = enc.get((r.get("session_id"), r["id"]))
        log(f"{name}: 確定した線で読みが合った {pl['n_read_ok']}/{pl['n_confirmed']}")
        out[name] = {"name": name, "label": MODEL_LABEL.get(name, name), "from": str(res_path), "ckpt": rec["ckpt"], "encoder": rec["encoder"],
                     "alpha": a, "beams": beams, "rows": pl["rows"],
                     "n_surface_in_train": pl["n_surface_in_train"], "n_reading_in_train": pl["n_reading_in_train"]}
        del model, tok
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    return out


def model_counts(rows: list[dict], sents: dict) -> dict:
    """ある試しの、あるモデルの数。sents は、文の id → sentence_rows の記録（初回の数え方に使う）。"""
    conf = [r for r in rows if r["confirmed"]]
    retry = [r for r in conf if not sents[r["id"]]["first_try_real"]]
    return {"n_items": int(len(rows)), "n_confirmed": int(len(conf)),
            "read_ok": int(sum(r["read"] for r in conf)), "surf_ok": int(sum(r["surf"] for r in conf)),
            "first_real_read_ok": int(sum(sents[r["id"]]["first_try_real"] and r["read"] for r in conf)),
            "first_strict_read_ok": int(sum(sents[r["id"]]["first_try"] and r["read"] for r in conf)),
            "n_retry_confirmed": int(len(retry)), "retry_read_ok": int(sum(r["read"] for r in retry)),
            "edit": int(sum(r["edit"] for r in conf)), "n_gold": int(sum(r["n_gold"] for r in conf)),
            "enc_exact": int(sum(r["enc"]["exact"] for r in conf if r.get("enc"))),
            "enc_edit": int(sum(r["enc"]["edit"] for r in conf if r.get("enc"))), "enc_keys": int(sum(r["enc"]["n_keys"] for r in conf if r.get("enc"))),
            "n_over_cap": int(sum(bool(r.get("over_cap")) for r in conf)), "n_ctx_over": int(sum(bool(r.get("ctx_over")) for r in conf))}


def attach_counts(models: dict, summaries: list[dict]) -> None:
    """モデルごとに、試しごとの数（by_session）と、最初のモデルとの入れ替わり（+a／−b）を足す。"""
    base_name = next(iter(models), None)
    for name, m in models.items():
        m["by_session"] = {}
        for s in summaries:
            sents = {r["id"]: r for r in s["sentences"]}
            rows = [r for r in m["rows"] if r.get("session_id") == s["session_id"]]
            c = model_counts(rows, sents)
            if name != base_name:
                base = {r["id"]: r for r in models[base_name]["rows"] if r.get("session_id") == s["session_id"]}
                up = sum(bool(r["confirmed"] and r["read"] and not base[r["id"]]["read"]) for r in rows)
                down = sum(bool(r["confirmed"] and base[r["id"]]["read"] and not r["read"]) for r in rows)
                c["vs_base"] = {"base": base_name, "up": int(up), "down": int(down), "p": float(ev.sign_test(up, down))}
            m["by_session"][s["session_id"]] = c


# ---------------------------------------------------------------- 同じ 12 文の、合成の一筆（比べる相手）

def page_stimuli(page: Path) -> list[list[str]]:
    """試しの画面に書いてある文（[id, 長さ, 表記, 読み] の並び。練習も含む）。"""
    m = re.search(r'<script type="application/json" id="stimuli">\s*(.*?)\s*</script>', Path(page).read_text(encoding="utf-8"), re.S)
    if not m:
        raise ev.Stop(f"{page}: 文の並び（stimuli）が見つからない")
    return json.loads(m.group(1))


def synth_session(stimuli: list, k: int, seed: int = SYNTH_SEED) -> dict:
    """試しの記録と同じ形の JSON を、合成の一筆（実験 1 の one と同じ作り方：なぞり方の癖 → 綴りの方式 → 速さの揺らし → synth_stroke）で作る。"""
    import onestroke as osk
    rng = np.random.default_rng([seed, k])
    attempts, t = [], 0.0
    for sid, band, surf, read in stimuli:
        style = osk.random_style(rng)
        sp = "hepburn" if rng.random() < 0.5 else "kunrei"
        st = dict(style, v0=style["v0"] * float(np.exp(rng.normal(0, 0.1))))
        traj = np.asarray(osk.synth_stroke(osk.kana_to_romaji(read, sp), osk.POS, rng, dwell=osk.DwellConfig(), **st), dtype=float)
        tt = traj[:, 2] - traj[0, 2]
        pts, last = [], -1.0
        for (x, y, _), s in zip(traj, tt):                      # 画面と同じ丸め。丸めたあとで時刻が増えない点は捨てる（画面と同じ規則）
            s = round(float(s), 6)
            if s > last:
                pts.append([round(float(x), 4), round(float(y), 4), s])
                last = s
        start = t + 1.0
        end = start + pts[-1][2]
        t = end + 0.5
        attempts.append({"sentence_id": sid, "phase": "practice" if band == "practice" else "trial", "length_group": band, "surface": surf, "reading": read,
                         "attempt": 1, "pointer_type": "synthetic", "points": pts,
                         "canvas": {"layout": "qwerty-v1", "cols": 10.5, "aspect": 1.35, "cssW": 420.0, "cssH": 162.0, "keyW": 40.0, "keyH": 54.0},
                         "start_s": round(start, 6), "end_s": round(end, 6), "decision_s": round(t, 6), "end_type": "up", "status": "accepted", "reason": "",
                         "spelling": sp})
    return {"schema": "nazori-one-stroke-v1", "session_id": f"{k:016x}", "pid": "", "layout": "qwerty-v1", "completed": True, "attempts": attempts,
            "note": {"finger": "", "synthetic": True, "seed": [int(seed), int(k)]}}


def run_synth(n: int, page: Path, specs: dict, device: str, log) -> dict:
    stimuli = page_stimuli(page)
    trial = [s for s in stimuli if s[1] != "practice"]
    with tempfile.TemporaryDirectory(prefix="os1_pilot_synth_") as d:
        paths = []
        for k in range(n):
            p = Path(d) / f"nazori-pilot-{k:016x}.json"
            p.write_text(json.dumps(synth_session(stimuli, k), ensure_ascii=False), encoding="utf-8")
            paths.append(str(p))
        models = read_with_models(paths, specs, device, log)
    out = {}
    for name, m in models.items():
        per_seed = [int(sum(r["read"] for r in m["rows"] if r["session_id"] == f"{k:016x}")) for k in range(n)]
        per_sent = {s[0]: int(sum(r["read"] for r in m["rows"] if r["id"] == s[0])) for s in trial}
        enc_exact = int(sum(r["enc"]["exact"] for r in m["rows"] if r.get("enc")))
        out[name] = {"name": name, "label": m["label"], "alpha": m["alpha"], "beams": m["beams"], "from": m["from"], "ckpt": m["ckpt"], "encoder": m["encoder"],
                     "per_seed": per_seed, "total": int(sum(per_seed)), "n": int(n * len(trial)), "per_sentence": per_sent, "enc_exact": enc_exact,
                     "surf_total": int(sum(r["surf"] for r in m["rows"])), "edit": int(sum(r["edit"] for r in m["rows"])), "n_gold": int(sum(r["n_gold"] for r in m["rows"]))}
    return {"n_seeds": int(n), "seed": SYNTH_SEED, "page": str(page), "page_sha256": runlog.sha256_file(page),
            "stimuli": [{"id": s[0], "band": s[1], "surface": s[2], "reading": s[3]} for s in trial], "models": out}


def load_synth_ref(path: str, want: set, log) -> dict | None:
    """比べる相手（--synth の結果）。none なら使わない。
    空なら、results/onestroke/os1_pilot_synth*.json のうち、記録の文（id と読み）を全部含むものを探して使う（回数の多いものを優先）。
    場所を渡したときは、その結果を使う（文が記録と違えば使わない）。"""
    if path.strip().lower() == "none":
        return None
    if path:
        paths = [Path(path)]
        if not paths[0].is_file():
            raise ev.Stop(f"--synth_ref のファイルがない: {paths[0]}")
    else:
        paths = sorted(OUT_DEFAULT.glob("os1_pilot_synth*.json"))          # 既定の場所（--out_dir によらない）
    best = None
    for p in paths:
        res = ev.load_json(p)
        if res.get("schema") != PILOT_EVAL_SCHEMA or res.get("kind") != "synth":
            if path:
                raise ev.Stop(f"{p}: --synth の結果ではない")
            continue
        have = {(st["id"], st["reading"]) for st in res["synth"]["stimuli"]}
        if not want <= have:
            if path:
                log(f"比べる相手（{p.name}）の文が、この記録の文と違うので使わない")
            continue
        if best is None or res["synth"]["n_seeds"] > best[1]["synth"]["n_seeds"]:
            best = (p, res)
    if best is None:
        if not path:
            log("比べる相手（同じ文の合成。--synth の結果）が見つからないので、右の列は空にする")
        return None
    p, res = best
    log(f"比べる相手（同じ文の合成 {res['synth']['n_seeds']} 回ぶん）: {p.name}")
    return {"file": str(p), **res["synth"]}


# ---------------------------------------------------------------- 書き出す

def sec(v, d: int = 1) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def pct_range(ci) -> str:
    return "—" if not ci or ci[0] is None else f"{ci[0]:.0%}〜{ci[1]:.0%}"


def table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


SYNTH_MIN_SEEDS = 5                                  # これより少ない回数の合成では、最小〜最大を出さない


def synth_same(r: dict, m: dict) -> bool:
    """比べる相手（合成）の、あるモデルの結果が、今回読ませたモデルと同じ重み・読み取り部・α・ビーム幅で作られたか。"""
    return (r.get("ckpt", {}).get("sha256") == m["ckpt"]["sha256"] and r.get("encoder", {}).get("sha256") == m["encoder"]["sha256"]
            and float(r.get("alpha", -1)) == float(m["alpha"]) and int(r.get("beams", -1)) == int(m["beams"]))


def synth_cell(ref: dict | None, name: str, model: dict) -> str:
    if not ref or name not in ref["models"]:
        return "—"
    r = ref["models"][name]
    if not synth_same(r, model):
        return "—（重みか設定が違う）"
    k = len(ref["stimuli"])
    rng = f"、{min(r['per_seed'])}〜{max(r['per_seed'])}" if ref["n_seeds"] >= SYNTH_MIN_SEEDS else ""
    return f"平均 {r['total'] / ref['n_seeds']:.1f}／{k}（{ref['n_seeds']} 回ぶん{rng}）"


def session_md(s: dict, many: bool) -> list[str]:
    v = s["verdict"]
    ptr = "、".join(f"{k or '不明'} {n} 回" for k, n in s["pointer_types"].items()) or "なし"
    dev = s["device"]
    L = [f"## 記録 {s['session_id'][:8]}…（参加者 {s['pid'] or '（ID なし）'}、{'最後まで終えた' if s['completed'] else '途中まで'}）", "",
         f"- ファイル: `{Path(s['file']).name}`。本番のなぞり {s['n_attempts_trial']} 回（{ptr}）。",
         f"- なぞった指: {FINGER.get(s['finger'], s['finger'])}。端末: {dev['family']}"
         + (f"（画面 {dev['screen'][0]}×{dev['screen'][1]}）" if isinstance(dev.get("screen"), list) and len(dev["screen"]) == 2 else "")
         + f"。キーの幅 {'・'.join(str(k) for k in s['key_w']) or '—'} px（試しの画面のキーは、これまでの収集画面より 5〜6% 大きい）。"]
    if s["dropped"]:
        L.append(f"- 同じ試しのファイルが複数あったので、上の 1 つだけを使った（使わなかった: {', '.join('`' + Path(d).name + '`' for d in s['dropped'])}）。")
    if set(s["pointer_types"]) - {"touch"}:
        L.append("- **注意：指（touch）ではない入力が混ざっている。** マウスやペンや合成の記録は、指のなぞりの結果としては使わない。")
    if not s["pid"]:
        L.append("- **注意：参加者 ID が入っていない。** だれの記録かを、別に書き残す。")
    if len(s["key_w"]) > 1:
        L.append("- **注意：途中でキーの大きさが変わっている**（画面の回転や、表示の大きさの変更）。")
    L += ["", "### 最後までなぞれたか", ""]
    L += table(["長さ", "文", "確定", "初回で確定（実質）", "うち線でも確かめられた", "初回で確定（厳しい）", "やり直し（回）",
                "確定した線の時間（秒）", "やり直しも入れた時間（秒）", "準備の時間（秒）", "速さ：確定した線（かな／秒）", "速さ：やり直しも入れて（かな／秒）"],
               [[b["label"], b["n"], b["confirmed"], b["first_try_real"], b["first_real_line_ok"], b["first_try"], b["retries"], sec(b["stroke_s"]), sec(b["total_s"]),
                 sec(b["prep_s"]), sec(b["kana_per_s"], 2), sec(b["kana_per_s_total"], 2)] for b in s["bands"]])
    L += ["", "- 時間と速さは、確定した文の中央値。「実質」は、短すぎる接触と中断を飛ばした、最初の本当のなぞりで数える。「厳しい」は、1 回目の記録そのもので数える。",
          "- 「準備の時間」は、前の文の確定から、指を置くまで（一筆では、読みを確かめる時間がここに入る）。", "",
          "1 回目の記録の結果（文の数）", ""]
    L += table(["長さ"] + [label for _, label in KINDS] + ["その他"],
               [[b["label"]] + [b["first_kinds"][k] for k, _ in KINDS] + [b["first_kinds_other"]] for b in s["bands"]])
    rr = "、".join(f"{k} {n} 回" for k, n in s["retry_reasons"].items()) or "なし"
    L += ["", f"- やり直しの理由（延べ）: {rr}。（cut＝途中で離れた、manual＝ほかの理由、too_short＝短すぎる接触、{'・'.join(INTERRUPTS)}＝中断）", "",
          "### 計画書 6.3 の目安（仮）に当てはめると", ""]
    real, strict, line = v["real"], v["strict"], v["line"]
    nf = "、".join(f"{dict(KINDS).get(k, k)} {n} 文" for k, n in v["not_first_real"].items()) or "なし"
    L += [f"- **初回で確定（実質）：{real['first']['all']}／{v['n']['all']} 文**（短 {real['first']['short']}・中 {real['first']['medium']}・長 {real['first']['long']}。"
          f"95% 区間 {pct_range(real['ci'])}）。初回で確定しなかった文の内訳: {nf}。",
          f"- 目安：{real['text']}",
          f"- うち線でも確かめられた数：{line['first']['all']}／{v['n']['all']} 文 → {line['text'] if line['text'] != real['text'] else '目安は同じ'}",
          f"- 厳しい数え方：{strict['first']['all']}／{v['n']['all']} 文 → {strict['text'] if strict['text'] != real['text'] else '目安は同じ'}",
          f"- 実質の数え方で飛ばした記録（短すぎる接触と、{SKIP_PATH:g} キー幅も進まないうちの中断）がある文：{v['n_skipped_sentences']} 文。"
          f"進んでから中断された線がある文：{v['n_interrupt_counted']} 文（本当のなぞりとして数えた）。"]
    if not v["same"]:
        L.append(f"- **注意：数え方で目安が変わる**（数え方の間で、初回で確定した文の数に最大 {v['spread']} 文の差）。")
    L += [f"- 12 文・1 人では粗い：10／12 と 8／12 の違いは、偶然でも起きる（区間が広く重なる）。目安 2・3 と注意に使った数（短＋中で {RULE2_SM}／8 以上、短い文 {RULE3_SHORT}／4 以下、"
          f"4 文のうち {WEAK_BAND} 文以下）は、計画書にはなく、プログラムが仮に置いた。7〜10 文のときにどうするかは、まだ決めていない（計画書 6.3 の基準も仮）。"
          "13〜16 かなの文はないので、長さの上限を「16 かなまで」とは、この試しからは決められない。", "",
          "### 文ごと", ""]
    rows = []
    mark = {"ok": "○", "check": "△", "bad": "⚠"}
    for r in s["sentences"]:
        how = "→".join(dict(KINDS).get(k, k) for k in r["kinds"])
        if r["confirmed"]:
            fr = "・".join(str(f) for f in r["frames"]) + ("（>1024）" if r["over_1024"] else "（>256）" if r["over_256"] else "")
            ps = "—" if r["n_pauses"] is None else f"{r['n_pauses']}（{r['n_pauses_near_double']}）"
            rows.append([r["id"], r["surface"], r["n_kana"], how, sec(r["prep_s"]), sec(r["stroke_s"]), sec(r["total_s"]), r["n_points"], sec(r["points_per_s"], 0),
                         f"{mark[r['line_level']]} {r['cover']:.2f}", sec(r["path_ratio"], 2), f"{r['start_dist']:.1f}／{r['end_dist']:.1f}", fr, ps])
        else:
            rows.append([r["id"], r["surface"], r["n_kana"], how, sec(r["prep_s"]), "確定なし", "—", "—", "—", "—", "—", "—", "—", "—"])
    L += table(["文", "表記", "かな", "なぞりの経過", "準備（秒）", "線の時間（秒）", "やり直しも入れた時間（秒）", "点の数", "点／秒", "通り方", "道のり÷理想", "始点／終点のずれ",
                "フレーム", "止まり（うち重なる文字の近く）"], rows)
    L += ["", f"- 「通り方」は、綴りのキーを順番どおりに線の上の点に割り当てたとき、いちばん遠いキーまでの距離（キー幅）。○＝{COVER_OK} 以下で、道のり÷理想も {RATIO_MIN} 以上（線でも確かめられた）。"
          f"⚠＝{COVER_BAD} を超える、道のり÷理想が {RATIO_BAD} 未満、または始点・終点が {END_TOL} キー幅より遠い（最後まで届いていない疑い）。△＝その間（線を見て確かめる）。"
          "キーを順に全部通っていれば（○の条件）、最後のキーのあとに指が流れて終点が離れていても ○ にする。",
          "- 「フレーム」は、モデルに入る長さ。今の読み取り部は、学習で 256 までしか見ていない（新しい読み取り部は 1,024 まで）。",
          "- 「止まり」は、道のり 0.25 キーごとの点で、次の点までの時間が、その線の中央値の 3 倍以上の所。角で遅くなるだけでも数え、合成の線でも 1 本に 6〜43 個出る。"
          "「重なる文字の近く」は、その文字のキーの近くというだけで、重なる所で止まった証拠ではない。P01 は研究の目的を知っているので、止まり方が自然とは限らない。",
          "- 通り方で分からないこと：最後の 1〜2 キーが手前の線に近い文（12 文では L03 の「…にいく」）で、最後を残して止めた線と、途中の 1 かなの抜けは、"
          "通り方では見分けにくい（合成では、L03 の最後の 1〜2 かなを残した線の約半分、途中の 1 かなを飛ばした線の約 1 割が ○ になった）。モデルを使う実行では、読み取り部だけの綴りでも確かめる。"]
    if s["broken"]:
        L += ["", "### 途中で終わった線（やり直しの理由が cut か、中断）", ""]
        L += table(["文", "何回目", "理由", "時間（秒）", "進んだ所（綴り）", "残り", "進んだ割合", "終点に近いキー", "終点の速さ÷中央値"],
                   [[c["id"], c["attempt"], c["reason"], sec(c["seconds"]), f"`{c['done'] or '（なし）'}`", f"`{c['rest'] or '（なし）'}`", f"{c['n_done']}／{c['n_keys']}",
                     f"{c['end_key']}（{c['end_dist']:.2f}）", f"{c['speed_ratio']:.2f}"] for c in s["broken"]])
        L += ["", f"- 「進んだ所」は、綴り（同じキーの連続は 1 つに縮めた）の先頭から、{COVER_OK} キー幅以内で順に通れた所まで。"
              "1 キーほど多く出ることがある。初めの方のキーを大きく外した線では少なく出るので、終点に近いキーの列と合わせて見る。"]
    L.append("")
    return L


def models_md(res: dict) -> list[str]:
    models, ref, sessions = res["models"], res.get("synth_ref"), res["sessions"]
    many = len(sessions) > 1
    base_name = next(iter(models))
    L = ["## モデルの読み", "",
         "- 重み・読み取り部・α は、実験 1 の結果に書いてあるものをそのまま使った（ここでは何も選び直していない）。",
         "- 「初回で確定して読みも合った」の分母は、出題した文の数（確定しなかった文・初回でない文は、失敗に数える）。初回は、実質の数え方。",
         "- **比べる相手は、同じ 12 文の合成の一筆**（右の列）。実験 1 の割合（最小対の文で 41.5% など）とは、文が違うので比べない。"
         + ("" if ref else "今回は、合成の結果（--synth）がないので、右の列は空。"), ""]
    for s in sessions:
        if many:
            L += [f"### 記録 {s['session_id'][:8]}…（参加者 {s['pid'] or 'ID なし'}）", ""]
        rows = []
        for n, m in models.items():
            c = m["by_session"][s["session_id"]]
            vs = c.get("vs_base")
            rows.append([f"{m['label']}（{n}）", m["alpha"], f"{c['read_ok']}／{c['n_confirmed']}", f"{c['first_real_read_ok']}／{c['n_items']}",
                         f"{c['retry_read_ok']}／{c['n_retry_confirmed']}", f"{c['surf_ok']}／{c['n_confirmed']}", f"{c['edit']}／{c['n_gold']}",
                         f"{c['enc_exact']}／{c['n_confirmed']}", f"{c['enc_edit']}／{c['enc_keys']}",
                         "—" if not vs else f"+{vs['up']}／−{vs['down']}（p={vs['p']:.2f}）", synth_cell(ref, n, m)])
        L += table(["モデル", "α", "確定した線で読みが合った", "初回で確定して読みも合った", "やり直して確定した線で読みが合った", "文（漢字かな）も合った", "読みの誤り（文字）",
                    "読み取り部だけ：綴りが完全に合った", "読み取り部だけ：綴りの誤り（文字）", f"{base_name} との入れ替わり", "同じ文の合成で読みが合った数"], rows)
        L.append("")
    first = models[base_name]
    L += [f"- 「{base_name} との入れ替わり」は、+（そのモデルだけ読めた文）／−（{base_name} だけ読めた文）。12 文では、6 対 0 でないと差とは言えない（p=0.031。5 対 0 は p=0.063）。",
          f"- 学習の文との重なり: 表記が同じ文 {first['n_surface_in_train']}、読みが同じ文 {first['n_reading_in_train']}。"]
    if ref:
        L.append(f"- 合成は、同じ文を、なぞり方を変えて {ref['n_seeds']} 回ぶん作ったもの（実験 1 の一筆と同じ作り方）。かっこの中は、1 回ぶん（{len(ref['stimuli'])} 文）での最小〜最大"
                 f"（{SYNTH_MIN_SEEDS} 回ぶん未満なら出さない）。目安として、本物の線の数がこの範囲の下の端より低ければ「合成より読めていない」と見る"
                 "（ただし、合成どうしでも、たまたまそうなることが 1 割ほどある）。重みか設定が違うモデルは、比べない（—）。")
    L += ["", "### 文ごとの読み（✓＝読みが合った。合わなければ、出した読み）", ""]
    keys = [(r.get("session_id"), r["id"]) for r in first["rows"]]
    sent = {(s["session_id"], r["id"]): r for s in sessions for r in s["sentences"]}
    body = []
    for k in keys:
        cells, base = [], None
        for m in models.values():
            r = next(x for x in m["rows"] if (x.get("session_id"), x["id"]) == k)
            base = base or r
            cells.append("確定なし" if not r["confirmed"] else "✓" if r["read"] else (r["pred_r"] or "（読めず）"))
        sr = sent.get(k, {})
        body.append([f"{k[1]}（{str(k[0])[:4]}）" if many else k[1], base["gold_r"], "○" if sr.get("first_try_real") else "×",
                     {"ok": "○", "check": "△", "bad": "⚠"}.get(sr.get("line_level"), "—")] + cells)
    L += table(["文", "正解の読み", "初回で確定", "線"] + list(models), body)
    L += ["", "### 文ごとの、読み取り部だけの綴り（✓＝完全に合った。合わなければ、greedy の綴りと編集の数）", ""]
    body = []
    for k in keys:
        cells, golds = [], []
        for m in models.values():
            r = next(x for x in m["rows"] if (x.get("session_id"), x["id"]) == k)
            e = r.get("enc")
            if e:
                golds.append(e["gold_keys"])
            cells.append("—" if not e else "✓" if e["exact"] else f"{e['greedy']}（{e['edit']}）")
        gold = " ／ ".join(dict.fromkeys(golds)) or "—"
        body.append([f"{k[1]}（{str(k[0])[:4]}）" if many else k[1], gold] + cells)
    L += table(["文", "読みの綴り（いちばん近いもの）"] + list(models), body)
    L += ["", "- 綴りは、文の中でヘボン式と訓令式を混ぜてもよいとして、いちばん近いものと比べた。「ん」を n と nn のどちらで打つかは区別していない（規則どおりの方と比べる）。"]
    if ref:
        L += ["", f"### 文ごとの、合成で読みが合った回数（{ref['n_seeds']} 回のうち）", ""]
        names = [n for n in models if n in ref["models"] and synth_same(ref["models"][n], models[n])]
        L += table(["文", "表記"] + names, [[st["id"], st["surface"]] + [ref["models"][n]["per_sentence"].get(st["id"], "—") for n in names] for st in ref["stimuli"]])
    L.append("")
    return L


def report_md(res: dict) -> str:
    n_s = len(res["sessions"])
    L = [f"# 一筆の試し（実験 0）のまとめ：{res['tag']}", "",
         f"- 作った日時: {res['created']}。練習の 2 文は数えていない。数は文の数（割合では比べない）。", ""]
    pids = Counter(s["pid"] for s in res["sessions"] if s["pid"])
    dup = [p for p, c in pids.items() if c > 1]
    if dup:
        L += [f"- **注意：同じ参加者（{'・'.join(dup)}）の試しが複数ある。** 2 回目からは、一度見た文をなぞっているので、「初回」は本当の初回ではない。どの試しを使うかを決めてから読む。", ""]
    for s in res["sessions"]:
        L += session_md(s, n_s > 1)
    if res.get("models"):
        L += models_md(res)
    L += ["## 読み方の注意", "",
          "- 12 文は、画面と操作を確かめるための例文。学習にも、最後の評価にも使わない。",
          f"- 試し {n_s} 回（本番の文の数: {'・'.join(str(len(s['sentences'])) for s in res['sessions'])}）の結果。人による違い、慣れ、文による違いは、この記録では分けられない。"
          "文の順番は固定で、練習は短い 2 文だけ。",
          "- 「初回で確定」は本人の申告。線が本当に最後まで届いているかは、「通り方」と、読み取り部だけの綴りで確かめる。通り方の基準は、P01 の文節ごとのなぞりで決めた値で、一筆の長い線では確かめていない。",
          "- 12 文は、長い文ほど「同じキーが続く所」が多い（短い文は 4 文のうち 1 文、中くらいは 3 文、長い文は 4 文）。長い文の成績が低くても、長さのせいか、連続のせいかは分けられない。",
          "- 時間を、文節ごとの入力（文章モード。最初のなぞりの開始から最後のなぞりの終わりまで）と比べるときは、"
          "準備の時間＋最初に指を置いてから確定した線の指を離すまで（.json の to_lift_s）で比べる。文も指示も違うので、参考にとどめる。", ""]
    return "\n".join(L)


def synth_md(res: dict) -> str:
    sy = res["synth"]
    k = len(sy["stimuli"])
    L = [f"# 同じ 12 文の、合成の一筆（比べる相手）：{res['tag']}", "",
         f"- 作った日時: {res['created']}。試しの画面の本番 {k} 文を、合成の一筆（実験 1 の one と同じ作り方）で {sy['n_seeds']} 回ぶん作り、実験 1 の各条件のモデルに読ませた。",
         "- 本物の指の線ではない。試しの結果と比べるための数。重み・読み取り部・α は、実験 1 の結果に書いてあるものをそのまま使った。", ""]
    L += table(["モデル", "α", f"読みが合った（{sy['n_seeds']} 回 × {k} 文）", f"1 回ぶん（{k} 文）での平均", "最小〜最大", "文（漢字かな）も合った", "読みの誤り（文字）", "読み取り部だけ：綴りが完全に合った"],
               [[f"{m['label']}（{n}）", m["alpha"], f"{m['total']}／{m['n']}", f"{m['total'] / sy['n_seeds']:.1f}", f"{min(m['per_seed'])}〜{max(m['per_seed'])}",
                 f"{m['surf_total']}／{m['n']}", f"{m['edit']}／{m['n_gold']}", f"{m['enc_exact']}／{m['n']}"] for n, m in sy["models"].items()])
    L += ["", f"### 文ごとの、読みが合った回数（{sy['n_seeds']} 回のうち）", ""]
    names = list(sy["models"])
    L += table(["文", "長さ", "表記"] + names, [[st["id"], st["band"], st["surface"]] + [sy["models"][n]["per_sentence"][st["id"]] for n in names] for st in sy["stimuli"]])
    L += ["", "- この 12 文は、実験 1 の測る文（最小対を含む文など）より易しい。実験 1 の割合と、この数を比べない。", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="試しの画面が保存した JSON（webapp/data_pilot/nazori-pilot-*.json）")
    ap.add_argument("--tag", required=True, help="出力の名前（os1_pilot_<名前>.json・.md）。英数字と _ . - だけ")
    ap.add_argument("--models", default=DEFAULT_MODELS, help="読ませるモデル（, で分ける。A・B0・Bllm・ctrl・Bboth・ctlnew、本物に近い合成の B0r・Breal、"
                    "または 名前=os1_eval_*.json の場所）。none なら使わない")
    ap.add_argument("--synth", type=int, default=0, help="記録を読む代わりに、同じ 12 文の合成の一筆を、この回数ぶん作って読ませる（比べる相手を作る）")
    ap.add_argument("--synth_ref", default="", help="比べる相手（--synth の結果の json）。空なら results/onestroke/os1_pilot_synth*.json から、記録と同じ文のものを探す。none なら使わない")
    ap.add_argument("--page", default=str(PAGE_DEFAULT), help="--synth で使う文の並びを読む、試しの画面")
    ap.add_argument("--evals_dir", default=str(OUT_DEFAULT), help="実験 1 の結果（os1_eval_*.json）のある場所")
    ap.add_argument("--out_dir", default=str(OUT_DEFAULT))
    ap.add_argument("--device", default="", help="空なら自動（mps → cuda → cpu）")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)   # noqa: E731
    try:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag):
            raise ev.Stop(f"--tag に使えるのは、英数字と _ . - だけ: {args.tag!r}")
        out_dir = Path(args.out_dir)
        jp, mp = out_dir / f"os1_pilot_{args.tag}.json", out_dir / f"os1_pilot_{args.tag}.md"
        for p in (jp, mp):
            if p.exists() and not args.overwrite:
                raise ev.Stop(f"同じ名前の出力がある: {p}（--tag を変えるか、--overwrite を付ける）")
        names = [] if args.models.strip().lower() in ("", "none") else ev.names(args.models)
        specs = {}
        for n in names:
            if "=" in n:                                   # 名前=評価の結果（os1_eval_*.json）の場所（VM の大きさの比較など。2026-12-14 追加）
                n, path = n.split("=", 1)
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", n):
                    raise ev.Stop(f"--models の名前に使えるのは、英数字と _ . - だけ: {n!r}")
                specs[n] = Path(path)
                continue
            if n not in DEFAULT_EVALS:
                raise ev.Stop(f"--models の名前が分からない: {n}（{'・'.join(DEFAULT_EVALS)} から選ぶか、名前=os1_eval_*.json の場所 で書く）")
            specs[n] = Path(args.evals_dir) / DEFAULT_EVALS[n]
        for n, p in specs.items():
            if not p.is_file():
                raise ev.Stop(f"{n} の実験 1 の結果がない: {p}")
        if bool(args.synth) == bool(args.files):
            raise ev.Stop("記録の JSON を渡すか、--synth <回数> を付けるか、どちらか一方にする")

        def pick_device() -> str:
            import torch
            return args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

        base = {"schema": PILOT_EVAL_SCHEMA, "tag": args.tag, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": [str(a) for a in sys.argv]}
        if args.synth:
            if args.synth < 1 or not specs:
                raise ev.Stop("--synth は 1 以上で、--models に 1 つ以上のモデルが要る")
            if not Path(args.page).is_file():
                raise ev.Stop(f"試しの画面がない: {args.page}")
            res = {**base, "kind": "synth", "synth": run_synth(args.synth, Path(args.page), specs, pick_device(), log)}
            md = synth_md(res)
        else:
            sessions = load_sessions(args.files, log)
            try:
                summaries = [summarize(s) for s in sessions]
            except (ValueError, LookupError, TypeError) as e:
                raise ev.Stop(f"記録を読めない（項目が欠けているか、形が違う）: {type(e).__name__}: {e}") from None
            for s in summaries:
                v = s["verdict"]
                log(f"記録 {s['session_id'][:8]}…（{s['pid'] or 'ID なし'}）: 初回で確定（実質）{v['real']['first']['all']}／{v['n']['all']} 文"
                    f"（短 {v['real']['first']['short']}・中 {v['real']['first']['medium']}・長 {v['real']['first']['long']}）、"
                    f"線でも確かめられた {v['line']['first']['all']}、厳しい数え方 {v['strict']['first']['all']}、やり直し {s['retry_reasons'] or 'なし'}")
            want = {(r["id"], r["reading"]) for s in summaries for r in s["sentences"]}
            ref = load_synth_ref(args.synth_ref, want, log)          # 文が同じものだけを、比べる相手にする
            models = {}
            if specs:
                models = read_with_models([s["file"] for s in sessions], specs, pick_device(), log)
                attach_counts(models, summaries)
                for n, m in models.items():
                    for s in summaries:
                        c = m["by_session"][s["session_id"]]
                        log(f"{n}（{s['session_id'][:8]}…）: 確定した線で読みが合った {c['read_ok']}/{c['n_confirmed']}、初回で確定して読みも合った {c['first_real_read_ok']}/{c['n_items']}")
            res = {**base, "kind": "real", "sessions": summaries, "models": models, "synth_ref": ref}
            try:
                md = report_md(res)
            except (ValueError, LookupError, TypeError) as e:
                raise ev.Stop(f"まとめを書けない（記録の形が違う）: {type(e).__name__}: {e}") from None
        res.update({"versions": runlog.versions(), "seconds": round(time.time() - t0, 1)})
        out_dir.mkdir(parents=True, exist_ok=True)
        runlog.write_json(jp, res, overwrite=bool(args.overwrite))
        mp.write_text(md, encoding="utf-8")
        log(f"書き出し: {jp}, {mp.name}")
        print()
        print(md)
        return 0
    except ev.Stop as e:
        ev.note(f"止まった: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
