"""続けてなぞる収集の記録をまとめる（2026-12-15）。

本人（P01）の「一文丸々だと、途中でミスると最初からやり直すのが面倒」を受けて作った、指を離しても文が終わらない収集
（webapp の server.py --collect_os --os_multi。画面は pilot/onestroke_collect_multi.html、記録の形式は nazori-one-stroke-v2）の記録を読む。
一筆の収集（v1）の記録は eval_pilot.py でまとめる（この道具は v1 を渡されると止まる）。

  python eval_multi.py ../webapp/data_onestroke/nazori-pilot-<session_id>.json … --tag P01m1
  python eval_multi.py … --tag P01m1 --models "small_ctx=results/projfix/os1_eval_lead_small_ctx.json,medium_ctx=…"

まとめるもの：
  ・文ごと：確定したか、確定した入力の線の本数、消した線、最初からやり直した回数、タップの線（ほとんど動いていない線）、
    中断された線（end_type が up でない）、時間（その文の最初の線に指を置いてから確定のボタンまで）、線の時間の合計、かな／秒。
  ・つなぎ目（確定した入力の、隣り合う 2 本の間）：前の線の終点と次の線の始点の距離（キー幅で数える）、それぞれに最も近いキー、
    同じキーに置き直したか、空いた時間。続け方を、モデルの学習の形（lift1＝次のキーから・lift1r＝離れたキーに置き直す）に合わせて決める材料。
  ・モデルの読み（--models）：eval_pilot.py と同じ読ませ方（重み・読み取り部・α は、実験 1 の評価の結果 os1_eval_*.json に書いてあるもの）。
    線の本数（1 本・2 本以上）で分けた数も出す。
出力は <out_dir>/multi_<tag>.json と .md（同じ名前があれば止まる。--overwrite で上書き）。
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_onestroke as ev  # noqa: E402  （torch は読み込まない）

SCHEMA_V2 = "nazori-one-stroke-v2"
SAME_PLACE = 0.5             # 前の線の終点と次の線の始点が、この距離（キー幅）より近ければ「同じ所に置き直した」と数える
OUT_SCHEMA = "nazori-multi-eval-v1"


def version_key(data: dict) -> tuple:
    return (len(data["attempts"]), int(data.get("rev") or 0), bool(data.get("completed")))


def raw_key(p_xy, layout: str) -> str:
    """記録の配置のままで、いちばん近いキー（本人が見ていた画面のキー）。iPhone の配置は、2 段目のキーの中心が学習の配置より 0.5 左にある。"""
    import onestroke as osk
    xy = osk.KEY_XY.astype(float).copy()
    if layout == osk.PILOT_LAYOUT_IPHONE:
        xy[np.isclose(xy[:, 1], 1.0), 0] -= 0.5
    d = np.linalg.norm(xy - np.asarray(p_xy, dtype=float)[None, :], axis=1)
    return osk.SYMBOLS[int(d.argmin())]


def load_raw(paths: list[Path]) -> list[tuple[Path, dict]]:
    """記録のファイルを読む。v2 でなければ止まる。同じ session_id のファイルが複数あれば、線の数・rev（操作のたびに増える番号）・最後まで終えたか、の順で
    新しい方だけを使う（load_pilot と同じ）。"""
    sessions: dict[str, tuple[Path, dict]] = {}
    for p in paths:
        if p.is_dir():
            raise ev.Stop(f"{p}: フォルダは読まない（ファイルの場所を渡す）")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema") != SCHEMA_V2 or data.get("layout") not in ("qwerty-v1", "iphone-ja-v1"):
            got = data.get("schema") if isinstance(data, dict) else type(data).__name__
            raise ev.Stop(f"{p.name}: 続けてなぞる収集の記録（{SCHEMA_V2}）ではない（{got}）。一筆の記録（v1）は eval_pilot.py でまとめる")
        sid = str(data["session_id"])
        if sid not in sessions or version_key(data) > version_key(sessions[sid][1]):
            sessions[sid] = (p, data)
    return list(sessions.values())


def sentence_rows(p: Path, data: dict) -> list[dict]:
    """1 つの記録 → 本番の文ごとの集計（座標は入れない）。"""
    layout = data["layout"]
    by: dict[str, list[dict]] = {}
    for row in data["attempts"]:
        if row.get("phase") == "trial":
            by.setdefault(str(row["sentence_id"]), []).append(row)
    out = []
    for sid, rows in by.items():
        acc = [r for r in rows if r["status"] == "accepted"]
        reading = rows[0]["reading"]
        rec = {"session_id": str(data["session_id"]), "file": p.name, "layout": layout, "id": sid, "band": rows[0]["length_group"],
               "surface": rows[0]["surface"], "reading": reading, "n_kana": int(len(reading)),
               "confirmed": bool(acc), "n_pieces": int(len(acc)), "n_lines": int(len(rows)),
               "n_undone": int(sum(r["status"] == "undone" and r.get("reason") == "undo" for r in rows)),                # 本人が消した線
               "n_auto": int(sum(r["status"] == "undone" and r.get("reason") != "undo" for r in rows)),                  # 画面が外した線（見た目だけのキー・跳ね返り）
               "first_deleted": any(r["status"] == "undone" and r.get("reason") == "undo" and int(r["piece"]) == 1 for r in rows),
               "reopened": bool(any(r.get("reopened") for r in rows)),
               "n_restart": int(max([int(r["entry"]) for r in rows]) - 1),
               "n_restart_lines": int(sum(r["status"] == "retry" for r in rows)),
               "n_tap": int(sum(bool(r.get("tap")) for r in acc)),
               "n_interrupted": int(sum(r.get("end_type") != "up" for r in acc)),
               "end_types": dict(Counter(str(r.get("end_type")) for r in acc)),
               "first_try": bool(acc) and all(int(r["entry"]) == 1 for r in acc)}
        rec["clean"] = bool(acc) and rec["n_undone"] == 0 and rec["n_restart"] == 0       # 一度も消さず、やり直さずに確定（v1 の「初回で確定」に当たる）
        if acc:
            t0 = float(min(r["start_s"] for r in rows))
            t_dec = float(max(r["decision_s"] for r in acc if r.get("decision_s") is not None))
            last_end = float(max(r["end_s"] for r in acc))
            rec["total_s"] = round(t_dec - t0, 3)
            rec["to_lift_s"] = round(last_end - t0, 3)                                     # 最後の線を離すまで（確定のボタンまでの待ちを除く）
            rec["wait_s"] = round(t_dec - last_end, 3)
            rec["stroke_s"] = round(float(sum(r["end_s"] - r["start_s"] for r in acc)), 3)
            rec["all_stroke_s"] = round(float(sum(r["end_s"] - r["start_s"] for r in rows if r.get("end_s") is not None)), 3)
            rec["kana_per_s"] = round(len(reading) / rec["total_s"], 3) if rec["total_s"] > 0 else None
            joins = []
            for a, b in zip(acc, acc[1:]):
                if not a["points"] or not b["points"]:
                    continue
                pa, pb = np.asarray(a["points"][-1][:2], float), np.asarray(b["points"][0][:2], float)      # 記録の配置のまま
                ka, kb = raw_key(pa, layout), raw_key(pb, layout)
                dist = float(np.linalg.norm(pa - pb))
                between = any(r["status"] == "undone" and a["start_s"] < r["start_s"] < b["start_s"] for r in rows)
                joins.append({"end_key": ka, "start_key": kb, "same_key": bool(ka == kb), "dist": round(dist, 3),
                              "same_place": bool(dist < SAME_PLACE), "gap_s": round(float(b["start_s"] - a["end_s"]), 3), "undone_between": bool(between),
                              "end_type": str(a.get("end_type"))})
            rec["joins"] = joins
        out.append(rec)
    return out


def summarize(rows: list[dict]) -> dict:
    conf = [r for r in rows if r["confirmed"]]
    joins = [j for r in conf for j in r.get("joins", [])]
    med = lambda xs: round(statistics.median(xs), 3) if xs else None  # noqa: E731
    return {"n_sent": int(len(rows)), "n_confirmed": int(len(conf)),
            "n_first_try": int(sum(r["first_try"] for r in conf)), "n_clean": int(sum(r["clean"] for r in conf)),
            "n_first_deleted": int(sum(r["first_deleted"] for r in conf)), "n_auto": int(sum(r["n_auto"] for r in rows)),
            "n_reopened": int(sum(r["reopened"] for r in rows)),
            "pieces": dict(sorted(Counter(r["n_pieces"] for r in conf).items())),
            "n_one_piece": int(sum(r["n_pieces"] == 1 for r in conf)),
            "n_undone": int(sum(r["n_undone"] for r in rows)), "n_sent_with_undo": int(sum(r["n_undone"] > 0 for r in rows)),
            "n_restart": int(sum(r["n_restart"] for r in rows)), "n_tap": int(sum(r["n_tap"] for r in conf)),
            "n_interrupted": int(sum(r["n_interrupted"] for r in conf)),
            "n_joins": int(len(joins)), "n_joins_same_key": int(sum(j["same_key"] for j in joins)),
            "n_joins_same_place": int(sum(j["same_place"] for j in joins)),
            "join_gap_s_median": med([j["gap_s"] for j in joins if not j["undone_between"]]), "n_joins_undone_between": int(sum(j["undone_between"] for j in joins)),
            "join_dist_median": med([j["dist"] for j in joins]),
            "total_s": round(float(sum(r["total_s"] for r in conf)), 3), "stroke_s": round(float(sum(r["stroke_s"] for r in conf)), 3),
            "all_stroke_s": round(float(sum(r["all_stroke_s"] for r in conf)), 3),
            "kana": int(sum(r["n_kana"] for r in conf)),
            "kana_per_s": round(sum(r["n_kana"] for r in conf) / sum(r["total_s"] for r in conf), 3) if conf else None,
            "kana_per_s_median": med([r["n_kana"] / r["total_s"] for r in conf if r["total_s"] > 0]),             # 文ごとの中央値（eval_pilot.py と同じ出し方）
            "kana_per_s_to_lift": round(sum(r["n_kana"] for r in conf) / sum(r["to_lift_s"] for r in conf), 3) if conf else None,
            "n_long_wait": int(sum(r["wait_s"] > 5 for r in conf))}


def model_part(paths: list[Path], specs: dict, device: str, log, sents: dict) -> dict:
    """eval_pilot.read_with_models で読ませ、線の本数で分けて数える。学習用の文に入っている数と、重みの学習の設定も残す。"""
    import torch
    import eval_pilot as ep
    got = ep.read_with_models([str(p) for p in paths], specs, device, log)
    out = {}
    for name, m in got.items():
        conf = [r for r in m["rows"] if r["confirmed"]]
        part = lambda f: [r for r in conf if f(sents[(r.get("session_id"), r["id"])])]  # noqa: E731
        one, many = part(lambda s: s["n_pieces"] == 1), part(lambda s: s["n_pieces"] >= 2)
        cnt = lambda rs: {"n": int(len(rs)), "read": int(sum(r["read"] for r in rs)), "surf": int(sum(r["surf"] for r in rs)),  # noqa: E731
                          "edit": int(sum(r["edit"] for r in rs)), "n_gold": int(sum(r["n_gold"] for r in rs)),
                          "enc_exact": int(sum(r["enc"]["exact"] for r in rs if r.get("enc")))}
        out[name] = {k: m[k] for k in ("name", "label", "from", "ckpt", "encoder", "alpha", "beams", "n_surface_in_train", "n_reading_in_train")}
        a = torch.load(m["ckpt"]["path"], map_location="cpu", weights_only=False)["args"]
        cap = int(a.get("max_stroke_frames") or 0)
        out[name]["train"] = {k: a.get(k) for k in ("forms", "max_stroke_frames", "max_sent_frames", "lead", "proj", "lr", "steps", "synth")}
        out[name]["n_lines_over_cap"] = int(sum(f > cap for r in conf for f in (r.get("frames") or []))) if cap else None
        out[name].update({"all": cnt(conf), "one_piece": cnt(one), "multi_piece": cnt(many),
                          "rows": [{k: r.get(k) for k in ("session_id", "id", "read", "surf", "pred_r", "pred_s", "edit", "n_gold", "frames", "ctx_over")}
                                   | {"enc": r.get("enc")} for r in m["rows"]]})
    return out


def write_md(res: dict, path: Path) -> None:
    s = res["summary"]
    L = [f"# 続けてなぞる収集のまとめ：{res['tag']}", "",
         f"- 記録：{', '.join(Path(f).name for f in res['files'])}（{res['created']}）",
         "- 指を離しても文が終わらない画面（webapp の --collect_os --os_multi）。線は、確定した入力の線だけを数える（消した線・やり直した線は別に数える）。",
         f"- 配置：{'・'.join(sorted({r['layout'] for r in res['sentences']}))}。iPhone の配置（iphone-ja-v1）の線は、モデルに読ませる前に、"
         "学習の配置（qwerty-v1）の座標に直した（onestroke.iphone_to_v1。キーの中心はぴったり移り、段の間は少しゆがむ）。", "",
         "## 全体", "",
         "| 項目 | 値 |", "|---|---|",
         f"| 文 | {s['n_sent']}（確定 {s['n_confirmed']}） |",
         f"| **一度も消さず・やり直さずに確定**（一筆の「初回で確定」と比べる値） | {s['n_clean']}／{s['n_confirmed']} |",
         f"| 最初の線を消してなぞり直した文／「最初からやり直す」を押した回数 | {s['n_first_deleted']}／{s['n_restart']} |",
         f"| 線の本数（確定した入力） | " + "、".join(f"{k} 本：{v} 文" for k, v in s["pieces"].items()) + " |",
         f"| 消した線 | {s['n_undone']} 本（{s['n_sent_with_undo']} 文） |",
         f"| タップの線・中断された線（確定した入力の中） | {s['n_tap']}・{s['n_interrupted']} |",
         f"| 画面が外した線（見た目だけのキー・指の跳ね返り）・確定を取り消した文 | {s['n_auto']}・{s['n_reopened']} |",
         f"| つなぎ目 | {s['n_joins']}（離したのと同じキーから始まった {s['n_joins_same_key']}、{SAME_PLACE} キー幅より近い所から {s['n_joins_same_place']}。"
         f"空いた時間の中央値 {s['join_gap_s_median']} 秒（間で消した線がある {s['n_joins_undone_between']} か所を除く）、距離の中央値 {s['join_dist_median']} キー幅） |",
         f"| 時間（最初の線に指を置いてから確定まで、合計） | {s['total_s']} 秒（線の時間 {s['stroke_s']} 秒、消した・やり直した線も入れると {s['all_stroke_s']} 秒） |",
         f"| 速さ（かな／秒、{s['kana']} かな） | 合計÷合計 {s['kana_per_s']}、文ごとの中央値 {s['kana_per_s_median']}、最後の線を離すまで {s['kana_per_s_to_lift']}（確定まで 5 秒より長く待った文 {s['n_long_wait']}） |", ""]
    if res.get("models"):
        L += ["## モデルの読み", "", "| モデル | α | 読みが合った（全部） | 1 本の文 | 2 本以上の文 | 文（漢字かな）も合った | 読みの誤り（文字） | 読み取り部だけ：綴りが完全に合った |",
              "|---|---|---|---|---|---|---|---|"]
        for m in res["models"].values():
            a, o, k = m["all"], m["one_piece"], m["multi_piece"]
            L.append(f"| {m['label']} | {m['alpha']} | {a['read']}／{a['n']} | {o['read']}／{o['n']} | {k['read']}／{k['n']} | {a['surf']}／{a['n']} | "
                     f"{a['edit']}／{a['n_gold']} | {a['enc_exact']}／{a['n']} |")
        L.append("")
        for m in res["models"].values():
            t, n = m["train"], m["all"]["n"]
            forms = t["forms"] or "文節ごとと単語だけ"
            L.append(f"- {m['label']}：学習用の文に入っている文 表記 {m['n_surface_in_train']}／{n}・読み {m['n_reading_in_train']}／{n}"
                     + ("（**学習で見た文なので、測る成績には使えない**）" if m["n_reading_in_train"] else "")
                     + f"。言語モデルの側が学習した形：{forms}、1 本 {t['max_stroke_frames']} フレームまで（この記録で超えた線 {m['n_lines_over_cap']} 本）。")
        L.append("")
    L += ["## 文ごと", "", "| 文 | かな | 確定 | 線 | 消した | やり直し | 時間（秒） | つなぎ目（前の線の終わり→次の線の始まり、距離） |", "|---|---|---|---|---|---|---|---|"]
    names = list(res.get("models", {}))
    by_model = {n: {(r["session_id"], r["id"]): r for r in res["models"][n]["rows"]} for n in names}
    for r in res["sentences"]:
        joins = "、".join(f"{j['end_key']}→{j['start_key']}（{j['dist']}）" for j in r.get("joins", [])) or "—"
        L.append(f"| {r['id']} | {r['n_kana']} | {'○' if r['confirmed'] else '×'} | {r['n_pieces']} | {r['n_undone']} | {r['n_restart']} | "
                 f"{r.get('total_s', '—')} | {joins} |")
    if names:
        L += ["", "### 文ごとの読み（✓＝読みが合った）", "", "| 文 | 正解の読み | 線 | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
        import jaconv
        for r in res["sentences"]:
            cells = []
            for n in names:
                m = by_model[n].get((r["session_id"], r["id"]))
                cells.append("—" if not m or m.get("read") is None else ("✓" if m["read"] else (m.get("pred_r") or "（なし）")))
            L.append(f"| {r['id']} | {jaconv.hira2kata(r['reading'])} | {r['n_pieces']} | " + " | ".join(cells) + " |")
    L += ["", "## 読み方の注意", "",
          "- つなぎ目のキーは、記録の配置（本人が見ていた画面）のままで、前の線の終点と次の線の始点に最も近いキーで決めた。境目の近くでは揺れる。",
          "- 「同じキーから始まった」は、離したキーに置き直したこととは限らない（もともと同じ文字が続く所や、指の跳ね返りも入る）。",
          "- 一筆（v1）の記録と比べるときは、文・指・キーボードの配置・集めた順番の違いに注意する。速さは、同じ出し方どうしで比べる。",
          "- 記録は 1 人ずつ。人による違い、慣れ、文による違いは、この記録では分けられない。"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="記録の JSON（webapp/data_onestroke/nazori-pilot-*.json のうち、v2 のもの）")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", default="", help="読ませるモデル：名前=os1_eval_*.json の場所 を , で並べる（空なら読ませない）")
    ap.add_argument("--out_dir", default=str(HERE / "results" / "collect"))
    ap.add_argument("--device", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    try:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
            raise ev.Stop("--tag に使えるのは、英数字と _ . - だけ")
        out_dir = Path(args.out_dir)
        jp, mp = out_dir / f"multi_{args.tag}.json", out_dir / f"multi_{args.tag}.md"
        for p in (jp, mp):
            if p.exists() and not args.overwrite:
                raise ev.Stop(f"同じ名前の出力がある: {p}（--tag を変えるか、--overwrite を付ける）")
        specs = {}
        for n in [x.strip() for x in args.models.split(",") if x.strip()]:
            if "=" not in n:
                raise ev.Stop(f"--models は 名前=os1_eval_*.json の場所 で書く: {n!r}")
            name, path = n.split("=", 1)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not Path(path).is_file():
                raise ev.Stop(f"--models の名前か場所が違う: {n!r}")
            specs[name] = Path(path)
        sessions = load_raw(args.files)
        rows = [r for p, data in sessions for r in sentence_rows(p, data)]
        res = {"schema": OUT_SCHEMA, "tag": args.tag, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": [str(a) for a in sys.argv],
               "files": [str(p) for p, _ in sessions], "summary": summarize(rows), "sentences": rows}
        if specs:
            import torch
            device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
            sents = {(r["session_id"], r["id"]): r for r in rows}
            res["models"] = model_part([p for p, _ in sessions], specs, device, lambda m: print(m, flush=True), sents)
        out_dir.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
        write_md(res, mp)
        print(f"書き出し: {jp}, {mp.name}")
        return 0
    except ev.Stop as e:
        print(f"止まる: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
