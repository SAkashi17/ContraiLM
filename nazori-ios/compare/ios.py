"""線を iOS 標準のキーボードに入れて、読みと候補を集める。無効な件だけ、決まり（設計.md）どおりに測り直す。

環境変数 DEVICE（シミュレータの UDID）、LINESEND（linesend の場所）。
collect(items, 出力) の items は {"id", "strokes": 画面の座標, "prefix"?, "expand"?}。座標は一時フォルダにだけ置き、終わったら消す。
出力の jsonl には、文字・候補・測り方の記録だけを書く（座標は書かない）。"""
from __future__ import annotations

import json, os, re, shutil, subprocess, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LATE_MS, TRIES, CHUNK = 50.0, 5, 40


def _run(items: list[dict]) -> list[dict]:
    d = Path(tempfile.mkdtemp(prefix="nazori-cmp.", dir="/private/tmp"))
    try:
        (d / "read.jsonl").touch(); (d / "lines.json").write_text(json.dumps(items, ensure_ascii=False))
        log = (d / "send.log").open("w")
        send = subprocess.Popen([os.environ["LINESEND"], os.environ["DEVICE"], str(d / "lines.json"), str(d)], stdout=log, stderr=log)
        subprocess.run([str(HERE / "run_ui.sh"), "testRead", str(d / "lines.json"), str(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1); send.terminate(); send.wait(); log.close()
        late = {int(m[1]): (float(m[2]), int(m[3])) for m in re.finditer(r"^(\d+)\t.*遅れ最大 ([\d.]+) ms\t落とした点 (\d+)", (d / "send.log").read_text(), re.M)}
        out = []
        for line in (d / "read.jsonl").read_text().splitlines():
            r = json.loads(line); r["late_ms"], r["dropped"] = late.get(r["i"], (None, None)); out.append(r)
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def problem(r: dict, item: dict) -> str:
    """無効の理由（空なら有効）。読みの内容では決めない。"""
    if not r["sent"] or r["late_ms"] is None: return "線が送られなかった"
    if r["dropped"]: return "点が落ちた"
    if r["late_ms"] > LATE_MS: return "遅れ"
    if r["before"] != item.get("prefix", ""): return "始める前の欄が違う"
    if not r["stable"]: return "落ち着かなかった"
    return ""


def collect(items: list[dict], path: Path, log=print) -> dict:
    """全部の件が有効になるまで（5 回まで）測る。全部の回を書き、最初の有効な回を返す。"""
    good: dict[str, dict] = {}
    with open(path, "w", encoding="utf-8") as f:
        for t in range(1, TRIES + 1):
            todo = [it for it in items if it["id"] not in good]
            for k in range(0, len(todo), CHUNK):
                part = todo[k:k + CHUNK]; by = {it["id"]: it for it in part}
                for r in _run(part):
                    r["try"], r["problem"] = t, problem(r, by[r["id"]]); r.pop("i")
                    f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                    if not r["problem"]: good.setdefault(r["id"], r)
                log(f"{time.strftime('%H:%M:%S')} {path.name} {t} 回目 {min(k + CHUNK, len(todo))}/{len(todo)} 件、有効 {len(good)}/{len(items)}", flush=True)
            if len(good) == len(items): break
    return good
