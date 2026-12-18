"""なぞり入力の Web アプリ（収集画面・デモ画面）のサーバー。

起動:
  source ~/venvs/nazori/bin/activate
  cd nazori/webapp
  python server.py                 # 同じ Wi-Fi のスマホから使う（0.0.0.0 で待ち受け）
  python server.py --local         # この Mac のブラウザだけで試す（127.0.0.1）

起動すると、合言葉（key）つきの URL と、スマホで読み取る QR コードのページを表示する。
合言葉のない API 呼び出しは拒否する。データは data/ の下に JSON Lines で保存する（外部には送らない）。

API:
  GET  /api/words?pid=P01        出題する単語（練習5語・本番100語）
  GET  /api/sentences?pid=P01    文章モードで出題する文（練習2文・本番は --sets で決めた組。文節に区切ってある）
  POST /api/session              参加者の同意と入力の習慣（名前などは受け取らない）
  POST /api/trace                1回のなぞり（軌跡）を保存
  POST /api/traces               複数のなぞりをまとめて保存（文章モードで1文ぶん）
  POST /api/decode               なぞりを推定して候補を返す（デモ用。CTC か SHARK2）
  GET  /api/stats                参加者ごとの保存数
  POST /api/pilot                一筆の試し（--pilot のときだけ）：試しの画面が送ってくる記録を、data_pilot/ に保存
  GET  /api/pilot                一筆の試し（--pilot のときだけ）：画面が、始める前に届くかを確かめる
  GET  /api/os_sentences?pid=P01 一筆の収集（--collect_os のときだけ）：その人がまだなぞっていない文を、1 回 --os_batch 文
  GET  /api/os_stats             一筆の収集（--collect_os のときだけ）：参加者ごとの、なぞり終えた文の数

一筆の収集（本物の一筆を集める。2026-12-14）:
  python server.py --collect_os                 # 収集用の画面 /pilot を配る。文は学習用の候補 400 文（参加者ごとに違う順）。記録は webapp/data_onestroke/
  python server.py --collect_os --os_sets pool,eval2one   # 測るための 100 文のうち、その人の一筆の半分（50 文）も出す

一筆の試し（計画書 第 2 版の実験 0）:
  python server.py --pilot         # 試しの画面 /pilot を配る。記録は webapp/data_pilot/ に保存（data/ には触らない）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "decoder"))
from keyboard import key_positions  # noqa: E402
import wordlist  # noqa: E402
from wordlist import ENTRIES, SURFACES, session_words  # noqa: E402

DATA = HERE / "data"
LAYOUT = "qwerty-v1"            # 行のずれ 0 / 0.5 / 1.5、長音 "-" を L の右。学習と同じ配置
KEY = os.environ.get("NAZORI_KEY") or secrets.token_urlsafe(6)
LOCAL_ONLY = False              # --local で起動したとき True（スマホからは接続できない）
_lock = threading.Lock()

app = FastAPI(title="nazori")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


# ------------------------------------------------------------ 推定器（起動時に1回だけ読み込む）
class Decoders:
    def __init__(self):
        from eval_ctc import CTCLexiconDecoder, load_model
        from shark2 import Shark2
        torch.set_num_threads(2)
        self.ctc_model = load_model("ctc_ja_collapsed")
        self.ctc = CTCLexiconDecoder(ENTRIES, "collapsed", ("hepburn", "kunrei"))
        self.shark2 = Shark2(ENTRIES, key_positions())

    def decode(self, traj: np.ndarray, method: str, topk: int = 8) -> list[int]:
        if method == "shark2":
            raw = self.shark2.raw_distances(traj)
            return [i for i, _ in self.shark2.score(raw, 0.03, 0.25, 0.25, prune_sigma=1e9, topk=topk)]
        from ctc_data import featurize
        with torch.no_grad():
            x = torch.from_numpy(featurize(traj)).unsqueeze(0)
            lp, ol = self.ctc_model(x, torch.tensor([x.shape[1]]))
        lp = lp[0, : int(ol[0])]
        idx = self.ctc.candidates(traj)
        return self.ctc.rank(idx, self.ctc.loglik(lp, idx), 0.25, topk=topk)


DECODERS: Decoders | None = None


# ------------------------------------------------------------ 共通
def check_key(request: Request) -> None:
    k = request.headers.get("x-key") or request.query_params.get("key")
    if k != KEY:
        raise HTTPException(status_code=403, detail="合言葉（key）が違います")


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def safe_pid(pid: str) -> str:
    pid = pid.strip()
    if not pid or len(pid) > 16 or not all(c.isalnum() or c in "-_" for c in pid):
        raise HTTPException(status_code=400, detail="参加者 ID は英数字（16文字まで）にしてください")
    return pid


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))          # 実際には送信しない（経路を調べるだけ）
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


# ------------------------------------------------------------ 画面
@app.get("/")
def collect_page():
    return FileResponse(HERE / "static" / "collect.html")


@app.get("/sentences")
def sentences_page():
    return FileResponse(HERE / "static" / "sentences.html")


@app.get("/demo")
def demo_page():
    return FileResponse(HERE / "static" / "demo.html")


@app.get("/pilot")
def pilot_page():
    """一筆の試し（実験 0）の画面。--pilot で起動したときだけ配る。"""
    if not PILOT:
        raise HTTPException(status_code=404, detail="一筆の試しは、--pilot を付けて起動したときだけ使えます")
    return FileResponse(PILOT_PAGE, headers={"cache-control": "no-store"})


@app.get("/qr", response_class=HTMLResponse)
def qr_page(request: Request):
    check_key(request)
    import qrcode
    import qrcode.image.svg
    base = f"http://{lan_ip()}:{request.url.port or 8000}"
    blocks = []
    for name, path in (("収集（単語）", "/"), ("収集（文章）", "/sentences"), ("デモ", "/demo")):
        url = f"{base}{path}?key={KEY}"
        svg = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=12).to_string(encoding="unicode")
        blocks.append(f"<section><h2>{name}</h2>{svg}<p><code>{url}</code></p></section>")
    if PILOT:                                             # --pilot のときは、一筆の試しだけを出す（ほかの画面と読み違えないように）
        url = f"{base}/pilot?key={KEY}"
        svg = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=12).to_string(encoding="unicode")
        blocks = [f"<section><h2>一筆の試し（12 文）</h2>{svg}<p><code>{url}</code></p></section>"]
        if COLLECT_OS:
            blocks = [f"<section><h2>一筆の収集（1 回 {OS_BATCH} 文）</h2>{svg}<p><code>{url}</code></p></section>"]
        if COLLECT_OS and OS_MULTI:
            blocks = [f"<section><h2>続けてなぞる収集（1 回 {OS_BATCH} 文）</h2>{svg}<p><code>{url}</code></p></section>"]
    warn = ("<p style='color:#b3261e;font-weight:600'>いまは --local で起動しているので、スマホからは接続できません。"
            "--local を付けずに起動し直してください。</p>") if LOCAL_ONLY else ""
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>なぞり入力 QR</title>
<style>body{{font-family:system-ui,'Hiragino Sans',sans-serif;background:#fcfcfb;color:#0b0b0b;margin:24px}}
main{{display:flex;gap:48px;flex-wrap:wrap}}section{{text-align:center}}svg{{width:240px;height:240px}}code{{font-size:13px}}</style>
</head><body><h1>スマホで読み取ってください</h1><p>Mac と同じ Wi-Fi に接続してください。</p>{warn}<main>{''.join(blocks)}</main></body></html>"""


# ------------------------------------------------------------ API
@app.get("/api/words")
def api_words(request: Request, pid: str):
    check_key(request)
    return {"layout": LAYOUT, **session_words(safe_pid(pid))}


SENTENCES = json.loads((HERE / "sentences.json").read_text(encoding="utf-8"))
# 測るための文の 2 つ目（全員共通の 100 文。なぞり→文モデルの学習に使っていない文。build_sentences_eval2.py）
_eval2 = HERE / "sentences_eval2.json"
SENTENCES_EVAL2 = json.loads(_eval2.read_text(encoding="utf-8"))["trials"] if _eval2.exists() else []
# 学習用に追加で出す文（人ごとに違う文。build_sentence_pool.py）
_pool = HERE / "sentences_pool.json"
SENTENCE_POOL = json.loads(_pool.read_text(encoding="utf-8"))["pool"] if _pool.exists() else []
# 文章モードで出す文の組と順番。--sets で決める。既定は共通の 40 文だけ（これまでと同じ）
#   common = 共通の 40 文、eval2 = 測るための追加の 100 文（eval2:50 なら前から 50 文）、train:N = その人だけの学習用の文を N 文
SETS: list[tuple[str, int | None]] = [("common", None)]
REDO = False                    # --redo で True：その人がすでに終えた文も、もう一度出す
SEC_PER_SENTENCE = 9            # 所要時間の見積もり（P01 の実測：1 文の中央値が約 9 秒）
# 文節の途中で指が離れたなぞりを、画面の側で見つけてやり直してもらう。--check_cut で有効。既定は無効（これまでと同じ動き）
CHECK_CUT = False
_KEYPOS = key_positions()


def cut_checks(reading: str) -> list[list[float]]:
    """文節の読み → 綴り（ヘボン式・訓令式）ごとの [最初のキーの x, y, 最後のキーの x, y, キーの中心を結んだ長さ]。"""
    from kana_romaji import kana_to_romaji
    out = []
    for style in ("hepburn", "kunrei"):
        try:
            rom = kana_to_romaji(reading, style)
            pts = np.array([_KEYPOS[ch] for ch in rom])
        except (ValueError, KeyError):
            continue
        ideal = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        row = [float(pts[0][0]), float(pts[0][1]), float(pts[-1][0]), float(pts[-1][1]), round(ideal, 4)]
        if row not in out:
            out.append(row)
    return out


def parse_sets(spec: str) -> list[tuple[str, int | None]]:
    """--sets の指定（例 "common,eval2:50,train:100"）を、(組の名前, 文の数) の並びにする。"""
    out = []
    for part in spec.split(","):
        name, _, num = part.strip().partition(":")
        if name not in ("common", "eval2", "train"):
            raise SystemExit(f"--sets の指定が分かりません: {part!r}（common / eval2 / eval2:N / train:N をカンマで並べる）")
        if name == "common" and num:
            raise SystemExit("--sets の common には数を付けられません（40 文をまとめて出す）")
        if name == "train" and not num:
            raise SystemExit("--sets の train には数を付けてください（例 train:100）")
        n = int(num) if num else None
        if n is not None and n <= 0:
            raise SystemExit(f"--sets の数は 1 以上にしてください: {part!r}")
        if any(name == k for k, _ in out):
            raise SystemExit(f"--sets に同じ組が 2 回あります: {name}")
        out.append((name, n))
    return out


def set_source(name: str) -> list[dict]:
    return {"common": SENTENCES["trials"], "eval2": SENTENCES_EVAL2, "train": SENTENCE_POOL}[name]


def done_sentence_ids(pid: str) -> set[int]:
    """その参加者が本番で終えた文（全部の文節が受理されて保存された文）の id。"""
    path = DATA / "traces" / f"{pid}.jsonl"
    if not path.exists():
        return set()
    got: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("task") != "sentences" or r["phase"] != "trial" or r["status"] != "accepted":
            continue
        got.setdefault((r["session_id"], r["sentence_id"]), {"n": r.get("n_chunks") or 0, "ci": set()})["ci"].add(r["chunk_index"])
    return {sid for (_, sid), g in got.items() if g["n"] and len(g["ci"]) >= g["n"]}


def minutes_text(n: int) -> str:
    """n 文の所要時間の目安（5 分きざみ）。40 文なら「5〜10」。"""
    lo = max(5, round(n * SEC_PER_SENTENCE / 60 / 5) * 5)
    return f"{lo}〜{lo + 5}"


@app.get("/api/sentences")
def api_sentences(request: Request, pid: str):
    """文章モードの出題。練習は固定、本番は参加者 ID を種にして並べ替える。
    その人がすでに終えた文は出さない（--redo で起動したときは出す）。pid = CONFIG は説明文用で、全部の文を返す。"""
    check_key(request)
    import hashlib
    pid = safe_pid(pid)
    done = set() if (REDO or pid == "CONFIG") else done_sentence_ids(pid)
    def trim(s):
        out = {k: s[k] for k in ("id", "line", "surface", "chunks")}
        if CHECK_CUT:                                     # 判定に使うキーの位置を、文節ごとに付ける（付いていなければ画面は判定しない）
            out["chunks"] = [{**c, "check": cut_checks(c["reading"])} for c in s["chunks"]]
        return out
    trials, n_all, n_done = [], 0, 0
    for name, n in SETS:                                  # 指定した順に出す。組の中の順番は、参加者 ID を種にして並べ替える
        src = set_source(name)
        if name == "eval2" and n is not None:
            src = src[:n]                                 # 前から n 文（最小対の語を含む文と一般の文が交互に並んでいる）
        tag = {"common": "sent:", "eval2": "eval2:", "train": "pool:"}[name]
        seed = int(hashlib.sha256((tag + pid).encode("utf-8")).hexdigest()[:8], 16)
        order = [src[int(i)] for i in np.random.default_rng(seed).permutation(len(src))]
        todo = [s for s in order if s["id"] not in done]
        if name == "train":                               # その人の並びのうち、まだ終えていない文を前から n 文
            todo = todo[:n]
            n_all += min(n, len(src))
        else:
            n_all += len(src)
            n_done += len(src) - len(todo)
        trials += [trim(s) for s in todo]
    return {"layout": LAYOUT, "practice": [trim(s) for s in SENTENCES["practice"]], "trials": trials,
            "n_planned": n_all, "n_done": n_done, "minutes": minutes_text(len(trials)), "check_cut": CHECK_CUT}


@app.get("/api/config")
def api_config(request: Request):
    """説明文に出す語数と所要時間の目安（1語あたり約4秒で見積もる。P01 は再試行込みで約3秒だった）。"""
    check_key(request)
    s = session_words("CONFIG")
    n = len(s["trials"])
    minutes = max(5, round(n * 4 / 60 / 5) * 5)
    return {"pair_mode": s["pair_mode"], "n_practice": len(s["practice"]), "n_trials": n,
            "minutes": f"{minutes}〜{minutes + 5}"}


class SessionIn(BaseModel):
    pid: str
    consent: bool
    task: str = "words"              # words（単語モード）/ sentences（文章モード）
    usual_input: str = ""
    gesture_experience: str = ""
    finger: str = ""
    device: dict = Field(default_factory=dict)


@app.post("/api/session")
def api_session(request: Request, s: SessionIn):
    check_key(request)
    if not s.consent:
        raise HTTPException(status_code=400, detail="同意が必要です")
    rec = s.model_dump()
    rec["pid"] = safe_pid(s.pid)
    rec["received_at"] = datetime.now(timezone.utc).isoformat()
    append_jsonl(DATA / "sessions.jsonl", rec)
    return {"ok": True}


class TraceIn(BaseModel):
    pid: str
    session_id: str
    phase: str                       # practice / trial
    index: int
    word_id: int
    reading: str
    surface: str = ""
    category: str = ""
    set: str = ""                    # common / personal / pair / practice
    pair_id: int | None = None       # 最小対の組の番号（set = pair のとき）
    pair_type: str = ""              # 促音 / 長音・母音の連続 / 撥音(nn)
    rep: int = 0                     # 最小対の何回目か
    attempt: int
    status: str                      # accepted / retry / skipped
    points: list[list[float]]        # [[x, y, t], ...]（キー単位、t は秒）
    px: list[list[float]] = Field(default_factory=list)   # [[x, y], ...]（CSS ピクセル）
    touch: list[list[float]] = Field(default_factory=list)   # [[pressure, width, height], ...]（points と同じ数）
    pointer_type: str = ""           # touch / pen / mouse
    canvas: dict = Field(default_factory=dict)
    device: dict = Field(default_factory=dict)
    layout: str = LAYOUT
    # 文章モード（task = sentences）のときだけ使う
    task: str = "words"
    sentence_id: int | None = None   # sentences.json の id
    sentence_line: int | None = None # 田中コーパスの行番号（文脈の言語モデルの学習から除く）
    chunk_index: int | None = None   # 文の何番目の文節か（0 から）
    n_chunks: int | None = None
    chunk_words: list[str] = Field(default_factory=list)   # 文節を作る単語の読み
    t_offset: float | None = None    # 文の最初のなぞりを始めてから、このなぞりを始めるまでの秒数
    end_type: str = ""               # なぞりの終わり方：up（指を離した）／cancel（ブラウザが打ち切った）
    auto_retry: str = ""             # --check_cut で自動的にやり直しにした理由：start／end／short（空なら自動のやり直しではない）


@app.post("/api/traces")
def api_traces(request: Request, ts: list[TraceIn]):
    check_key(request)
    now = datetime.now(timezone.utc).isoformat()
    for t in ts:
        rec = t.model_dump()
        rec["pid"] = safe_pid(t.pid)
        rec["received_at"] = now
        append_jsonl(DATA / "traces" / f"{rec['pid']}.jsonl", rec)
    return {"ok": True, "n": len(ts)}


@app.post("/api/trace")
def api_trace(request: Request, t: TraceIn):
    check_key(request)
    rec = t.model_dump()
    rec["pid"] = safe_pid(t.pid)
    rec["received_at"] = datetime.now(timezone.utc).isoformat()
    append_jsonl(DATA / "traces" / f"{rec['pid']}.jsonl", rec)
    return {"ok": True}


class DecodeIn(BaseModel):
    points: list[list[float]]
    method: str = "ctc"


@app.post("/api/decode")
def api_decode(request: Request, d: DecodeIn):
    check_key(request)
    if len(d.points) < 2:
        return {"candidates": [], "ms": 0}
    traj = np.asarray(d.points, dtype=float)
    t0 = time.perf_counter()
    ids = DECODERS.decode(traj, "shark2" if d.method == "shark2" else "ctc")
    ms = (time.perf_counter() - t0) * 1000
    cands = [{"reading": ENTRIES[i].reading, "surfaces": SURFACES.get(ENTRIES[i].reading, [])[:3]} for i in ids]
    return {"candidates": cands, "ms": round(ms, 1), "method": d.method}


# ------------------------------------------------------------ 一筆の試し（計画書 第 2 版の実験 0）
# --pilot で有効（既定は無効で、これまでと同じ動き）。試しの画面（pilot/onestroke_pilot.html）を配り、
# 画面が送ってくる記録（1 回の試しが JSON 1 つ。確定・やり直しのたびに、その時点までの全部が届く）を保存する。
# 保存先は data/ とは別のフォルダ（data_pilot/）。これまでの収集のデータには触らない。
# 保存する中身は、画面が送ってきたバイト列そのまま（画面の「保存」で書き出す JSON と同じ。llm/onestroke.py の load_pilot で読める）。
# 画面は static/ の外（pilot/）に置く。/static からは開けない。
PILOT = False
PILOT_PAGE = HERE / "pilot" / "onestroke_pilot.html"
PILOT_DIR = HERE / "data_pilot"
PILOT_SCHEMA = "nazori-one-stroke-v1"
PILOT_LAYOUT = LAYOUT                                     # 受け取る記録の配置。続けてなぞる収集（--os_multi）は iPhone の配置（2026-12-15）
PILOT_MAX_BYTES = 20_000_000                              # 1 回の送信の上限（14 文で 1 MB 前後の見込み）
_pilot_seq: dict[str, int] = {}                           # 試し（session_id）ごとの、最後に保存した送信の番号
_pilot_n: dict[str, int] = {}                             # 試しごとの、保存してあるなぞりの数（数が減る送信では置き換えない）


@app.get("/api/pilot")
def api_pilot_ready(request: Request):
    """試しの画面が、始める前に「Mac に届くか」を確かめるための入口。"""
    check_key(request)
    if not PILOT:
        raise HTTPException(status_code=404, detail="一筆の試しは、--pilot を付けて起動したときだけ使えます")
    return {"ok": True}


@app.post("/api/pilot")
async def api_pilot(request: Request, seq: int = 0):
    check_key(request)
    if not PILOT:
        raise HTTPException(status_code=404, detail="一筆の試しは、--pilot を付けて起動したときだけ使えます")
    raw = await request.body()
    if len(raw) > PILOT_MAX_BYTES:
        raise HTTPException(status_code=413, detail="記録が大きすぎます")
    try:
        data = json.loads(raw)
    except ValueError:
        raise HTTPException(status_code=400, detail="JSON として読めません") from None
    if not isinstance(data, dict) or data.get("schema") != PILOT_SCHEMA or data.get("layout") != PILOT_LAYOUT:
        raise HTTPException(status_code=400, detail="形式（schema）か配列（layout）が違います")
    sid, pid, attempts = data.get("session_id"), data.get("pid"), data.get("attempts")
    if not isinstance(sid, str) or not re.fullmatch(r"[0-9a-f]{16}", sid):
        raise HTTPException(status_code=400, detail="session_id の形が違います")
    if not isinstance(pid, str) or not re.fullmatch(r"(?:P[0-9]{2,3})?", pid):
        raise HTTPException(status_code=400, detail="参加者 ID の形が違います")
    if not isinstance(attempts, list) or not attempts:
        raise HTTPException(status_code=400, detail="なぞりの記録（attempts）がありません")
    path = PILOT_DIR / f"nazori-pilot-{sid}.json"
    stored = True
    with _lock:
        last = _pilot_seq.get(sid)
        n_old = _pilot_n.get(sid)
        if n_old is None and path.exists():               # サーバーを起動し直したあと：保存してあるファイルのなぞりの数を数える
            try:
                n_old = len(json.loads(path.read_text(encoding="utf-8")).get("attempts") or [])
            except (ValueError, OSError, AttributeError, TypeError):
                n_old = 0
        if last is not None and seq <= last:
            stored = False                                # 順番が入れ替わって届いた、古い送信（新しい方をすでに保存してある）
        elif n_old is not None and len(attempts) < n_old:
            stored = False                                # なぞりの数が減る送信では置き換えない（記録は増えるだけのはず）
        if stored:
            PILOT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, path)                         # 書きかけのファイルが残らないように、書き終えてから置き換える
            _pilot_seq[sid] = seq
            _pilot_n[sid] = len(attempts)
    append_jsonl(PILOT_DIR / "received.jsonl", {
        "received_at": datetime.now(timezone.utc).isoformat(), "session_id": sid, "pid": pid, "seq": seq, "stored": stored,
        "n_attempts": len(attempts), "completed": bool(data.get("completed")), "bytes": len(raw),
        "ua": request.headers.get("user-agent", "")})
    return {"ok": True, "stored": stored, "n_attempts": len(attempts), "file": path.name}


# ------------------------------------------------------------ 一筆の収集（本物の一筆を集める。--collect_os。2026-12-14）
# 画面は pilot/onestroke_collect.html（build_onestroke_pilot.py --collect）。記録の送り方・保存の仕方は、一筆の試し（/api/pilot）と同じ。
# 保存先は webapp/data_onestroke/（--pilot_dir で変えられる）。文は、参加者 ID を種にして並べ替え、まだなぞり終えていない文を前から --os_batch 文出す。
#   pool     ：学習用の候補（sentences_pool.json、400 文）。学習の文として使う
#   eval2one ：測るための文（sentences_eval2.json、100 文）のうち、その人が一筆でなぞる半分（参加者 ID の数字が奇数なら偶数番目、偶数なら奇数番目。
#              残りの半分は、文節ごとでなぞる分として残す。計画書 第 2 版 6.3）
COLLECT_OS = False
OS_MULTI = False                                          # 続けてなぞる収集（--os_multi。2026-12-15）
OS_SETS = ("pool",)
OS_BATCH = 20
OS_BANDS = ((10, "short"), (16, "medium"), (24, "long"))      # かなの数の上限 → 長さの帯（試しの画面と同じ）


def os_band(reading: str) -> str | None:
    for hi, name in OS_BANDS:
        if len(reading) <= hi:
            return name
    return None                                                # 24 かなより長い文は、一筆の収集には出さない


def os_items(name: str, pid: str) -> list[list[str]]:
    """組の文 → 参加者ごとの順に並べた [文の id, 長さの帯, 表記, 読み] のリスト。"""
    import hashlib
    if name == "pool":
        src, prefix = SENTENCE_POOL, "pool"
    elif name == "eval2one":
        digits = int("".join(c for c in pid if c.isdigit()) or "0")
        src, prefix = SENTENCES_EVAL2[(1 if digits % 2 else 0)::2], "eval2"
    else:
        raise ValueError(name)
    seed = int(hashlib.sha256(f"os{name}:{pid}".encode("utf-8")).hexdigest()[:8], 16)
    skip_file = HERE / "sentences_skip.json"                   # 見本の読みが間違っていた文は出さない（2026-12-15。並びの順は変わらない）
    skip = set(json.loads(skip_file.read_text(encoding="utf-8")).get(prefix, [])) if skip_file.exists() else set()
    out = []
    for i in np.random.default_rng(seed).permutation(len(src)):
        sent = src[int(i)]
        if sent["id"] in skip:
            continue
        reading = "".join(c["reading"] for c in sent["chunks"])
        band = os_band(reading)
        if band:
            out.append([f"{prefix}:{sent['id']}", band, sent["surface"], reading])
    return out


def os_done(pid: str) -> set[str]:
    """その人が、一筆の収集でなぞり終えた（確定した）文の id。保存先の nazori-pilot-*.json を全部読んで集める。"""
    done = set()
    for path in sorted(PILOT_DIR.glob("nazori-pilot-*.json")) if PILOT_DIR.exists() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(data, dict) or data.get("pid") != pid:
            continue
        for a in data.get("attempts") or []:
            if isinstance(a, dict) and a.get("phase") == "trial" and a.get("status") == "accepted":
                done.add(str(a.get("sentence_id")))
    return done


@app.get("/api/os_sentences")
def api_os_sentences(request: Request, pid: str):
    check_key(request)
    if not COLLECT_OS:
        raise HTTPException(status_code=404, detail="一筆の収集は、--collect_os を付けて起動したときだけ使えます")
    pid = pid.strip().upper()
    if not re.fullmatch(r"P[0-9]{2,3}", pid):
        raise HTTPException(status_code=400, detail="参加者 ID の形が違います（P と数字 2〜3 桁）")
    done = os_done(pid)
    items = [it for name in OS_SETS for it in os_items(name, pid)]
    left = [it for it in items if it[0] not in done]
    return {"trials": left[:OS_BATCH], "n_total": len(items), "n_done": len(items) - len(left), "n_left": len(left),
            "set": ",".join(OS_SETS), "batch": OS_BATCH}


@app.get("/api/os_stats")
def api_os_stats(request: Request):
    check_key(request)
    if not COLLECT_OS:
        raise HTTPException(status_code=404, detail="一筆の収集は、--collect_os を付けて起動したときだけ使えます")
    pids = set()
    for path in sorted(PILOT_DIR.glob("nazori-pilot-*.json")) if PILOT_DIR.exists() else []:
        try:
            pids.add(json.loads(path.read_text(encoding="utf-8")).get("pid"))
        except (ValueError, OSError, AttributeError):
            continue
    out = {}
    for pid in sorted(p for p in pids if isinstance(p, str) and p):
        done = os_done(pid)
        out[pid] = {name: sum(it[0] in done for it in os_items(name, pid)) for name in OS_SETS} | {"all_done": len(done)}
    return JSONResponse(out)


@app.get("/api/stats")
def api_stats(request: Request):
    check_key(request)
    out = {}
    for p in sorted((DATA / "traces").glob("*.jsonl")) if (DATA / "traces").exists() else []:
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        out[p.stem] = {
            "accepted_trials": sum(r.get("task") != "sentences" and r["phase"] == "trial" and r["status"] == "accepted"
                                   for r in recs),
            "accepted_pair_trials": sum(r["phase"] == "trial" and r["status"] == "accepted"
                                        and r.get("set") == "pair" for r in recs),
            "retries": sum(r["status"] == "retry" for r in recs),
            "skipped": sum(r["status"] == "skipped" for r in recs),
            "sentence_strokes": sum(r.get("task") == "sentences" and r["phase"] == "trial"
                                    and r["status"] == "accepted" for r in recs),
            "sentences": len({r.get("sentence_id") for r in recs if r.get("task") == "sentences"
                              and r["phase"] == "trial" and r["status"] == "accepted"}),
            # 組ごとの、終えた文の数（全部の文節がそろった文）と、--check_cut が自動でやり直しにした回数
            **{f"sentences_{name}": len(done_sentence_ids(p.stem) & {s["id"] for s in set_source(name)})
               for name in ("common", "eval2", "train")},
            "auto_retries": sum(bool(r.get("auto_retry")) for r in recs),
        }
    return JSONResponse(out)


# ------------------------------------------------------------ 起動
def main():
    global DECODERS
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="この Mac だけで使う（127.0.0.1）")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--key", default="", help="合言葉を固定する（省略すると起動のたびに作る）")
    ap.add_argument("--pairs", default=wordlist.PAIR_MODE, choices=["extra", "replace", "none"],
                    help="最小対の量: extra=20組×3回を追加（約120回）、replace=10組を共通の語と置き換え、none=出さない")
    ap.add_argument("--sets", default="",
                    help="文章モードで出す文の組をカンマで並べる（この順に出す）。common=共通の 40 文、eval2=測るための追加の 100 文"
                         "（eval2:50 なら前から 50 文）、train:N=その人だけの学習用の文を N 文。既定は common")
    ap.add_argument("--extra_sentences", type=int, default=0,
                    help="（以前の書き方）共通の 40 文のあとに、その人だけの文を N 文出す。--sets common,train:N と同じ")
    ap.add_argument("--redo", action="store_true",
                    help="文章モードで、その人がすでに終えた文も、もう一度出す（既定は、終えた文を出さない）")
    ap.add_argument("--data_dir", default="",
                    help="データの保存先を変える（動作の確認用。既定は webapp/data）")
    ap.add_argument("--check_cut", action="store_true",
                    help="文章モードで、文節の途中で指が離れたなぞりを見つけて、やり直してもらう（既定は無効）")
    ap.add_argument("--pilot", action="store_true",
                    help="一筆の試し（実験 0）の画面 /pilot を配り、記録を data_pilot/ に保存する（既定は無効）")
    ap.add_argument("--collect_os", action="store_true",
                    help="一筆の収集：収集用の画面 /pilot を配り、記録を data_onestroke/ に保存する（既定は無効。--pilot も有効になる）")
    ap.add_argument("--os_sets", default="pool", help="一筆の収集で出す文の組（, で並べる）。pool（学習用の候補 400 文）、eval2one（測るための文の、その人の一筆の半分）")
    ap.add_argument("--os_batch", type=int, default=20, help="一筆の収集で、1 回に出す文の数")
    ap.add_argument("--os_multi", action="store_true",
                    help="（--collect_os と一緒に）続けてなぞる収集：指を離しても文が終わらない画面 pilot/onestroke_collect_multi.html を配り、"
                         "記録の形式 nazori-one-stroke-v2 を受け取る（2026-12-15。既定は無効で、これまでの一筆の収集）")
    ap.add_argument("--pilot_page", default="",
                    help="一筆の試しで配る画面（pilot/ の中のファイル名。例 onestroke_pilot_set2.html＝2 組目の 12 文。既定は 1 組目）")
    ap.add_argument("--pilot_dir", default="",
                    help="一筆の試しの記録の保存先を変える（動作の確認用。既定は webapp/data_pilot。"
                         "--data_dir だけを付けたときは、<data_dir>_pilot）")
    args = ap.parse_args()
    wordlist.PAIR_MODE = args.pairs
    if args.sets and args.extra_sentences:
        raise SystemExit("--sets と --extra_sentences は一緒に使えません（--sets common,train:N と書いてください）")
    sets = parse_sets(args.sets) if args.sets else [("common", None)] + ([("train", args.extra_sentences)] if args.extra_sentences > 0 else [])
    for name, n in sets:
        if not set_source(name):
            raise SystemExit(f"--sets の {name} の文のファイルがありません")
        if n is not None and n > len(set_source(name)):
            raise SystemExit(f"--sets の {name}:{n} は多すぎます（{len(set_source(name))} 文まで）")
    globals()["SETS"] = sets
    globals()["REDO"] = args.redo
    globals()["CHECK_CUT"] = args.check_cut
    if args.data_dir:
        globals()["DATA"] = Path(args.data_dir).expanduser().resolve()
    globals()["PILOT"] = args.pilot
    if args.os_multi and not args.collect_os:
        raise SystemExit("--os_multi は --collect_os と一緒に使う")
    if args.collect_os:                                   # 一筆の収集：/pilot と /api/pilot を使い、画面と保存先の既定を収集用にする
        os_sets = tuple(x.strip() for x in args.os_sets.split(",") if x.strip())
        if not os_sets or any(x not in ("pool", "eval2one") for x in os_sets) or len(set(os_sets)) != len(os_sets):
            raise SystemExit(f"--os_sets が分かりません: {args.os_sets!r}（pool と eval2one を , で並べる）")
        if args.os_batch < 1:
            raise SystemExit("--os_batch は 1 以上にする")
        if args.pilot_page:
            raise SystemExit("--collect_os と --pilot_page は一緒に使えない（収集用の画面は pilot/onestroke_collect.html）")
        globals().update(COLLECT_OS=True, OS_SETS=os_sets, OS_BATCH=args.os_batch, PILOT=True)
        globals()["PILOT_PAGE"] = HERE / "pilot" / "onestroke_collect.html"
        globals()["PILOT_DIR"] = HERE / "data_onestroke"
        if args.os_multi:                                 # 続けてなぞる収集（2026-12-15）：画面と、受け取る記録の形式だけが違う。保存先・出す文は同じ
            globals()["PILOT_PAGE"] = HERE / "pilot" / "onestroke_collect_multi.html"
            globals()["PILOT_SCHEMA"] = "nazori-one-stroke-v2"
            globals()["PILOT_LAYOUT"] = "iphone-ja-v1"     # 2 段目を半キーずらさない、iPhone の日本語ローマ字キーボードの配置
            globals()["OS_MULTI"] = True
        if args.data_dir:
            d = Path(args.data_dir).expanduser().resolve()
            globals()["PILOT_DIR"] = d.with_name(d.name + "_onestroke")
    if args.pilot_dir:
        globals()["PILOT_DIR"] = Path(args.pilot_dir).expanduser().resolve()
    elif args.data_dir:                                   # 確認用に data/ を別の場所にしたときは、試しの記録も本物の保存先に入れない
        d = Path(args.data_dir).expanduser().resolve()
        globals()["PILOT_DIR"] = d.with_name(d.name + "_pilot")          # 例：…/data_check → …/data_check_pilot
    if args.pilot and args.data_dir and PILOT_DIR.resolve() == (HERE / "data_pilot").resolve() \
            and Path(args.data_dir).expanduser().resolve() != (HERE / "data").resolve():
        raise SystemExit("--data_dir を変えたのに、試しの記録の保存先が本物（webapp/data_pilot）になる。--pilot_dir も指定する")
    if args.pilot_page:
        name = args.pilot_page
        if "/" in name or "\\" in name or not name.endswith(".html") or name.startswith("."):
            raise SystemExit("--pilot_page は、pilot/ の中の .html のファイル名だけを書く（例 onestroke_pilot_set2.html）")
        globals()["PILOT_PAGE"] = HERE / "pilot" / name
    if args.pilot and not PILOT_PAGE.is_file():
        raise SystemExit(f"--pilot の画面（pilot/{PILOT_PAGE.name}）がありません。build_onestroke_pilot.py で作ってください")
    global KEY, LOCAL_ONLY
    if args.key:
        KEY = args.key
    LOCAL_ONLY = args.local
    print("推定器を読み込み中…", flush=True)
    DECODERS = Decoders()
    host = "127.0.0.1" if args.local else "0.0.0.0"
    ip = "127.0.0.1" if args.local else lan_ip()
    print("\n=== なぞり入力 Web アプリ ===")
    print(f"収集 : http://{ip}:{args.port}/?key={KEY}")
    print(f"文章 : http://{ip}:{args.port}/sentences?key={KEY}")
    print(f"デモ : http://{ip}:{args.port}/demo?key={KEY}")
    if args.pilot:
        print(f"一筆 : http://{ip}:{args.port}/pilot?key={KEY}  （一筆の試し。画面: {PILOT_PAGE.name}。記録の保存先: {PILOT_DIR}）")
        print("       試しの間は、サーバーを起動し直さない（合言葉が変わり、開いている画面から送れなくなる）")
    if COLLECT_OS:
        print(f"一筆の収集: 文の組 {','.join(OS_SETS)}、1 回 {OS_BATCH} 文。進み具合: http://127.0.0.1:{args.port}/api/os_stats?key={KEY}")
    print(f"QR   : http://127.0.0.1:{args.port}/qr?key={KEY}  （この Mac のブラウザで開く）")
    n = len(session_words("CONFIG")["trials"])
    print(f"出題: 最小対 {args.pairs}（本番 {n} 語）")
    names = {"common": "共通の 40 文", "eval2": "測るための追加の文", "train": "その人だけの学習用の文"}
    n_sent = sum(min(k, len(set_source(name))) if k else len(set_source(name)) for name, k in sets)
    print("文章: " + " → ".join(f"{names[name]}{f'（{k} 文）' if k else ''}" for name, k in sets)
          + f"　合わせて最大 {n_sent} 文（目安 {minutes_text(n_sent)} 分）。その人が終えた文は{'もう一度出す' if args.redo else '出さない'}")
    print(f"途中で指が離れたなぞりのやり直し（--check_cut）: {'有効' if args.check_cut else '無効'}")
    print(f"データの保存先: {DATA}")
    if not args.local:
        print("注意: 同じネットワークの端末から接続できます。使い終わったら Ctrl+C で止めてください。")
    print(flush=True)
    import uvicorn
    if args.os_multi:                                     # 使っていない接続を既定の 5 秒で閉じると、線と線の間が空いたときに最初の送信が落ちることがあった（2026-12-15）
        uvicorn.run(app, host=host, port=args.port, log_level="warning", timeout_keep_alive=75)
        return
    uvicorn.run(app, host=host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
