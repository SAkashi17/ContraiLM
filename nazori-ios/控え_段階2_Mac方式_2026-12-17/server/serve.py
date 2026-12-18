"""なぞり文入力キーボードの線を、Mac で読むサーバー（一体型「なぞり→文」モデル）。2026-12-17

  ~/venvs/nazori/bin/python nazori-ios/server/serve.py --setup   # 最初に 1 回：合言葉と Mac の名前を、キーボードのコードに書き込む（そのあと Xcode で作り直す）
  ~/venvs/nazori/bin/python nazori-ios/server/serve.py           # 動かす。同じ Wi-Fi の iPhone から使える
  ~/venvs/nazori/bin/python nazori-ios/server/serve.py --local   # シミュレータだけで使う（外の端末からはつながらない）
モデルの差し替え：--model と --enc に、重みのファイルを書く（既定は、いまの有力候補 R3_G と LL1）。nazori/llm は読むだけ。

・線は、指を離すたびに全部まとめて送られ、そのつど最初から読み直す。新しい線が届いたら、前の計算は途中でやめる。
・なぞった線も、読んだ文も、保存しない（端末のログにも出さない）。
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
NAZORI = HERE.parents[1] / "nazori"
LLM = NAZORI / "llm"
sys.path[:0] = [str(LLM), str(NAZORI / "common")]

import numpy as np                                                   # noqa: E402
import torch                                                         # noqa: E402
from fastapi import FastAPI, HTTPException, Request                  # noqa: E402
from fastapi.responses import JSONResponse                           # noqa: E402

import decode2                                                       # noqa: E402
import distill                                                       # noqa: E402
from encoder import greedy                                           # noqa: E402
from feats import featurize                                          # noqa: E402
from onestroke import iphone_to_v1                                   # noqa: E402
from swipe_llm import pad_feats                                      # noqa: E402

KEY_FILE = HERE / "key.txt"                                          # 合言葉。--setup で作る
SWIFT = HERE.parent / "Shared" / "ServerAddress.swift"
KEY = ""
MAX_STROKES, MAX_POINTS, MAX_FRAMES = 40, 6000, 1024                  # 学習で見た長さ（1 文 1,024 フレーム）まで
LAYOUTS = {"iphone-ja-v1": iphone_to_v1, "qwerty-v1": lambda a: a}


class Stale(Exception):
    """もっと新しい線が届いたので、この計算はやめる。"""


_guide = decode2.CTCGuide
_now = threading.local()


class Guide(_guide):
    """CTC の採点のたびに、新しい線が届いていないかを見る（届いていたら計算をやめる）。点数は変えない。"""

    def score(self, reading, done):
        if _now.stale():
            raise Stale
        return super().score(reading, done)


decode2.CTCGuide = Guide


class Reader:
    def __init__(self, model: Path, enc: Path, device: str):
        distill.ENC = enc
        self.device = device
        self.model, self.tok, _ = distill.load_model(model, device)
        self.lock = threading.Lock()                                  # 計算は 1 つずつ
        self.latest: dict[str, int] = {}                              # 端末 → いちばん新しい番号
        self.read([np.array([[0.0, 1.0, 0.0], [4.0, 1.0, 0.2], [8.0, 0.0, 0.5]])], "", 0)   # 1 回動かして、初回の遅れをなくす

    def read(self, strokes: list[np.ndarray], client: str, seq: int) -> dict:
        _now.stale = lambda: self.latest.get(client, 0) > seq
        with self.lock:
            if _now.stale():
                raise Stale
            t = time.perf_counter()
            feats = [featurize(s) for s in strokes]
            if sum(len(f) for f in feats) > MAX_FRAMES:
                raise ValueError("文が長すぎます。短く区切ってなぞってください。")
            x, lens = pad_feats(feats)
            with torch.no_grad():
                lp, ol = self.model.encoder(x.to(self.device), lens.to(self.device))
            lp = lp.float().cpu()
            roma = [greedy(lp[j], int(ol[j])) for j in range(len(feats))]
            c = decode2.decode_reading_first(self.model, self.tok, feats, self.device, beams=8, alpha=0.25, n_read=4, sbeams=2)
            return {"romaji": roma, "cands": [{"reading": k["reading"], "surface": k["surface"] or k["reading"]} for k in c if k["reading"]],
                    "ms": round((time.perf_counter() - t) * 1000)}


READER: Reader | None = None
ARGS = argparse.Namespace(model="", enc="", device="")


@asynccontextmanager
async def lifespan(_):
    global READER
    READER = Reader(Path(ARGS.model), Path(ARGS.enc), ARGS.device)
    print("準備ができました。", flush=True)
    yield


app = FastAPI(title="nazori-reader", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def check_key(request: Request) -> None:
    k = request.headers.get("x-key") or ""
    if not secrets.compare_digest(k.encode(), KEY.encode()):
        raise HTTPException(403, "合言葉が違います。serve.py --setup のあとに、キーボードを作り直してください。")


def parse(body: dict) -> tuple[list[np.ndarray], str, int]:
    """送られてきた線を確かめて、学習の配置の座標に直す。"""
    try:
        conv, client, seq, raw = LAYOUTS[body["layout"]], str(body["client"])[:40], int(body["seq"]), body["strokes"]
        if not 1 <= len(raw) <= MAX_STROKES or sum(len(s) for s in raw) > MAX_POINTS:
            raise ValueError
        out = []
        for s in raw:
            a = np.array(s, dtype=float)
            if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or (np.abs(a[:, :2]) > 30).any() or (np.diff(a[:, 2]) < 0).any():
                raise ValueError
            out.append(conv(a))
        return out, client, seq
    except (KeyError, TypeError, ValueError, OverflowError):
        raise HTTPException(400, "線を読み取れませんでした。もう一度なぞってください。") from None


@app.post("/api/read")
def api_read(body: dict, request: Request):
    check_key(request)
    strokes, client, seq = parse(body)
    READER.latest[client] = max(seq, READER.latest.get(client, 0))
    try:
        return READER.read(strokes, client, seq)
    except Stale:
        return JSONResponse({"stale": True}, status_code=409)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/api/ping")
def api_ping(request: Request):
    check_key(request)
    return {"ok": True}


def setup(port: int) -> None:
    """合言葉を作り、Mac の名前（○○.local）と一緒に、キーボードのコードに書き込む。"""
    key = KEY_FILE.read_text().strip() if KEY_FILE.exists() else secrets.token_urlsafe(12)
    if not KEY_FILE.exists():
        KEY_FILE.write_text(key + "\n")
        KEY_FILE.chmod(0o600)
    name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True, check=True).stdout.strip()
    q = lambda v: json.dumps(v)                                       # noqa: E731
    SWIFT.write_text(f'''/// 読み取りサーバー（server/serve.py）の場所。`serve.py --setup` が書くので、手では直さない。人に配るときは、合言葉を作り直す。
enum ServerAddress {{
    #if targetEnvironment(simulator)
    static let host = "localhost"
    #else
    static let host = {q(name + ".local")}
    #endif
    static let port = {port}
    static let key = {q(key)}
}}
''', encoding="utf-8")
    print(f"書き込みました: {SWIFT.relative_to(HERE.parent)}（Mac の名前 {name}.local、ポート {port}）。Xcode でキーボードを作り直してください。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true", help="合言葉と Mac の名前を、キーボードのコードに書き込んで終わる")
    ap.add_argument("--local", action="store_true", help="この Mac のシミュレータだけで使う（127.0.0.1）")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--model", default=str(LLM / "results/distill3/R3_G.pt"))
    ap.add_argument("--enc", default=str(LLM / "results/lg_enc_LL1_rw.pt"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    if a.setup:
        setup(a.port)
        return
    global KEY
    if not KEY_FILE.exists() or not SWIFT.exists():
        raise SystemExit("先に serve.py --setup を 1 回動かしてください")
    KEY = KEY_FILE.read_text().strip()
    for p in (a.model, a.enc):
        if not Path(p).is_file():
            raise SystemExit(f"重みのファイルがありません: {p}")
    ARGS.model, ARGS.enc, ARGS.device = a.model, a.enc, a.device
    torch.set_num_threads(4)
    print(f"モデル {Path(a.model).name} ＋ {Path(a.enc).name}（{a.device}）を読み込み中…", flush=True)
    print("シミュレータだけで使えます。" if a.local else "同じ Wi-Fi の iPhone から使えます。終わったら Ctrl+C で止めてください。")
    print(flush=True)
    import uvicorn
    uvicorn.run(app, host="127.0.0.1" if a.local else "0.0.0.0", port=a.port, log_level="warning", timeout_keep_alive=75)


if __name__ == "__main__":
    main()
