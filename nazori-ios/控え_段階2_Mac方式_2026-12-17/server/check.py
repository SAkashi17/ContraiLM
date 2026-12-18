"""サーバーの確かめ：本人の線（180 文。開発に何度も使ったもの）を、キーボードと同じ形で送り、正しく読めた数と時間を出す。線は Mac の外に出さない。
  ~/venvs/nazori/bin/python nazori-ios/server/check.py [何文おきか]"""
import json, sys, time, urllib.error, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "compare")]
import data, new_run, score
RUN = f"check-{time.time_ns()}"                # 毎回ちがう名前にする（サーバーは、同じ名前の古い番号を断る）
KEY = (HERE / "key.txt").read_text().strip(); URL = "http://127.0.0.1:8010/api/read"


def post(body, key=KEY):
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json", "x-key": key}), timeout=30) as r: return r.status, json.load(r)
    except urllib.error.HTTPError as e: return e.code, json.load(e)


if __name__ == "__main__":
    ok3 = ok = 0; T = []; items = (data.load(("m2", "c1", "s40")) + new_run.load())[:: int(sys.argv[1]) if len(sys.argv) > 1 else 1]
    for n, i in enumerate(items, 1):
        iphone = i["layout"] == "iphone-ja-v1"; t = time.time(); c, r = post({"layout": i["layout"], "client": RUN, "seq": n, "strokes": [s.tolist() for s in i["strokes"]]}); T.append(time.time() - t)
        assert c == 200, (c, r); k = [score.kata(x["reading"]) for x in r["cands"]]; g = score.kata(i["reading"]); ok += k[0] == g; ok3 += g in k[:4]
        if n % 60 == 0: print(n, ok, flush=True)
    T.sort(); print(f"1 位 {ok}/{len(items)}、候補 4 つの中 {ok3}/{len(items)}、時間 中央値 {T[len(T) // 2]:.2f} 秒・95% {T[int(len(T) * .95)]:.2f} 秒・最大 {T[-1]:.2f} 秒")
    print("合言葉なし", post({}, "x")[0], "／ 壊れた線", post({"layout": "iphone-ja-v1", "client": "a", "seq": 1, "strokes": [[["a"]]]}), "／ 線なし", post({"layout": "iphone-ja-v1", "client": "a", "seq": 1, "strokes": []})[0])
