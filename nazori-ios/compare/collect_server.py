"""新しい 100 文（new_sentences.json）を、既存の「続けてなぞる収集」の画面（iPhone の配置）で配る。nazori/ のファイルは変えない。
記録は new_data/ に保存する（線の座標が入る。外に出さない）。引数は server.py と同じものを足せる（--local・--port・--key・--pilot_dir）。"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True                                     # nazori/ に __pycache__ を作らない
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "nazori/webapp"))
import server  # noqa: E402
import uvicorn  # noqa: E402

T = json.loads((HERE / "new_sentences.json").read_text(encoding="utf-8"))["trials"]
server.os_items = lambda name, pid: [[f"new:{s['id']}", server.os_band(s["reading"]), s["surface"], s["reading"]] for s in T]   # 全員同じ順
run = uvicorn.run


def start(app, **kw):
    server.OS_SETS = ("ios-compare-new",)                          # 記録の note に残る組の名前
    run(app, **kw)


uvicorn.run = start
extra = sys.argv[1:] + ([] if "--pilot_dir" in sys.argv else ["--pilot_dir", str(HERE / "new_data")])
sys.argv = ["server.py", "--collect_os", "--os_multi", "--os_batch", "20", *extra]
server.main()
