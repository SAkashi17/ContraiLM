"""決めた文や言葉の一覧を、続けてなぞる収集の画面（iPhone の配置）で配る。collect_server.py と同じ仕組みで、一覧と保存先だけを替える。2026-12-18
  ~/venvs/nazori/bin/python collect_any.py <一覧.json> <保存先のフォルダ> <組の名前> [server.py の引数 …]
  一覧は {"trials": [{"id", "surface", "reading"}, …]}。保存先には線の座標が入る（外に出さない）。全員同じ順で出す。"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "nazori/webapp"))
import server  # noqa: E402
import uvicorn  # noqa: E402

items, out, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
T = json.loads(items.read_text(encoding="utf-8"))["trials"]
server.os_items = lambda _name, pid: [[f"{name}:{s['id']}", server.os_band(s["reading"]), s["surface"], s["reading"]] for s in T]
run = uvicorn.run


def start(app, **kw):
    server.OS_SETS = (name,)                                       # 記録の note に残る組の名前
    run(app, **kw)


uvicorn.run = start
out.mkdir(parents=True, exist_ok=True)
sys.argv = ["server.py", "--collect_os", "--os_multi", "--os_batch", "25", *sys.argv[4:], "--pilot_dir", str(out)]
server.main()
