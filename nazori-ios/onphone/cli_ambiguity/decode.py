"""固定した二択が実際の自由な探索でも再現するかを調べる。"""

import json
from pathlib import Path
import subprocess

phone = Path(__file__).resolve().parents[1]
d = phone / "work/ambiguity"
probes = json.loads((d / "probes.json").read_text())
examples = [
    dict(id=str(i), strokes=x["strokes"])
    for i, x in enumerate(probes)
    if (x["context"] == "alone" and x["speed"] in ("fast", "slow"))
    or (x["context"] != "alone" and x["speed"] == "original")
]
(d / "free_input.json").write_text(json.dumps(examples, allow_nan=False))
subprocess.run(
    [d / "measure", "../Model", d / "free_input.json", d / "free.json", "0.25", "time"], cwd=phone, check=True
)
