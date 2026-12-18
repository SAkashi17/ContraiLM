import re
from pathlib import Path
OUT = Path(__file__).resolve().parent
lines = (OUT / "tables.md").read_text(encoding="utf-8").split("\n")
out = []
for ln in lines:
    if "| — | 測っていない | — | — | — | — | — |" in ln:
        continue
    m = re.match(r"^\| (\w+) \| (m1|m2) \| (\w+) \| ([\d.]+) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \| (.+?) \|$", ln)
    if m and "（主の値と同じ）" in m.group(8):
        ln = f"| {m.group(1)} | {m.group(2)} | {m.group(3)} | {m.group(4)} | {m.group(5)} | {m.group(6)} | {m.group(7)} | 主の値と同じ | 同じ | 同じ |"
    out.append(ln)
txt = "\n".join(out)
txt = txt.replace("### 表 1　読みの一致・文の一致・文字誤り率（合計）。モデルごとに決めた α での値（rows から出し直し）",
                  "### 表 1　読みの一致・文の一致・文字誤り率（合計）。モデルごとに決めた α での値（rows から出し直し。m2 は chunk と one だけ測ってある。lift1・lift2・lift1r・cut1・onep は m1 だけ。共通の α=0.5 は m1 の chunk・one・lift1・lift2 だけ）")
(OUT / "tables_final.md").write_text(txt, encoding="utf-8")
print(txt)
