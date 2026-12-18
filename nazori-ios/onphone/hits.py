"""sel.sh が残した 1 個ずつの合否（work/hit_*.txt）で、2 つのモデルを比べる。 python3 hits.py 相手 名前 …"""
import sys
from math import comb
from pathlib import Path
W = Path(__file__).resolve().parent / "work"; K = ("conv", "chunk", "phr", "word", "syn400"); L = lambda m, s: (W / f"hit_{m}_{s}.txt").read_text()
def mc(a, b): p, m = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b)); n = p + m; return f"+{p}／−{m} p={min(1, 2 * sum(comb(n, k) for k in range(min(p, m) + 1)) / 2 ** n) if n else 1:.2g}"
b = sys.argv[1]
for n in sys.argv[2:]: print(n, "対", b, "｜全部", mc("".join(L(n, s) for s in K), "".join(L(b, s) for s in K)), "｜", "、".join(f"{s} {mc(L(n, s), L(b, s))}" for s in K))
