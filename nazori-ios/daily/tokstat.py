import json, sys, re, pickle
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent)); import build_chat as b
C = Counter(); ex = {}; nx = defaultdict(Counter)
for l in open("chat.jsonl", encoding="utf-8"):
    s = json.loads(l)["surface"]; ws = b.words(s)
    for i, w in enumerate(ws):
        if re.search("[一-龯々]", w[0]): C[w[:2]] += 1; ex.setdefault(w[:2], s); nx[w[:2]][ws[i + 1][0] if i + 1 < len(ws) else "$"] += 1
pickle.dump((C, ex, nx), open(sys.argv[1], "wb"))
