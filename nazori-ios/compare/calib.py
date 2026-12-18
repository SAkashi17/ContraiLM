"""再生した線と、届いたタッチを比べる：座標のずれと、時刻の伸び。 python calib.py 送った.json 届いた.json"""
import json, sys
import numpy as np
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
sent = [np.array(s, float) for it in A for s in it["strokes"]]
got = [np.array(s, float) for s in B]
print("線", len(sent), "→", len(got))
cum = lambda p: np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))])
for i, (a, b) in enumerate(zip(sent, got)):
    b = b[np.concatenate([[True], np.diff(b[:, 2]) > 0])]; tb = b[:, 2] - b[0, 2]; ta = a[:, 2] - a[0, 2]
    k = np.polyfit([np.interp(f * cum(a)[-1], cum(a), ta) for f in np.linspace(.05, .95, 19)], [np.interp(f * cum(b)[-1], cum(b), tb) for f in np.linspace(.05, .95, 19)], 1)
    q = np.array([[np.interp(t * k[0] + k[1], tb, b[:, j]) for j in (0, 1)] for t in ta])
    print(f"線{i} 長さ {ta[-1]:.2f} → {tb[-1]:.2f} 秒、伸び {k[0]:.3f} 倍、ずれ {k[1]*1000:.0f} ms、位置の差 中央 {np.median(np.hypot(*(q-a[:,:2]).T)):.2f} pt 最大 {np.max(np.hypot(*(q-a[:,:2]).T)):.1f} pt、点 {len(a)} → {len(b)}、間隔の中央 {np.median(np.diff(tb))*1000:.1f} ms")
