"""送った線と、シミュレータに届いたタッチの差（座標は出さず、差だけを出す）： fidelity.py <lines.json> <touches.json>"""
import json, sys
import numpy as np
A = [np.array(s) for i in json.load(open(sys.argv[1])) for s in i["strokes"]]; B = [np.array(s) for s in json.load(open(sys.argv[2]))]
r, dt, miss = [], [], []
for a, b in zip(A, B):
    b = b[np.concatenate([[True], np.diff(b[:, 2]) > 0])]; ta, tb = a[:, 2] - a[0, 2], b[:, 2] - b[0, 2]
    r += list(np.hypot(*(np.column_stack([np.interp(ta, tb, b[:, j]) for j in (0, 1)]) - a[:, :2]).T)); dt.append(abs(tb[-1] - ta[-1]) * 1000)
    miss.append(sum(np.min(np.hypot(*(b[:, :2] - p[:2]).T)) > 0.35 for p in a) / len(a))          # 届いた点の中に同じ場所がない点（画面の 1/3 pt で丸められる）
print(f"線 {len(A)} → {len(B)}、位置の差（同じ時刻で比べて）中央 {np.median(r):.2f}・90% {np.percentile(r, 90):.2f}・最大 {np.max(r):.1f} pt、"
      f"線の長さの差 中央 {np.median(dt):.1f}・最大 {max(dt):.1f} ms、届かなかった点 {np.mean(miss):.2%}")
