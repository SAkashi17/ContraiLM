"""同じ実測線を一本ずつ認識した結果の連結と、全文を一括認識した結果を対にする。"""

from collections import Counter

import jaconv
import numpy as np

from analyze import by_id, compare, distance, out, read, work


def key(stroke):
    x = np.array(stroke, dtype=np.float64)
    x[:, 2] -= x[0, 2]
    return tuple(map(tuple, np.round(x, 6)))


def main():
    short, long = read(work / "short_all.json"), read(work / "golden_real.json")
    index = {key(g["strokes"][0]): i for i, g in enumerate(short)}
    assert len(index) == len(short) == 250
    pairs = []
    for i, x in enumerate(long):
        indices = [index.get(key(stroke)) for stroke in x["strokes"]]
        if None in indices or len(indices) < 2:
            continue
        truth = jaconv.hira2kata(x["reading"])
        assert jaconv.hira2kata("".join(short[j]["reading"] for j in indices)) == truth
        for stroke, j in zip(x["strokes"], indices):
            a, b = np.array(stroke), np.array(short[j]["strokes"][0])
            assert np.array_equal(a[:, :2], b[:, :2])
            assert np.allclose(np.diff(a[:, 2]), np.diff(b[:, 2]), rtol=0, atol=1e-9)
        pairs.append((i, indices, truth))
    print(
        "全文", len(pairs), "線", sum(len(ix) for _, ix, _ in pairs), "かな", sum(len(g) for _, _, g in pairs)
    )
    for flag, field, name in [
        ("full", "cands", "X_full"),
        ("full", "before", "X_nolex"),
        ("noctc", "cands", "X_noctc"),
        ("noctc", "before", "X_noctc_nolex"),
    ]:
        a = by_id(read(out / f"short_all_{flag}.json"), [g["id"] for g in short])
        b = by_id(read(work / f"ablation/{name}.json"), [g["id"] for g in long])
        x = ["".join((a[j][field] or [[""]])[0][0] for j in ix) for _, ix, _ in pairs]
        y = [(b[i]["cands"] or [[""]])[0][0] for i, _, _ in pairs]
        truth = [g for _, _, g in pairs]
        before, after = [[distance(p, g) for p, g in zip(pred, truth)] for pred in (x, y)]
        print(
            name,
            compare([n == 0 for n in before], [n == 0 for n in after]),
            "誤り文字数",
            sum(before),
            sum(after),
            "誤り数 減/同/増",
            Counter(int(q > p) - int(q < p) for p, q in zip(before, after)),
        )


if __name__ == "__main__":
    main()
