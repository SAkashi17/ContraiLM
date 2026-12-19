"""同一入力の対で正解の出入りと速度を集計する。保存するのは集計値と文番号だけ。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean, median


def percentile(samples, fraction):
    x = sorted(samples)
    index = fraction * (len(x) - 1)
    i = int(index)
    return x[i] + (index - i) * (x[min(i + 1, len(x) - 1)] - x[i])


def changes(pairs, hit):
    return dict(gained=[a["number"] for a, b in pairs if not hit(a) and hit(b)],
                lost=[a["number"] for a, b in pairs if hit(a) and not hit(b)])


def timing(pairs, field):
    old, new = [[p[i][field] for p in pairs] for i in (0, 1)]
    def stats(x):
        return dict(median=median(x), p95=percentile(x, .95), mean=mean(x))
    # 入力ごとの差をペアのまま再抽出。測定日の違いや他の入力者への一般化は含まない。
    diff = [b - a for a, b in zip(old, new)]
    rng = random.Random(20261220)
    samples = [median(rng.choices(diff, k=len(diff))) for _ in range(5000)]
    orders = {key: median(b[field] - a[field] for a, b in pairs if a["first"] == flag)
              for key, flag in [("standard_first", True), ("early_first", False)]}
    return dict(standard=stats(old), early=stats(new), median_change_pct=100*(median(new)/median(old)-1),
                paired_median=median(diff), paired_ci=[percentile(samples, p) for p in (.025, .975)],
                slower=sum(x > 0 for x in diff), order_medians=orders)


def summarize(rows, size, chars):
    by_key = {(r["number"], r["early"]): r for r in rows}
    if len(by_key) != len(rows) or len(rows) != size * 2:
        raise ValueError("入力の重複または欠落")
    pairs = [(by_key[i, False], by_key[i, True]) for i in range(1, size + 1)]
    if any(a["first"] == b["first"] or not a["sameTop"] or a["outsideKept"] for a, b in pairs):
        raise ValueError("標準設定の出力または測定順を確認してください")
    tests = dict(before=lambda r: r["before"] > 0, inside=lambda r: r["rank"] > 0,
                 top3=lambda r: 0 < r["rank"] <= 3, top1=lambda r: r["rank"] == 1)
    result = dict(n=size, chars=chars, changes={k: changes(pairs, hit) for k, hit in tests.items()},
                  timing={k: timing(pairs, k) for k in ("ms", "search")})
    for key, group in zip(("standard", "early"), zip(*pairs)):
        edits = sum(r["edits"] for r in group)
        result[key] = dict(**{k: sum(hit(r) for r in group) for k, hit in tests.items()},
                           edits=edits, cer=edits / chars, stages=Counter(r["lostAt"] for r in group),
                           outside_kept=sum(r["outsideKept"] > 0 for r in group),
                           outside_gold=[r["number"] for r in group if r["outsideGold"]],
                           same_top=sum(r["sameTop"] for r in group),
                           same_list=sum(r["sameList"] for r in group))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    data = {}
    audit = args.folder / "losses.json"
    losses = json.loads(audit.read_text()) if audit.exists() else None
    for name, size in (("golden_real", 180), ("short_all", 250)):
        gold = json.loads((Path(__file__).resolve().parents[1] / "work" / (name + ".json")).read_text())
        if len(gold) != size:
            raise ValueError("開発データの件数が違います")
        rows = json.loads((args.folder / (name + ".json")).read_text())
        if losses is not None:
            stages = {(e["number"], e["early"]): e["stage"] for e in losses if e["dataset"] == name}
            missing = {(r["number"], r["early"]) for r in rows if not r["before"]}
            if stages.keys() != missing:
                raise ValueError("再検査の対象が一致しません")
            for r in rows:
                if not r["before"]:
                    r["lostAt"] = stages[r["number"], r["early"]]
        data[name] = summarize(rows, size, sum(len(r["reading"]) for r in gold))
    with (args.folder / ("verified.json" if losses is not None else "summary.json")).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    for name, table in data.items():
        print(name, table)
