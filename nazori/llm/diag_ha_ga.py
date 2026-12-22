"""混合版の「は／が」6 文を、開発用 Swift と同じ演算の途中の点数まで調べる。

python diag_ha_ga.py build
python diag_ha_ga.py run
python diag_ha_ga.py summarize
一時コピーにだけ計測を挿入する。入力文・軌跡・候補文は出力ファイルに含めない。
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

from diag_lm import kata

HERE = Path(__file__).resolve().parent
IOS = HERE.parents[1] / "nazori-ios"
PHONE = IOS / "onphone"
ROOT = HERE / "results/adjacent_contrast"
MODEL = ROOT / "mixed/swift/mixed_mean"
OUT = ROOT / "ha_ga"


def instrument(source):
    additions = [
        ("private struct Hypothesis {", "struct Hypothesis {\n        var lmSteps: [Double] = []"),
        ("in top(settings.beams, of: next[i]", "in top(min(settings.beams, probe.parentLimit), of: next[i]"),
        ("c.score += Double(value)\n                    let ends",
         "c.score += Double(value)\n                    c.lmSteps.append(Double(value))\n                    let ends"),
        ("            // 点数は書き進めるほど",
         "            probe.step(step, found, kept, live, done, settings)\n            // 点数は書き進めるほど"),
        ("        var found = zip(readings, surfaces)",
         "        probe.record(readings, surfaces, guide, vocabulary, settings)\n        var found = zip(readings, surfaces)"),
    ]
    for old, new in additions:
        if source.count(old) != 1:
            raise ValueError("SentenceReader.swift の計測位置を確認してください")
        source = source.replace(old, new)
    return source


def build(destination=OUT):
    device = IOS / "OnDevice"
    files = sorted(p for p in device.glob("*.swift") if p.stem not in ("DeviceReader", "SentenceReader"))
    framework = PHONE / "xcframework/build-apple/llama.xcframework/macos-arm64_x86_64"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "SentenceReader.swift"
        src.write_text(instrument((device / src.name).read_text()))
        subprocess.run(["swiftc", "-O", "-swift-version", "5", "-module-cache-path", Path(tmp) / "modules",
                        "-F", framework, "-framework", "llama", "-framework", "Accelerate",
                        "-Xlinker", "-rpath", "-Xlinker", framework, *files, src,
                        PHONE / "cli_ha_ga/main.swift", "-o", destination / "probe"], check=True)


def inputs():
    from eval_adjacent import ha_ga_only

    truth = json.loads((PHONE / "work/golden_real.json").read_text())
    saved = json.loads((MODEL / "golden_real.json").read_text())
    old = {r["id"]: r for r in saved}
    if len(old) != len(saved) or len(old) != 180 or set(old) != {r["id"] for r in truth}:
        raise ValueError("開発用 180 文の ID を確認してください")
    rows = []
    for i, row in enumerate(truth, 1):
        ans = old[row["id"]]
        gold, top = kata(row["reading"]), ans["cands"][0][0]
        if not ha_ga_only(gold, top):
            continue
        j = next(k for k, (a, b) in enumerate(zip(gold, top)) if a != b)
        rows.append(dict(number=i, strokes=row["strokes"], gold=gold, position=j+1,
                         candidates=ans["cands"], points=ans["points"]))
    if len(rows) != 6:
        raise ValueError("対象の件数を確認してください")
    return rows


def run():
    rows = inputs()
    proc = subprocess.run([OUT / "probe", MODEL, IOS / "Model/lexicon.bin"],
                          input=json.dumps(rows, ensure_ascii=False), text=True, stdout=subprocess.PIPE, check=True)
    results = json.loads(proc.stdout)
    if [r["number"] for r in results] != [r["number"] for r in rows]:
        raise ValueError("文の対応が一致しません")
    for r in results:
        if not r["sameCandidates"] or r["maxDifference"] > .001:
            raise ValueError(f'前回の候補または点数が一致しません。文番号 {r["number"]}、差 {r["maxDifference"]}')
    (OUT / "scores.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print("再現した文数", len(rows), "総合点の最大差", max(r["maxDifference"] for r in results))


def differences(row):
    """正解−実際の 1 位。候補外では正解と誤りの両方を同じ条件で固定して比較する。"""
    normal = row["normal"]
    if not row["sameCandidates"] or row["maxDifference"] > .001 or normal["wrongRank"] != 1:
        raise ValueError("標準探索の再現に失敗しました")
    if normal["goldRank"]:
        gold, wrong = normal["gold"], normal["wrong"]
        source = "standard"
    else:
        gold, wrong = row["forced"]["gold"], row["forcedWrong"]["gold"]
        source = "forced_pair"
        if not row["forced"]["forced"] or not row["forcedWrong"]["forced"]:
            raise ValueError("両方の読みを固定してください")
    for score in (gold, wrong):
        values = ((score["lm"], score["before"] + score["during"] + score["after"]),
                  (score["weighted"], score["ctc"] * normal["alpha"]),
                  (score["reading"], score["lm"] + score["weighted"]),
                  (score["total"], score["reading"] + score["surface"] + score["lexicon"]))
        if not score["exactKana"] or not all(math.isclose(a, b, abs_tol=1e-6) for a, b in values):
            raise ValueError("誤り位置のトークン境界またはスコア内訳が一致しません")
    fields = ("before", "during", "after", "lm", "ctc", "weighted", "reading", "surface", "lexicon", "total")
    diff = {key: gold[key] - wrong[key] for key in fields}
    diff["fixed_without_ctc"] = diff["total"] - diff["weighted"]
    return dict(number=row["number"], intended=row["intended"], position=row["position"],
                rank=normal["goldRank"] or None, source=source, gold_minus_wrong=diff,
                rank_without_ctc=row["noCTC"]["goldRank"] or None)


def summarize():
    scores = json.loads((OUT / "scores.json").read_text())
    summary = [differences(r) for r in scores]
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    for r in summary:
        print(r["number"], r["source"], r["rank"], r["rank_without_ctc"],
              {k: round(v, 3) for k, v in r["gold_minus_wrong"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "run", "summarize"])
    args = ap.parse_args()
    if args.mode == "build":
        build()
    elif args.mode == "run":
        run()
    else:
        summarize()
