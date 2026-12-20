"""正解表記のある開発例で、未確定状態から正しい表記を選べる件数を数える。"""

from pathlib import Path
import json
import subprocess
import sys

import jaconv

phone = Path(__file__).resolve().parents[1]
work = phone / "work"
out = work / "ambiguity"
nazori = phone.parents[1] / "nazori"
sys.path.insert(0, str(phone.parent / "compare"))
import data
import new_run
import short_run


def read(f):
    return json.loads(f.read_text())


def replay(group, records, path):
    gold = read(work / f"{group}.json")
    pred = read(path)
    assert len(gold) == len(pred) == len(records)
    trials = []
    for g, x, s in zip(gold, pred, records):
        assert g["id"] == x["id"] == s["id"] and g["reading"] == s["reading"]
        if not s["surface"]:
            continue
        goal = jaconv.hira2kata(g["reading"])
        guess = x["cands"][0][0]
        diff = [(a, b) for a, b in zip(guess, goal) if a != b]
        particle = len(guess) == len(goal) and diff in [[("ハ", "ガ")], [("ガ", "ハ")]]
        trials.append(dict(cands=x["cands"], surface=s["surface"], particle=particle))
    result = subprocess.run(
        [out / "replay"], input=json.dumps(trials).encode(), stdout=subprocess.PIPE, check=True
    )
    rows = json.loads(result.stdout)

    def counts(rows):
        return dict(
            n=len(rows),
            top=sum(r["top"] for r in rows),
            menu=sum(r["menu"] for r in rows),
            editable=sum(r["edited"] for r in rows),
            added=sum(r["edited"] and not r["menu"] for r in rows),
            first=sum(r["rank"] == 1 for r in rows),
            offered=sum(r["choices"] > 0 for r in rows),
            actions=sum(r["choices"] for r in rows),
            max_choices=max((r["choices"] for r in rows), default=0),
        )

    print(group, path.stem, counts(rows))
    print("は／が", counts([r for r in rows if r["particle"]]))


def main():
    out.mkdir(exist_ok=True, parents=True)
    shared = phone.parent / "Shared"
    subprocess.run(
        [
            "swiftc",
            "-module-cache-path",
            out / "modules",
            shared / "ReaderError.swift",
            shared / "Conversion.swift",
            shared / "LocalCorrection.swift",
            Path(__file__).parent / "replay/main.swift",
            "-o",
            out / "replay",
        ],
        check=True,
    )
    sentences = data.load(("m2", "c1", "s40")) + new_run.load()
    replay("golden_real", sentences, work / "cur_golden_real.json")
    mixed = nazori / "llm/results/adjacent_contrast/mixed/swift/mixed_mean/golden_real.json"
    if mixed.exists():
        replay("golden_real", sentences, mixed)
    replay("short_all", short_run.load(), out / "short_all_full.json")
    traces = (nazori / "webapp/data/traces/P01.jsonl").read_text().splitlines()
    words = [
        x
        for x in map(json.loads, traces)
        if x["phase"] == "trial" and x["status"] == "accepted" and x.get("task") != "sentences"
    ]
    records = []
    for g in read(work / "pairs.json"):
        word = words[int(g["id"])]
        assert word["points"] == g["strokes"][0]
        records.append(dict(word, id=g["id"]))
    replay("pairs", records, out / "pairs_full.json")


if __name__ == "__main__":
    main()
