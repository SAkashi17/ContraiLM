"""計測画面のUSB出力のうち、12問の数値だけを集計。未完了・重複のある記録は混ぜない。"""
import json
import math
from pathlib import Path
from statistics import mean, median

out=Path(__file__).resolve().parents[1]/"work/adaptive"


def parse(lines):
    rows=[]
    for line in lines:
        if not line.startswith("CORRECTION "): continue
        _,idx,card,assist,seconds,count,edit,ok=line.split()
        r=dict(idx=int(idx),card=int(card),assist=int(assist),seconds=float(seconds),
               count=int(count),edit=int(edit),ok=int(ok))
        if (r["idx"]!=len(rows) or r["card"]!=len(rows)%6 or r["assist"] not in (0,1)
            or r["edit"] not in (0,1) or r["ok"] not in (0,1) or r["edit"]>r["assist"]
            or not math.isfinite(r["seconds"]) or r["seconds"]<=0 or r["count"]<1):
            raise ValueError("設問順序・記録値を確認してください")
        rows.append(r)
    if len(rows)!=12 or len({(r["card"],r["assist"]) for r in rows})!=12:
        raise ValueError("両条件が揃った12問分を指定してください")
    return rows


def summarize(rows):
    paired={i for i in range(6) if all(r["ok"] for r in rows if r["card"]==i)}
    report={}
    for label,cards in (("all",set(range(6))),("absent",{0,1,3,4}),("available",{2,5}),
                        ("absent_after_first",{1,3,4})):
        for mode in (0,1):
            group=[r for r in rows if r["card"] in cards and r["assist"]==mode]
            matched=[r for r in group if r["card"] in paired]
            hits=[r for r in group if r["ok"]]
            result=dict(n=len(group),success=len(hits),used=sum(r["edit"] for r in group),
                        paired=len(matched))
            for var in ("seconds","count"):
                result["paired_median_"+var]=median(r[var] for r in matched) if matched else None
                result["success_mean_"+var]=mean(r[var] for r in hits) if hits else None
            report[f"{label}_{mode}"]=result
    return report


if __name__=="__main__":
    report=summarize(parse((out/"manual.log").read_text().splitlines()))
    (out/"timing.json").write_text(json.dumps(report,indent=2))
    for k,r in report.items(): print(k,r)
