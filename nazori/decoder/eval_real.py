"""Web アプリで集めた実データ（webapp/data/traces/*.jsonl）で、SHARK2 と CTC を評価する。

対象: 本番（phase = trial）で「OK・次へ」を押したなぞり（status = accepted）。
集計: 1位・3位以内の正解率（全体・種類別・参加者別）、なぞりの時間と道のり。
パラメータ（σ・λ）は合成データで決めた値のまま使う（実データでの調整は別途）。

使い方:  python eval_real.py   → results/real_eval.json と画面への要約
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from keyboard import key_positions  # noqa: E402
from ctc_data import featurize  # noqa: E402
from eval_ctc import CTCLexiconDecoder, load_model  # noqa: E402
from shark2 import Shark2  # noqa: E402
import testsets  # noqa: E402

TRACES = HERE.parent / "webapp" / "data" / "traces"


def load_trials():
    out = []
    for p in sorted(TRACES.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if (r.get("task", "words") != "sentences"            # 文章モードの文節は除く（単語モードだけ）
                    and r["phase"] == "trial" and r["status"] == "accepted" and len(r["points"]) >= 2):
                out.append(r)
    return out


def main():
    trials = load_trials()
    if not trials:
        print("実データがまだありません（webapp/data/traces/ に本番のなぞりがない）")
        return
    entries = testsets.entries_for("ja")
    shark = Shark2(entries, key_positions())
    model = load_model("ctc_ja_collapsed")
    ctc = CTCLexiconDecoder(entries, "collapsed", ("hepburn", "kunrei"))

    stats = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))   # 手法 → 集計単位 → [1位, 3位以内, 件数]
    durations, lengths = [], []
    for r in trials:
        traj = np.asarray(r["points"], dtype=float)
        gold = r["word_id"]
        durations.append(traj[-1, 2] - traj[0, 2])
        lengths.append(float(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1).sum()))
        raw = shark.raw_distances(traj)
        res_s = [i for i, _ in shark.score(raw, 0.03, 0.25, 0.25, prune_sigma=1e9, topk=3)]
        with torch.no_grad():
            x = torch.from_numpy(featurize(traj)).unsqueeze(0)
            lp, ol = model(x, torch.tensor([x.shape[1]]))
        idx = ctc.candidates(traj)
        res_c = ctc.rank(idx, ctc.loglik(lp[0, : int(ol[0])], idx), 0.25, topk=3)
        for name, res in (("shark2", res_s), ("ctc", res_c)):
            for unit in ("全体", f"種類:{r['category']}", f"参加者:{r['pid']}", f"組:{r['set']}"):
                s = stats[name][unit]
                s[0] += bool(res) and res[0] == gold
                s[1] += gold in res[:3]
                s[2] += 1

    out = {name: {u: {"top1": a / n, "top3": b / n, "n": n} for u, (a, b, n) in d.items()} for name, d in stats.items()}
    out["gesture"] = {"n": len(trials), "duration_s_median": float(np.median(durations)),
                      "path_len_keys_median": float(np.median(lengths)),
                      "speed_keys_per_s_median": float(np.median(np.array(lengths) / np.maximum(durations, 1e-3)))}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "real_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"本番のなぞり {len(trials)} 件")
    for unit in sorted(out["ctc"], key=lambda u: (u != "全体", u)):
        s, c = out["shark2"][unit], out["ctc"][unit]
        print(f"  {unit:20s} n={c['n']:4d}  SHARK2 1位 {s['top1']*100:5.1f}%  CTC 1位 {c['top1']*100:5.1f}%  "
              f"（3位以内 {s['top3']*100:5.1f}% / {c['top3']*100:5.1f}%）")
    g = out["gesture"]
    print(f"  なぞりの時間（中央値）{g['duration_s_median']:.2f} 秒、道のり {g['path_len_keys_median']:.1f} キー、"
          f"速さ {g['speed_keys_per_s_median']:.1f} キー/秒")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
