"""iPhone 用の Swift で開発用の線を読む。アプリと最終評価の重みは変更しない。

python replay_adjacent.py X
python replay_adjacent.py ctc_mean contrast_mean
python replay_adjacent.py --run focused targeted_mean matched_mean
python replay_adjacent.py --run timing timed_mean targeted_mean
python replay_adjacent.py --run mixed mixed_mean
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch

from train_adjacent import OUT

PHONE = Path(__file__).resolve().parents[2] / "nazori-ios" / "onphone"
WORK = PHONE / "work"
MODEL = WORK / "models" / "Mall_EC1"
SETS = {"golden_real": 180, "short_all": 250}


def replace_encoder(blob, state):
    """export.py の形式。enc. で始まるテンソルだけ差し替える。"""
    data = bytearray(blob)
    start = 4 + struct.unpack_from("<I", data)[0]
    tensors = json.loads(data[4:start])["tensors"]
    if {k[4:] for k in tensors if k.startswith("enc.")} != set(state):
        raise ValueError("読み取り部の構造が違います")
    for k, w in state.items():
        offset, shape = tensors["enc." + k]
        if list(w.shape) != shape or not torch.isfinite(w).all():
            raise ValueError(k)
        dst = np.frombuffer(data, "<f4", count=w.numel(), offset=start + 4 * offset)
        dst[:] = w.numpy().ravel()
    return data


def replay(run, name):
    base = (MODEL / "reader.bin").read_bytes()
    original = torch.load(OUT / "frozen_X.pt", map_location="cpu")["model"]
    if replace_encoder(base, original) != base:
        raise ValueError("X の読み取り部と Swift の重みが一致しません")
    state = original if name == "X" else torch.load(run / f"{name}.pt", map_location="cpu")["model"]
    dst = run / "swift" / name
    dst.mkdir(parents=True, exist_ok=False)
    with (dst / "reader.bin").open("xb") as f:
        f.write(replace_encoder(base, state))
    for filename in ("vocab.bin", "model.gguf"):
        (dst / filename).symlink_to(MODEL / filename)
    read_swift(dst, name)


def read_swift(dst, name):
    """指定した変換済みモデルを固定の開発用 2 組で再生する。"""
    if any((dst / f"{key}.json").exists() for key in SETS):
        raise FileExistsError(f"再生結果がすでにあります {dst}")
    for dataset, count in SETS.items():
        print(name, dataset, flush=True)
        output = dst / f"{dataset}.json"
        env = {k: v for k, v in os.environ.items()
               if k not in ("ALPHA", "MARGIN", "READINGS", "COST", "BONUS", "NOLEX")}
        # check の標準出力には予測した文が出るため、要約だけ表示する。
        result = subprocess.run(["./work/check", str(dst), "model", f"work/{dataset}.json", "16", "512"],
                                cwd=PHONE, env=dict(env, GPU="16", OUT=str(output)),
                                stdout=subprocess.PIPE, text=True, check=True)
        rows = json.loads(output.read_text())
        if len(rows) != count or not all(r["cands"] for r in rows):
            raise RuntimeError("未処理の入力があります")
        print(next(s for s in result.stdout.splitlines() if s.startswith("正解と同じ読み")), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", choices=("X", "ctc_mean", "contrast_mean", "matched_mean",
                                                 "targeted_mean", "timed_mean", "mixed_mean"))
    ap.add_argument("--run", default="paired")
    args = ap.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".."):
        ap.error("出力名を確認してください")
    torch.set_num_threads(3)
    for model in args.models:
        replay(OUT / args.run, model)
