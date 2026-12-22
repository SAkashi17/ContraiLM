"""3 つの LoRA の実際の更新量を平均してから 8 ビット化する。"""
import argparse
from pathlib import Path

import torch

from lm_adjacent_model import (KL_ARMS, OUT, SOURCES, STANDARD_ARMS, SWIFT, adapt,
                               digest, export, restore, saved_arms)


def combine(states):
    """各 BA の平均を、A は縦結合、B は横結合し個数で割った 1 組で表す。"""
    if not states or any(s.keys() != states[0].keys() for s in states):
        raise ValueError("LoRA の名前が一致しません")
    out = {}
    for key in states[0]:
        parts = [s[key] for s in states]
        if ".lora_A." in key:
            out[key] = torch.cat(parts, 0)
        elif ".lora_B." in key:
            out[key] = torch.cat(parts, 1) / len(parts)
        else:
            raise ValueError(key)
        if not torch.isfinite(out[key]).all():
            raise ValueError("不正な重み")
    return out


def convert(run, arm):
    files = sorted(run.glob(f"{arm}_[0-9]*.pt"))
    checkpoints = [torch.load(p, map_location="cpu") for p in files]
    config = checkpoints[0]["args"]
    if (sorted(config["seeds"]) != sorted(c["seed"] for c in checkpoints)
            or any(c["args"] != config or c["arm"] != arm or c["sources"] != SOURCES for c in checkpoints)):
        raise ValueError("種または学習条件が不一致です")
    adapter = combine([c["adapter"] for c in checkpoints])
    rank = config["rank"] * len(checkpoints)
    name = arm + "_mean"
    m, tok = restore()
    adapt(m, rank)
    if {k for k,p in m.lm.named_parameters() if p.requires_grad} != adapter.keys():
        raise ValueError("LoRA の構造が一致しません")
    m.lm.load_state_dict(adapter, strict=False)
    m.eval()
    merged = m.lm.merge_and_unload(safe_merge=True)
    with (run / f"{name}.pt").open("xb") as f:
        torch.save(dict(adapter=adapter, rank=rank, sources=SOURCES, args=config, arm=arm), f)
    dst = run / "swift" / name
    export(merged, tok, dst)
    for part in ("reader.bin", "vocab.bin"):
        if digest(dst/part) != digest(SWIFT/part):
            raise ValueError("読み取り部または語彙が変わっています")
    if digest(dst/"model.gguf") == digest(SWIFT/"model.gguf"):
        raise ValueError("言語モデルの更新がありません")
    print(name, digest(dst/"model.gguf"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="kana")
    ap.add_argument("--arms", nargs="+", choices=STANDARD_ARMS + KL_ARMS)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".."):
        ap.error("実験名を確認してください")
    torch.set_num_threads(4)
    for arm in args.arms or reversed(saved_arms(OUT / args.run)):
        if args.replay:
            from replay_adjacent import read_swift
            name = arm + "_mean"
            read_swift(OUT/args.run/"swift"/name, name)
        else:
            convert(OUT/args.run, arm)
