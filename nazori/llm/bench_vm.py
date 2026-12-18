"""なぞり→文モデルの学習の速さとメモリを測る（VM の T4 で、本番の前に 10 分ほど）。

  python bench_vm.py --sizes small,medium
  ・データを作る速さ：合成の文を 1 秒に何文作れるか（CPU の仕事。GPU より遅いと、ここが足を引っ張る）
  ・学習 1 ステップの時間と、GPU メモリの最大値（段階③と同じ：つなぎ部＋LoRA）
      ふつうの文（1 回 12 文、長さの上限 440）と、長い文あり（1 回 8 文、上限 800）の 2 通り
  ・本番の手順（段階② 1500 ＋ 段階③ 4000 ＋ 長い文 2500 ステップ）にかかる時間の見積もり
  → results/bench_<マシン名>.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import time
from pathlib import Path

import torch

from swipe_llm import SentenceSamples, build_model, collate_sents

HERE = Path(__file__).resolve().parent
CONFIGS = [("ふつうの文", 12, 440, 5500), ("長い文あり", 8, 800, 2500)]      # (名前, 1回の文の数, 長さの上限, 本番のステップ数)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="small,medium")
    ap.add_argument("--encoder", default=str(HERE / "results" / "enc_en_mix_rw.pt"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--device", default="")
    ap.add_argument("--grad_ckpt", default="auto", choices=["auto", "on", "off"])
    args = ap.parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device == "cuda"
    grad_ckpt = args.grad_ckpt == "on" or (args.grad_ckpt == "auto" and device != "cuda")
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else contextlib.nullcontext
    res = {"host": platform.node(), "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
           "cpus": os.cpu_count(), "amp": use_amp, "grad_ckpt": grad_ckpt, "sizes": {}}
    print(f"device={device}（{res['gpu']}） CPU {res['cpus']} 個  混合精度={use_amp}  勾配チェックポイント={grad_ckpt}", flush=True)

    # データを作る速さ（1 プロセス）
    data = {}
    for cname, batch, max_frames, _ in CONFIGS:
        it = iter(SentenceSamples("small", seed=1, max_sent_frames=max_frames))
        next(it)
        t0 = time.time()
        items = [next(it) for _ in range(batch * 12)]
        rate = len(items) / (time.time() - t0)
        items.sort(key=lambda s: -sum(len(f) for f in s[0]))           # 最初のバッチがいちばん長い（メモリ不足は最初に出る）
        data[cname] = [collate_sents(items[i:i + batch]) for i in range(0, len(items), batch)]
        res.setdefault("data_sentences_per_sec_per_cpu", {})[cname] = rate
        print(f"データ作り（{cname}）: 1 プロセスで毎秒 {rate:.0f} 文", flush=True)

    for size in args.sizes.split(","):
        model, _ = build_model(Path(args.encoder), size, lora=True, grad_ckpt=grad_ckpt)
        model.to(device).train(); model.encoder.eval()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-5)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        out = {"lm_params": sum(p.numel() for p in model.lm.parameters()), "trainable": sum(p.numel() for p in params), "configs": {}}
        total = 0.0
        for cname, batch, max_frames, n_steps in CONFIGS:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times, skipped = [], 0
            try:
                for step in range(args.steps):
                    x, lens, counts, targets = data[cname][step % len(data[cname])]
                    sync(device); t0 = time.time()
                    with amp():
                        loss, _, _ = model(x.to(device), lens.to(device), counts, targets)
                    opt.zero_grad()
                    if scaler is None:
                        loss.backward(); opt.step()
                    else:
                        scaler.scale(loss).backward(); s0 = scaler.get_scale(); scaler.step(opt); scaler.update()
                        skipped += scaler.get_scale() < s0
                    sync(device); times.append(time.time() - t0)
            except RuntimeError as e:                                  # メモリ不足など
                print(f"  {size} {cname}: 失敗 {str(e)[:120]}", flush=True)
                out["configs"][cname] = {"error": str(e)[:300]}
                continue
            sec = sum(times[3:]) / max(len(times[3:]), 1)              # 最初の 3 回は準備が混ざるので除く
            mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else float("nan")
            need = batch / sec                                         # GPU が 1 秒に使う文の数
            cpu_need = need / res["data_sentences_per_sec_per_cpu"][cname]
            out["configs"][cname] = {"sec_per_step": sec, "mem_gb": mem, "loss": loss.item(), "skipped": skipped,
                                     "sentences_per_sec": need, "cpus_needed_for_data": cpu_need}
            total += sec * n_steps
            print(f"  {size} {cname}: 1 ステップ {sec:.3f} 秒  メモリ {mem:.1f}GB  損失 {loss.item():.3f}  飛ばしたステップ {skipped}"
                  f"  （データ作りに CPU が約 {cpu_need:.1f} 個ぶん必要）", flush=True)
        out["est_hours_full_recipe"] = total / 3600
        print(f"→ {size}（LLM {out['lm_params'] / 1e6:.0f}M）: 本番の学習の見積もり 約 {total / 3600:.1f} 時間（評価は別）", flush=True)
        res["sizes"][size] = out
        del model, opt
        if device == "cuda":
            torch.cuda.empty_cache()
    path = HERE / "results" / f"bench_{platform.node().split('.')[0]}.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("書き出し:", path)


if __name__ == "__main__":
    main()
