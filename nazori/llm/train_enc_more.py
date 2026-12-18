"""読み取り部の追加の試し。学習の輪は train_encoder_os.py のまま。決め方は results/joint/決め方.md。2026-12-16
  python train_enc_more.py init <出力.pt> d=384 layers=8 heads=6 ff=1536       大きい読み取り部の、まっさらな重みを作る
  NAZORI_AUG=wide python train_enc_more.py train <train_encoder_os.py の引数>   学習の線を、左右 ±0.25・上下 ±0.2 キーまで広くずらす（広さは今の 2 倍以上）
NAZORI_AUG がなければ、これまでと同じ線。ずらすのは、データを作る子プロセスの中だけ（成績を見る線はずらさない）。"""
import os, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "common"), str(Path(__file__).resolve().parents[1] / "decoder"), str(Path(__file__).resolve().parents[1] / "webapp")]
import numpy as np
from torch.utils.data import get_worker_info
import encoder
import onestroke as osk
_F, _RNG = osk.featurize, {}


def wide(t, rng):
    t = np.array(t, float); t[:, 0] = (t[:, 0] - 4.75) * rng.uniform(.95, 1.05) + 4.75 + rng.uniform(-.25, .25); t[:, 1] = (t[:, 1] - 1.) * rng.uniform(.93, 1.07) + 1. + rng.uniform(-.2, .2); return t


def featurize_wide(t, *a, **k):
    w = get_worker_info()
    if w is None: return _F(t, *a, **k)
    if w.id not in _RNG: _RNG[w.id] = np.random.default_rng([w.seed % 2 ** 32, w.id, 77])
    return _F(wide(t, _RNG[w.id]), *a, **k)


if os.environ.get("NAZORI_AUG") == "wide": osk.featurize = featurize_wide; encoder.augment = wide      # 日本語の線と、英語の線

if __name__ == "__main__":
    if sys.argv[1] == "init":
        import torch
        arch = {k: int(v) for k, v in (x.split("=") for x in sys.argv[3:])}; torch.manual_seed(0); m = encoder.GestureEncoder(**arch); torch.save({"model": m.state_dict(), "arch": arch, "args": {"init": "random"}, "step": 0}, sys.argv[2]); print("数値の数", sum(p.numel() for p in m.parameters()))
    else:
        import train_encoder_os
        sys.argv = ["train_encoder_os.py", *sys.argv[2:]]; train_encoder_os.main()
