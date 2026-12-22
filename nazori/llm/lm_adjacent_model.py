"""混合版の読み取り部を固定し、Mall の言語モデルを復元して LoRA の学習・Swift 再生に使う。"""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

import distill as D
from swipe_llm import add_lora

ROOT = Path(__file__).resolve().parent / "results"
PHONE = ROOT.parents[2] / "nazori-ios/onphone"
BASE = ROOT / "adjacent_contrast/mixed"
SWIFT = BASE / "swift/mixed_mean"
OUT = ROOT / "lm_adjacent"
SOURCES = ("distill3/R3_G.pt", "distill4/R4_G.pt", "conv/C1.pt", "conv/C1w.pt")
STANDARD_ARMS = ("ce", "focus")
KL_ARMS = ("gentle", "kl")


def saved_arms(run):
    """前回の 2 条件と KL 比較の 2 条件を同じ変換・採点手順で扱う。"""
    matches = [arms for arms in (STANDARD_ARMS, KL_ARMS)
               if all(any(run.glob(f"{key}_[0-9]*.pt")) for key in arms)]
    if len(matches) != 1:
        raise ValueError(f"学習済みの比較条件を特定できません {run}")
    return matches[0]


def check_reader(model):
    """読み取り部、つなぎ部、先頭記号を Swift の混合版と照合。"""
    data = (SWIFT / "reader.bin").read_bytes()
    start = 4 + struct.unpack_from("<I", data)[0]
    header = json.loads(data[4:start])["tensors"]
    items = {"enc." + k: v for k, v in model.encoder.state_dict().items()}
    items.update({"proj." + k: v for k, v in model.proj.state_dict().items()})
    items.update(sep=model.sep, lead=model.wte(torch.tensor(model.lead_ids)),
                 prompt=model.wte(torch.tensor(model.prompt_ids)))
    for k, v in items.items():
        offset, shape = header[k]
        raw = np.frombuffer(data, "<f4", count=v.numel(), offset=start+4*offset).reshape(shape)
        if not np.array_equal(raw, v.detach().numpy()):
            raise ValueError(f"混合版と不一致 {k}")


@torch.no_grad()
def restore():
    """make_model.py と同じ順序で各 LoRA を統合した後、4 つのモデルを平均する。"""
    D.ENC = BASE / "mixed_mean.pt"
    state, bridge = {}, {}
    for path in SOURCES:
        m, tok, ck = D.load_model(ROOT / path, "cpu")
        if ck["size"] != "small" or ck["args"]["lead"] != "ctx":
            raise ValueError("Mall の重みの組を確認してください")
        for k, v in dict(m.proj.state_dict(), sep=m.sep.detach()).items():
            bridge[k] = bridge.get(k, 0) + .25*v
        m.lm = m.lm.merge_and_unload()
        for k, v in m.lm.state_dict().items():
            state[k] = state.get(k, 0) + .25*v.float() if v.is_floating_point() else v
    m.lm.load_state_dict(state)
    m.sep.copy_(bridge.pop("sep"))
    m.proj.load_state_dict(bridge)
    m.eval().requires_grad_(False)
    check_reader(m)
    return m, tok


def adapt(model, rank):
    model.lm = add_lora(model.lm, r=rank)
    model.eval()
    model.lm.train()
    if any("lora_" not in k for k, p in model.named_parameters() if p.requires_grad):
        raise ValueError("LoRA 以外の重みが更新対象に入っています")
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def export(lm, tok, dest):
    """既存モデルから変更のない reader.bin と vocab.bin を複製し、言語モデルだけを変換する。"""
    dest.mkdir(parents=True, exist_ok=False)
    quant = PHONE / "llama/build/bin/llama-quantize"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        hf, f16 = Path(tmp)/"hf", Path(tmp)/"f16.gguf"
        lm.config.use_cache = True
        lm.save_pretrained(hf)
        tok.save_pretrained(hf)
        for cmd in ([sys.executable, "-B", PHONE/"convert.py", hf, f16, "f16"],
                    [quant, f16, dest/"model.gguf", "Q8_0"]):
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr[-2000:])
    for name in ("vocab.bin", "reader.bin"):
        shutil.copyfile(SWIFT / name, dest / name)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    torch.set_num_threads(4)
    model, tok = restore()
    print("読み取り部とつなぎ部が混合版と一致", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)/"base"
        export(model.lm, tok, dest)
        hashes = {k: digest(dest/k) for k in ("model.gguf", "reader.bin", "vocab.bin")}
        if any(v != digest(SWIFT/k) for k,v in hashes.items()):
            raise RuntimeError("変換した重みが混合版と一致しません")
        print("再変換した全ファイルが混合版と一致", hashes)
