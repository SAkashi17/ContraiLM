"""重み（いくつでも。平均してよい）→ iPhone の形（model.gguf 8 ビット・reader.bin・vocab.bin）。 2026-12-18
  python make_model.py 名前 読み取り部.pt 重み.pt[=割合] [重み.pt=割合 …]      出力 work/models/<名前>/（途中の大きいファイルは消す）
平均は、差分（LoRA）を足し込んだあとの言語モデルと、つなぎ部・区切りで取る。"""
import runpy, shutil, subprocess, sys
from pathlib import Path
import torch
H = Path(__file__).resolve().parent; L = H.parents[1] / "nazori/llm"; sys.path[:0] = [str(L), str(L.parent / "common")]
import distill as D
name, enc, W = sys.argv[1], Path(sys.argv[2]).resolve(), [(a.split("=") + ["1"])[:2] for a in sys.argv[3:]]; tot = sum(float(w) for _, w in W); out = H / "work/models" / name
if (out / "model.gguf").exists(): sys.exit(f"ある {name}")
out.mkdir(parents=True, exist_ok=True); D.ENC = enc; S = None; B = None
for p, w in W:
    m, tok, ck = D.load_model(Path(p).resolve(), "cpu"); w = float(w) / tot; b = {**{"proj." + k: v for k, v in m.proj.state_dict().items()}, "sep": m.sep.detach()}; B = {k: (0 if B is None else B[k]) + w * v for k, v in b.items()}
    lm = m.lm.merge_and_unload(); s = lm.state_dict(); S = {k: (w * v.float() if v.is_floating_point() else v) if S is None else (S[k] + w * v.float() if v.is_floating_point() else v) for k, v in s.items()}
lm.load_state_dict(S); lm.config.use_cache = True; hf = out / "hf"; lm.save_pretrained(hf); tok.save_pretrained(hf)
m, tok, ck = D.load_model(Path(W[0][0]).resolve(), "cpu"); m.proj.load_state_dict({k[5:]: v for k, v in B.items() if k != "sep"}); m.sep.data = B["sep"].clone(); D.load_model = lambda *a, **k: (m, tok, ck)
sys.argv = ["export.py", W[0][0], str(enc), str(out)]; runpy.run_path(str(H / "export.py"))
q = next((H / "llama").rglob("llama-quantize")); run = lambda *a: subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
run(sys.executable, "-B", str(H / "convert.py"), str(hf), str(out / "f16.gguf"), "f16"); run(str(q), str(out / "f16.gguf"), str(out / "model.gguf"), "Q8_0"); (out / "f16.gguf").unlink(); shutil.rmtree(hf)
(out / "作り方.txt").write_text(" ".join(["enc", str(enc.name)] + [f"{p}={w}" for p, w in W]) + "\n"); print("できた", name, [f"{Path(p).stem}={float(w) / tot:.2f}" for p, w in W])
