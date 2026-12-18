"""学習した差分（LoRA）を zenz に足し込み、ふつうの GPT-2 の形で保存する。つなぎ部・区切り・読み取り部は別に残す。 python merge.py <重み.pt> <読み取り部.pt> <出力フォルダ>"""
import sys
from pathlib import Path
import torch
L = Path(__file__).resolve().parents[2] / "nazori/llm"; sys.path[:0] = [str(L), str(L.parent / "common")]
import distill as D
D.ENC = Path(sys.argv[2]).resolve(); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
m, tok, ck = D.load_model(Path(sys.argv[1]).resolve(), "cpu"); lm = m.lm.merge_and_unload(); lm.config.use_cache = True; lm.save_pretrained(out / "hf"); tok.save_pretrained(out / "hf")
torch.save({"proj": m.proj.state_dict(), "sep": m.sep.detach(), "prompt_ids": m.prompt_ids}, out / "bridge.pt"); print("語彙", lm.config.vocab_size, "層", lm.config.n_layer, "長さ", lm.config.n_positions, "数値", sum(p.numel() for p in lm.parameters()), "先頭の記号など", {k: v for k, v in ck["args"].items() if k in ("lead", "proj", "hybrid")})
