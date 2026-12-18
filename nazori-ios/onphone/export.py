"""iPhone 用に、読み取り部・つなぎ部の重みと、文字の表を書き出す。 python export.py <重み.pt> <読み取り部.pt> <出力フォルダ>
reader.bin：[見出しの長さ u32][見出し JSON：名前 → [位置（数値の番号）, 形]][16 の倍数まで 0 で埋める][float32 の並び]
vocab.bin ：番号の順に [長さ u8][UTF-8 のバイト]"""
import json, struct, sys
from pathlib import Path
import numpy as np, torch
L = Path(__file__).resolve().parents[2] / "nazori/llm"; sys.path[:0] = [str(L), str(L.parent / "common")]
import distill as D
from feats import KEY_XY
D.ENC = Path(sys.argv[2]).resolve(); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); m, tok, ck = D.load_model(Path(sys.argv[1]).resolve(), "cpu"); e = m.encoder.state_dict(); T = {}
for k, v in e.items(): T["enc." + k] = v
for i in (0, 2): T[f"proj.{i}.weight"], T[f"proj.{i}.bias"] = m.proj[i].weight, m.proj[i].bias
T["sep"] = m.sep; T["lead"] = m.wte(torch.tensor(m.lead_ids)); T["prompt"] = m.wte(torch.tensor(m.prompt_ids)); T["keys"] = torch.tensor(KEY_XY); H, A, n = {}, [], 0
for k, v in T.items(): a = v.detach().float().numpy(); H[k] = [n, list(a.shape)]; A.append(a.ravel()); n += a.size
h = json.dumps({"eos": m.eos_id, "tensors": H}).encode(); h += b" " * (-(len(h) + 4) % 16); (out / "reader.bin").write_bytes(struct.pack("<I", len(h)) + h + np.concatenate(A).astype("<f4").tobytes())
bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; u = {chr(b): b for b in bs}; k = 0                   # GPT-2 の「バイト ↔ 文字」の表
for b in range(256):
    if b not in bs: u[chr(256 + k)] = b; k += 1
add = {i: t.content for i, t in tok.added_tokens_decoder.items()}; V = []
for i, t in enumerate(tok.convert_ids_to_tokens(list(range(6000)))): V.append(add[i].encode() if i in add else bytes(u[c] for c in t))
(out / "vocab.bin").write_bytes(b"".join(bytes([len(x)]) + x for x in V)); r = np.random.default_rng(0)
for _ in range(2000): i = r.integers(0, 6000, 12).tolist(); assert tok.decode(i, clean_up_tokenization_spaces=False) == b"".join(V[j] for j in i).decode("utf-8", "replace"), i
print("数値", n, "先頭", m.lead_ids, "入力の記号", m.prompt_ids, "終わり", m.eos_id, "足した記号", list(add.items())[:8], "いちばん長い文字", max(map(len, V)))
