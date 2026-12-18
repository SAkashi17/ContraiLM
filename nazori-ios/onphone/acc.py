"""縮めたモデルを llama.cpp で動かし、本物の 180 文（開発に何度も使ったもの）の読みの一致を測る。 python acc.py <型> [幅] [kv8]
探し方はデモと同じ「読みが先」（α 0.25）。出力 work/R3_G/acc_<型>_<幅>.json"""
import json, sys, time
from pathlib import Path
import torch
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common"), str(H.parent / "compare"), str(H)]
import data, distill as D, new_run, score
from decode2 import decode_reading_first
from feats import featurize
torch.set_num_threads(4); q, b = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8; kv8 = "kv8" in sys.argv
D.ENC = N / "llm/results/lg_enc_LL1_rw.pt"; m, tok, _ = D.load_model(N / "llm/results/distill3/R3_G.pt", "cpu"); I = data.load(("m2", "c1", "s40")) + new_run.load()


class Swap:                                          # LLM だけを差し替える（読み取り部・つなぎ部・言葉の埋め込みは PyTorch のまま）
    def __init__(s, m, lm): s.m, s.lm = m, lm
    def __getattr__(s, k): return getattr(s.m, k)


M = m if q == "torch" else Swap(m, __import__("llama_lm").LlamaLM(H / f"work/R3_G/{q}.gguf", kv8=kv8, n_ctx=512 if kv8 else 1024, ubatch=64 if kv8 else 512)); R = []; T = []
for i in I:
    F = [featurize(s) for s in data.for_ours(i)]; t = time.time(); c = decode_reading_first(M, tok, F, "cpu", beams=b, alpha=.25, n_read=4, sbeams=2); T.append(time.time() - t); g = score.kata(i["reading"])
    R.append({"id": i["id"], "read": score.kata(c[0]["reading"]) == g, "joint": score.kata(max(c, key=lambda x: x["joint"])["reading"]) == g, "in4": any(score.kata(x["reading"]) == g for x in c), "top": [c[0]["reading"], c[0]["surface"]]})
(H / f"work/R3_G/acc_{q}_{b}{'_kv8' if kv8 else ''}.json").write_text(json.dumps(R, ensure_ascii=False)); T.sort()
print(f"{q} 幅 {b}{' 記憶 8 ビット' if kv8 else ''}：読みの点 {sum(r['read'] for r in R)}、読み＋文の点 {sum(r['joint'] for r in R)}、候補の中 {sum(r['in4'] for r in R)}／180、中央値 {T[90]:.2f} 秒" + ("" if q == "torch" else f"、使った記憶の最大 {M.lm.peak}"), flush=True)
