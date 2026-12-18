"""同じ入力で、PyTorch と llama.cpp の出す数字がどれだけ近いか。本物の線の先頭 12 文。 python same.py"""
import sys
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common"), str(H.parent / "compare"), str(H)]
import data, distill as D
from feats import featurize
from llama_lm import LlamaLM
from swipe_llm import pad_feats
D.ENC = N / "llm/results/lg_enc_LL1_rw.pt"; m, tok, _ = D.load_model(N / "llm/results/distill3/R3_G.pt", "cpu"); I = data.load(("m2", "s40"))[::5][:12]
for q in ("f16", "Q8_0", "Q5_K_M", "Q4_K_M"):
    lm = LlamaLM(H / f"work/R3_G/{q}.gguf"); R = []
    for i in I:
        with torch.no_grad():
            x, l = pad_feats([featurize(s) for s in data.for_ours(i)]); pre = m.prefix(m.encode_strokes(x, l)[0])[None]; ids = tok(D_t := i["surface"], add_special_tokens=False).input_ids[:6]
            a = m.lm(inputs_embeds=pre, use_cache=True); b = lm(inputs_embeds=pre); A, Bq = [a.logits[:, -1]], [b.logits[:, -1]]; ca, cb = a.past_key_values, b.past_key_values
            for t in ids: t = torch.tensor([[t]]); a = m.lm(input_ids=t, past_key_values=ca, use_cache=True); b = lm(input_ids=t, past_key_values=cb); A.append(a.logits[:, -1]); Bq.append(b.logits[:, -1])
        la, lb = torch.cat(A).log_softmax(-1), torch.cat(Bq).log_softmax(-1); R.append(((la.exp() * (la - lb)).sum(-1).mean().item(), (la.argmax(-1) == lb.argmax(-1)).float().mean().item(), (la - lb).abs().max().item()))
    R = np.array(R); print(f"{q}：分布のずれ（KL）{R[:, 0].mean():.6f}、1 位が同じ {R[:, 1].mean():.1%}、対数確率のずれの最大 {R[:, 2].max():.3f}", flush=True); lm.close()
