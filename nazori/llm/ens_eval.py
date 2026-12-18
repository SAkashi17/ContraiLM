"""読み取り部を複数使う：文を作るのは 1 つ目、線との合い具合（CTC の点）は全部の平均で見る。 python ens_eval.py 名前=重み=読み取り部+読み取り部+… …
  物差し・設定・出力は conv_eval.py と同じ（results/conv/eval_<名前>.json）。2026-12-18"""
import sys
import numpy as np, torch
import decode, distill as D, conv_eval
from encoder import load_encoder
from swipe_llm import pad_feats
Guide = decode.CTCGuide; extra = []


class Mean:
    def __init__(self, lps): self.g = [Guide(lps)] + [Guide(x) for x in extra]
    def score(self, r, done): return float(np.mean([g.score(r, done) for g in self.g]))


def main():
    beam = conv_eval.beam_decode; decode.CTCGuide = Mean; args = sys.argv[1:]
    for a in args:
        n, ck, encs = a.split("="); first, *rest = encs.split("+"); dev = D.device_of(""); E = [load_encoder(D.HERE / e).to(dev).eval() for e in rest]
        def decode_all(m, tok, feats, device, **k):
            x, lens = pad_feats(feats); extra.clear()
            with torch.no_grad():
                for e in E: lp, ol = e(x.to(device), lens.to(device)); lp = lp.float().cpu().numpy(); extra.append([lp[j, : int(ol[j])] for j in range(len(feats))])
            return beam(m, tok, feats, device, **k)
        conv_eval.beam_decode = decode_all; sys.argv = ["conv_eval.py", f"{n}={ck}={first}"]; conv_eval.main()


if __name__ == "__main__": main()
