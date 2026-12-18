"""単語の新しい物差し（決め方は results/words2/決め方.md）。 python words2.py 名前=重み …  出力 results/words2/<名前>.json（1 個ずつの合否と、出した読み）。2026-12-17"""
import itertools, json, sys
import torch
sys.dont_write_bytecode = True
import distill as D
from decode import beam_decode


def main():
    O = D.HERE / "results/words2"; O.mkdir(parents=True, exist_ok=True); dev = D.device_of(""); D.ENC = D.HERE / "results/lg_enc_LL1_rw.pt"; I = list(itertools.islice(D.train_items(9100, True), 400))
    for a in sys.argv[1:]:
        n, p = a.split("=", 1); f = O / f"{n}.json"
        if f.exists(): print("ある", n); continue
        m, tok, _ = D.load_model(D.HERE / p, dev); R = []
        for x, r, s, _ in I: c = beam_decode(m, tok, x, dev, beams=32, alpha=.25, nbest=1); R.append({"gold": r, "got": c[0]["reading"], "ok": c[0]["reading"] == r})
        f.write_text(json.dumps(R, ensure_ascii=False)); print(f"{n}：{sum(x['ok'] for x in R)}/400", flush=True)


if __name__ == "__main__": main()
