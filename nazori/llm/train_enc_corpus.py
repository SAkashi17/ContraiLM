"""train_encoder_os.py を、別の学習の文・単語（data/sentences_train_<名前>.jsonl・words_<名前>.jsonl）で動かす。決め方は results/conv/決め方.md。2026-12-17
  python train_enc_corpus.py <名前> <train_encoder_os.py の引数>"""
import sys
import numpy as np
import onestroke as osk


def main():
    tag = sys.argv.pop(1); C = osk.Corpus
    def corpus(split="train"):
        if split != "train": return C(split)
        c = C.__new__(C); c.sents = osk.load_jsonl(osk.DATA / f"sentences_train_{tag}.jsonl"); c.words = osk.load_jsonl(osk.DATA / f"words_{tag}.jsonl")
        f = np.array([w["count"] for w in c.words]); c.wp = f / f.sum(); print("学習の文", tag, len(c.sents), "単語", len(c.words), flush=True); return c
    osk.Corpus = corpus; sys.argv[0] = "train_encoder_os.py"
    import train_encoder_os; train_encoder_os.main()


if __name__ == "__main__":
    main()
