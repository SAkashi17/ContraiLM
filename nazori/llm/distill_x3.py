"""distill_x2.py に、学習の文を替える --corpus を足したもの（コードの中の "r2" を、その名前の文と単語に読み替える）。決め方は results/conv/決め方.md。2026-12-17
  python distill_x3.py --corpus c50 --enc … --base … --dir … -- <distill.py の引数>      データは data/sentences_train_<名前>.jsonl・words_<名前>.jsonl"""
import sys
import onestroke as O


def main():
    i = sys.argv.index("--corpus"); assert i < sys.argv.index("--"); tag = sys.argv[i + 1]; del sys.argv[i:i + 2]
    for f in (f"sentences_train_{tag}.jsonl", f"words_{tag}.jsonl"): assert (O.DATA / f).exists(), f
    load = O.load_corpus; O.load_corpus = lambda split="train", t="": load(split, tag if split == "train" and t == "r2" else t)
    import distill_x2; print("学習の文", tag, flush=True); distill_x2.main()


if __name__ == "__main__":
    main()
