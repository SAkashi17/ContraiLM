"""distill.py を、別の読み取り部・別の出発点・別の置き場所で使う。決め方は results/distill_L/決め方.md。2026-12-16
  python distill_x.py --enc results/lg_enc_L1_rw.pt --base results/distill_L/S_L.pt --dir results/distill_L [--wgold 0|1] [--seed0 8000] -- <distill.py の引数>
  --wgold 1  単語でも、保つのではなく、正解の読みを選ばせる
  --seed0    候補を作るときの乱数の種の始まり"""
import sys
import distill as D

NEED, MAY = {"--enc", "--base", "--dir"}, {"--wgold", "--seed0"}


def main():
    k = sys.argv.index("--"); o = dict(zip(sys.argv[1:k:2], sys.argv[2:k:2])); assert NEED <= set(o) <= NEED | MAY, o
    if o.get("--wgold") == "1": t0 = D.targets; D.targets = lambda r, big, arm: t0(r, big, "G" if arm == "W" else arm)
    D.CAND_SEED = int(o.get("--seed0", D.CAND_SEED))
    D.ENC, D.S_CKPT, D.OUT = (D.HERE / o[x] for x in ("--enc", "--base", "--dir")); D.OUT.mkdir(parents=True, exist_ok=True)
    load = D.load_items; D.load_items = lambda d, names="part*.pkl": [r for r in load(d, names) if r["n_beam"]]      # 候補が 1 つも出なかった文は使わない
    assert D.ENC.exists(), D.ENC; print("読み取り部", D.ENC.name, "出発点", D.S_CKPT.name, flush=True); sys.argv = ["distill.py", *sys.argv[k + 1:]]; D.main()


if __name__ == "__main__":
    main()
