"""学習に渡すファイルを作る：今の学習の文（r2）と、足す文（day_add.jsonl）を半分ずつ。足す文は少ないので、同じ行を 2 回まで入れて数をそろえる。
  → out/sentences_train_d50.jsonl、out/words_d50.jsonl（r2 の写し）。nazori/ には書かない。"""
import json, random, shutil
from pathlib import Path
H = Path(__file__).resolve().parent; D = H.parents[1] / "nazori/llm/data"; O = H / "out"; O.mkdir(exist_ok=True)
T = (D / "sentences_train_r2.jsonl").read_text(encoding="utf-8").splitlines(); A = [json.loads(l) for l in (H / "day_add.jsonl").open(encoding="utf-8")]; r = random.Random(20261216)
A = [json.dumps({k: s[k] for k in ("line", "surface", "chunks", "pair_words")}, ensure_ascii=False) for s in A]; L = T + A + r.sample(A, len(T) - len(A)); r.shuffle(L)
(O / "sentences_train_d50.jsonl").write_text("\n".join(L) + "\n", encoding="utf-8"); shutil.copyfile(D / "words_r2.jsonl", O / "words_d50.jsonl"); print("r2", len(T), "足す文", len(A), "合わせて", len(L))
