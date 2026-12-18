"""なぞりの学習をしたモデルが、もとの「かな → 漢字かな交じり文」の変換にも使えるか（iPhone のふつうのローマ字入力に使うため）。2026-12-17
  python kkc_eval.py 重み [文の数]     A：zenz のもとの形（EE00 かな EE01）、B：なぞりの形で線を 0 本にして、読みを決めておく、C：学習前の zenz でもとの形"""
import json, random, sys
import torch
import distill as D
import onestroke as osk
from swipe_llm import SEP_OUT
torch.set_num_threads(2); n = int(sys.argv[2]) if len(sys.argv) > 2 else 150; r = random.Random(1217)
D.ENC = D.HERE / "results/lg_enc_LL1_rw.pt"; m, tok, _ = D.load_model(D.HERE / sys.argv[1], "cpu"); m.eval()
test = [json.loads(l) for l in (D.HERE / "data/sentences_test.jsonl").open(encoding="utf-8")]; conv = json.loads((D.HERE / "data/conv_dev.json").read_text(encoding="utf-8"))
S = [("文集", s) for s in r.sample(test, n)] + [("会話", s) for s in r.sample(conv, n)] + [("文節", {"surface": c["surface"], "chunks": [c]}) for c in (r.choice(s["chunks"]) for s in r.sample(test + conv, n))]
ids = lambda t: tok(t, add_special_tokens=False).input_ids
emb = m.lm.get_input_embeddings()


@torch.no_grad()
def run(x, beams=5):
    o = m.lm.generate(inputs_embeds=x[None], attention_mask=torch.ones(1, len(x), dtype=torch.long), num_beams=beams, num_return_sequences=beams, max_new_tokens=60, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id or 0, do_sample=False)
    return [tok.decode(i, skip_special_tokens=True).replace(" ", "") for i in o]


A = lambda k: emb(torch.tensor(ids(chr(0xEE00) + k + chr(0xEE01))))
B = lambda k: torch.cat([m.prefix([]), emb(torch.tensor(ids(k + SEP_OUT)))])
print("かなの区切り方", tok.convert_ids_to_tokens(ids("キョウハイイテンキ"))[:12], len(ids("キョウハイイテンキ")))
OUT = []
def show(name, f):
    OUT.clear(); R = {}
    for w, s in S:
        o = run(f(D.gold_reading(s))); R.setdefault(w, []).append((o[0] == s["surface"], s["surface"] in o)); 
        OUT.append({"kind": w, "reading": D.gold_reading(s), "surface": s["surface"], "top": o})
        if len(R[w]) <= 2: print("   ", w, D.gold_reading(s), "→", o[:3], "正", s["surface"])
    print(name, "、".join(f"{w} 1 位 {sum(a for a, _ in v)}/{len(v)}・5 位まで {sum(b for _, b in v)}" for w, v in R.items()), flush=True)
show("A もとの形", A); (D.HERE / "results/kkc_A.json").write_text(json.dumps(OUT, ensure_ascii=False))
if len(sys.argv) > 3: sys.exit()
try: show("B なぞりの形", B)
except Exception as e: print("B", repr(e)[:200])
off = [x for x in m.lm.modules() if hasattr(x, "scaling") or hasattr(x, "lora_A")]; print("LoRA の層", len(off), type(off[0]).__name__ if off else "")
if hasattr(m.lm, "disable_adapter"):
    with m.lm.disable_adapter(): show("C 学習前の zenz", A)
