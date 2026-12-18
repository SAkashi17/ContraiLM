"""distill_x3.py（学習の文を替える）に、前の文をモデルに渡すことを足したもの。文のファイルの "ctx" を使う。決め方は results/ctx/決め方.md。2026-12-18
  python distill_x4.py --corpus k50 --enc … --base … --dir … -- <distill.py の引数>"""
import ctx_model as C
import distill as D
import onestroke as O
import distill_x3


def main():
    target, load_model, items, one, load, score = O.target_ids, D.load_model, D.train_items, D.one_item, D.load_items, D.score_cands
    O.target_ids = lambda tok, s: C.hide(C.ctx_ids(tok, s.get("ctx"))) + target(tok, s)
    def model(*a, **k): m = load_model(*a, **k); C.install(m[0]); return m
    def train_items(seed, words=False):
        corpus = O.load_corpus("train", "r2")
        for f, r, s, i in items(seed, words): yield f, r, s, {**i, "ctx_text": corpus.sents[i["sid"]].get("ctx", "") if i["sid"] >= 0 else ""}
    def one_item(m, tok, device, feats, r, s, info):
        m.ctx_fixed = C.ctx_ids(tok, info.get("ctx_text")); out = one(m, tok, device, feats, r, s, {**info, "ctx": m.ctx_fixed}); m.ctx_fixed = None; return out
    def load_items(*a, **k):
        R = load(*a, **k)
        for r in R: r["feats"] = C.Feats(r["feats"]); r["feats"].ctx = r.get("ctx")
        return R
    def score_cands(m, feats, cands, device):
        if m.ctx_fixed is None: m.ctx_queue = [getattr(f, "ctx", None) for f in feats]
        out = score(m, feats, cands, device); assert not m.ctx_queue; return out
    D.load_model, D.train_items, D.one_item, D.load_items, D.score_cands = model, train_items, one_item, load_items, score_cands
    distill_x3.main()


if __name__ == "__main__":
    main()
