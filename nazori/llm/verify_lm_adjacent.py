"""LoRA の平均と再変換を独立に検算し、量子化前にも同じ 6 文の 1 文字を採点する。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import torch

import diag_ha_ga
from lm_adjacent_model import OUT, export, digest, restore, saved_arms
from feats import featurize
from swipe_llm import SEP_OUT, collate_sents
from train_lm_adjacent import locations
from lm_adjacent_data import Examples, contrast_token


def check_examples(run, tok):
    """学習後に抽選を再現し、開発用の読みと一致した件数だけを保存する。"""
    from eval_adjacent import SETS, WORK, kata
    config = torch.load(run / f"{saved_arms(run)[1]}_mean.pt", map_location="cpu")["args"]
    dev = {d: {kata(r["reading"]) for r in json.loads((WORK / f"{d}.json").read_text())}
           for d in SETS}
    counts, ha_ga = Counter(), Counter()
    examples = Examples(tok)
    for seed in config["seeds"]:
        for batch, tags in examples.batches(seed, config["steps"]):
            for (_, ids), tag in zip(batch, tags):
                kind = "focus" if tag else "general"
                counts[kind] += 1
                reading = tok.decode(ids).split(SEP_OUT, 1)[0]
                for dataset, readings in dev.items():
                    if reading in readings:
                        counts[dataset + "_" + kind] += 1
                if tag and tag.direction in ("hg", "gh"):
                    ha_ga[tok.decode([tag.positive]) + tok.decode([tag.negative])] += 1
    if ha_ga != Counter({"ハガ": counts["focus"] // 4, "ガハ": counts["focus"] // 4}):
        raise ValueError("は／がの件数が不一致です")
    (run / "overlap.json").write_text(json.dumps(counts, indent=2) + "\n")
    print("学習例と開発用の読みの一致", counts, ha_ga, flush=True)


@torch.no_grad()
def token_gaps(m, tok, cases):
    batch, tags = [], []
    for item in cases:
        g, p = item["gold"], item["candidates"][0][0]
        ids = tok(g, add_special_tokens=False).input_ids
        ids += tok(SEP_OUT, add_special_tokens=False).input_ids
        tag = contrast_token(tok, ids, g, p, "hg" if g[item["position"]-1] == "ハ" else "gh", "hepburn")
        if tag is None:
            raise ValueError("対象が 1 トークンになっていません")
        batch.append(([featurize(s) for s in item["strokes"]], ids))
        tags.append(tag)
    seq, att, labels = m.build(*collate_sents(batch))
    logits = m.lm(inputs_embeds=seq, attention_mask=att, use_cache=False).logits
    i,j,p,n = locations(labels, tags)
    return (logits[i,j,p]-logits[i,j,n]).tolist()


@torch.no_grad()
def verify(run):
    torch.set_num_threads(4)
    from lm_adjacent_model import adapt, SWIFT
    cases = diag_ha_ga.inputs()
    result = {}
    for key in ("mixed", *saved_arms(run)):
        model, tok = restore()
        maximum = 0.
        if key != "mixed":
            ck = torch.load(run/f"{key}_mean.pt", map_location="cpu")
            raw = [torch.load(run/f"{key}_{s}.pt", map_location="cpu")["adapter"] for s in ck["args"]["seeds"]]
            base = model.lm.state_dict()
            adapt(model, ck["rank"])
            model.lm.load_state_dict(ck["adapter"], strict=False)
            model.eval()
            expected = {}
            for a in raw[0]:
                if ".lora_A." not in a:
                    continue
                b = a.replace(".lora_A.",".lora_B.")
                # GPT2 の Conv1D。各回の変化量を独立に計算して平均し、統合後と照合する。
                param = a.removeprefix("base_model.model.").replace(".lora_A.default.weight",".weight")
                delta = torch.stack([2 * (w[b] @ w[a]).T for w in raw]).mean(0)
                expected[param] = base[param] + delta
            model.lm = model.lm.merge_and_unload(safe_merge=True)
            merged = model.lm.state_dict()
            if len(expected) != 48:
                raise ValueError("対象層数が不正です")
            for name, matrix in expected.items():
                maximum = max(maximum, float((merged[name]-matrix).abs().max()))
            if maximum > 1e-6:
                raise ValueError("平均が一致しません")
        gaps = token_gaps(model, tok, cases)
        src = SWIFT if key == "mixed" else run/"swift"/(key+"_mean")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'check'
            export(model.lm, tok, dest)
            if not all(digest(dest/p) == digest(src/p) for p in ("model.gguf","vocab.bin","reader.bin")):
                raise ValueError("再変換の結果が一致しません")
        result[key] = dict(max_weight_error=maximum, identical_export=True, unquantized_gaps=gaps)
        print(key,result[key],flush=True)
    (run/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    check_examples(run, tok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="kana")
    args = ap.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".."):
        ap.error("実験名を確認してください")
    verify(OUT / args.run)
