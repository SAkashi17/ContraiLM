"""一筆入力の実験 1 の見積もり：1 ステップの時間とメモリを測り、各段の所要時間を見積もる（長い学習の前に 1 回）。

  python bench_onestroke.py --out_dir <書いてよい場所>/bench [--K 4000 --N 2500 --forms … --ja_mix …] [--quick] [--skip_pipeline] [--device ""]
  → <out_dir>/os1_bench.json（と、時刻を付けた控え os1_bench_<時刻>.json）、os1_bench.md（見積もりの表）

results/ には書かない。書くのは --out_dir の下だけ（1〜3・5 は重みを保存しない。4 は学習スクリプトを実際に動かすので、--out_dir の下に重みもできる）。
測る文（m1・m2）は使わない。測るもの:
  1. データ作りの速さ（形ごと・種類ごと。1 プロセス）
  2. 読み取り部のいちばん重いバッチ：長さ 256・384・512・768・1,024 のそれぞれで、決まりどおりの件数（件数 × 長さ² ≤ 128×384²）のバッチを作り、
     enc_en_mix を読み込んだモデルで 3 ステップ（順伝播・CTC・逆伝播・更新）。時間と MPS のメモリ。特徴量は乱数（時間とメモリは形で決まる）
  3. 一体型のいちばん重いバッチ：_fix と enc_en_mix_rw を読み込む。本番と同じデータの流れ（MixedFormSamples → batches_from。B の割合と
     対照の割合。子プロセスなし）から 2,000 例を引いてバッチを組み、「なぞりの本数 × 詰めたあとの長さ²」が最大のバッチと、
     「文脈の長さ」が最大のバッチを選んで、それぞれ 3 ステップ。参考に、上限以内でいちばん長い 8 文を一筆にしたバッチでも測る
  4. 本番と同じ道（--skip_pipeline で飛ばせる）：train_encoder_os.py（250 ステップ）と train_llm.py --forms …（B の割合と対照の割合。各 65 ステップ）を、
     --eval_every 100000 で実際に動かす。名前には時刻を付ける。長さの記録（_lengths.jsonl）から、最初の 5 ステップを捨てた残りの
     「データを待った秒」「計算の秒」の平均・中央値・90% 点・最大と、MPS のメモリの最大を出す。開発用の評価 1 回の時間も出す
  5. 復号 1 回の時間：_fix で、監視用の文（mon）の先頭 20 文を、文節ごと（chunk）と一筆（one）で（α=0.5）
  6. 見積もり：段ごとに「更新数 × 平均 ＋ 確認の回数 × 1 回の時間」、評価は「復号の回数 × 1 回の時間」
--quick：2・3 は 1 ステップ（3 のデータの流れは 200 例）、4 は 3 ステップで開発用データを小さくする、5 は 1 文。入口が動くことの確認用
（--quick の値は、見積もりには使えない）。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True                      # -B を付け忘れても __pycache__ を増やさない

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # transformers を読み込む前に置く（保存済みのモデルだけを使う）
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"         # 子プロセスにも伝える

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
import onestroke as osk  # noqa: E402
import runlog  # noqa: E402
from encoder import Corpus, load_encoder  # noqa: E402
from feats import FEAT_DIM, featurize  # noqa: E402
from synth2 import random_style  # noqa: E402

R = HERE / "results"
FIX, ENC0, ENC_RW = R / "llm_s3_small_en_mix_rw_fix.pt", R / "enc_en_mix.pt", R / "enc_en_mix_rw.pt"
ENC_SHAPES = (256, 384, 512, 768, 1024)             # 2 で測る長さ
DROP_FIRST = 5                                      # 4 で、最初に捨てるステップの数
CTRL_FORMS = "chunk:1"
EVAL_ALPHA = 0.5


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def mem_gb(device: str):
    """MPS のメモリ（GB）：(確保 driver_allocated_memory, 使用中 current_allocated_memory)。MPS でなければ (None, None)。"""
    if device != "mps":
        return None, None
    return torch.mps.driver_allocated_memory() / 2 ** 30, torch.mps.current_allocated_memory() / 2 ** 30


def free(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def stat(xs) -> dict:
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    return {"n": len(xs), "mean": float(np.mean(xs)), "median": float(np.median(xs)), "p90": float(np.percentile(xs, 90)), "max": float(np.max(xs))}


# ---------------------------------------------------------------- 1. データ作りの速さ

def bench_data(n: int, forms: str, ja_mix: str) -> dict:
    corpus = Corpus("train")
    rng = np.random.default_rng(1)
    out: dict = {"n": int(n), "forms_ms": {}, "kinds_ms": {}}
    idx = [int(i) for i in rng.integers(len(corpus.sents), size=n)]
    for form in osk.FORMS:
        t0 = time.perf_counter()
        frames = 0
        for i in idx:
            trajs, _ = osk.synth_form(corpus.sents[i], rng, form, style=random_style(rng))
            frames += sum(len(featurize(t)) for t in trajs)
        out["forms_ms"][form] = {"ms": 1000 * (time.perf_counter() - t0) / n, "frames": frames / n}
    for kind in osk.KINDS:
        it = iter(osk.LongStrokeSamples(seed=1, mix=((kind, 1.0),), max_frames=osk.OS_MAX_FRAMES))
        next(it)                                       # 最初の 1 例は、データの読み込みを含むので捨てる
        t0 = time.perf_counter()
        frames = sum(len(next(it)[0]) for _ in range(n))
        out["kinds_ms"][kind] = {"ms": 1000 * (time.perf_counter() - t0) / n, "frames": frames / n}
    out["note"] = "1 プロセスでの、1 例あたりのミリ秒（合成＋特徴量）と、1 例のフレーム数の平均"
    return out


# ---------------------------------------------------------------- 2. 読み取り部のいちばん重いバッチ

def bench_encoder(device: str, steps: int) -> list:
    torch.manual_seed(0)
    model = load_encoder(ENC0).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    rows = []
    for T in ENC_SHAPES:
        B = min(128, max(1, osk.ENC_COST // (T * T)))
        S = max(1, T // 16)                            # 目標の綴りの長さ（1 キーあたり約 16 フレーム）
        x, lens = torch.randn(B, T, FEAT_DIM), torch.full((B,), T)
        y, tl = torch.randint(1, 28, (B * S,)), torch.full((B,), S)
        free(device)
        times = []
        try:
            for _ in range(steps):
                sync(device); t0 = time.perf_counter()
                lp, ol = model(x.to(device), lens.to(device))
                loss = ctc(lp.transpose(0, 1).float().cpu(), y, ol.cpu(), tl)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sync(device); times.append(time.perf_counter() - t0)
            drv, cur = mem_gb(device)
            row = {"B": B, "T": T, "cost_ratio": B * T * T / osk.ENC_COST, "steps": steps, "step_s": times,
                   "step_s_after_first": float(np.mean(times[1:])) if len(times) > 1 else None, "mps_driver_gb": drv, "mps_current_gb": cur, "ok": True}
            del lp, loss
        except RuntimeError as e:                      # メモリ不足など。その場で止まるだけで、結果はゆがまない
            row = {"B": B, "T": T, "steps": steps, "ok": False, "error": str(e)[:300]}
        rows.append(row)
        print(f"  読み取り部 {B:3d} 件 × {T:4d} フレーム: " + (
            f"1 ステップ {', '.join(f'{t:.2f}' for t in row['step_s'])} 秒、MPS 確保 {row['mps_driver_gb']:.2f}GB（使用中 {row['mps_current_gb']:.2f}GB）"
            if row["ok"] and device == "mps" else f"1 ステップ {', '.join(f'{t:.2f}' for t in row['step_s'])} 秒" if row["ok"] else f"失敗: {row['error']}"), flush=True)
    del model, opt
    free(device)
    return rows


# ---------------------------------------------------------------- 3. 一体型のいちばん重いバッチ

def load_train_model(device: str):
    """train_llm.py と同じ作り方（段階③。つなぎ部＋LoRA を学習する形）で、_fix を読み込む。"""
    from swipe_llm import build_model
    model, tok = build_model(ENC_RW, "small", lora=True, r=16, grad_ckpt=device != "cuda")
    ck = torch.load(FIX, map_location="cpu")
    model.load_state_dict(ck["trainable"], strict=False)
    osk.check_trainable(model, ck, mode="init")
    model.to(device).train()
    model.encoder.eval()
    return model, tok


def batch_shape(batch, n_prompt: int) -> dict:
    x, lens, counts, targets = batch
    ls, a, ctxs = [int(v) for v in lens.tolist()], 0, []
    for c, tgt in zip(counts, targets):
        ctxs.append(osk.context_len(ls[a:a + c], len(tgt), n_prompt))
        a += c
    return {"n_sent": len(counts), "n_strokes": len(ls), "T": int(x.shape[1]), "frames_padded": len(ls) * int(x.shape[1]),
            "cost": len(ls) * int(x.shape[1]) ** 2, "max_stroke": max(ls), "max_ctx": max(ctxs)}


def pick_batches(forms: str, n_draw: int, n_prompt: int, max_ctx: int) -> dict:
    """本番と同じデータの流れ（MixedFormSamples → strip_meta → batches_from。子プロセスなし）から n_draw 例ぶんのバッチを組み、いちばん重いものを選ぶ。"""
    from train_llm import batches_from
    random.seed(1)                                     # batches_from は、全体の random でバッチの順番を混ぜる
    stats = osk.new_stats()
    ds = osk.MixedFormSamples("small", seed=1, forms=forms, max_stroke_frames=osk.OS_MAX_FRAMES, max_sent_frames=osk.OS_MAX_FRAMES,
                              max_ctx=max_ctx, n_prompt=n_prompt)
    gen = batches_from(osk.strip_meta(iter(ds), stats), 8)
    best_cost, best_ctx, shapes = None, None, []
    for _ in range(max(1, n_draw // 8)):
        b = next(gen)
        sh = batch_shape(b, n_prompt)
        shapes.append(sh)
        if best_cost is None or sh["cost"] > best_cost[1]["cost"]:
            best_cost = (b, sh)
        if best_ctx is None or sh["max_ctx"] > best_ctx[1]["max_ctx"]:
            best_ctx = (b, sh)
    summary = {"batches": len(shapes), "frames_padded_mean": float(np.mean([s["frames_padded"] for s in shapes])),
               "frames_padded_max": int(max(s["frames_padded"] for s in shapes)), "max_ctx_max": int(max(s["max_ctx"] for s in shapes)),
               "emitted": dict(stats["emitted"]), "skipped": {k: dict(v) for k, v in stats["skipped"].items()}}
    return {"heaviest_encoder": best_cost, "longest_context": best_ctx, "summary": summary}


def longest_one_batch(n_draw: int, n_prompt: int, max_ctx: int):
    """上限以内でいちばん長い 8 文を、一筆にしたバッチ（参考）。"""
    from swipe_llm import collate_sents
    ds = osk.MixedFormSamples("small", seed=2, p_word=0.0, forms="one:1", max_stroke_frames=osk.OS_MAX_FRAMES, max_sent_frames=osk.OS_MAX_FRAMES,
                              max_ctx=max_ctx, n_prompt=n_prompt)
    it = iter(ds)
    items = [next(it)[:2] for _ in range(n_draw)]
    items.sort(key=lambda s: -sum(len(f) for f in s[0]))
    b = collate_sents(items[:8])
    return b, batch_shape(b, n_prompt)


def step_llm(model, opt, params, batch, device: str, steps: int) -> dict:
    x, lens, counts, targets = batch
    free(device)
    times = []
    try:
        for _ in range(steps):
            sync(device); t0 = time.perf_counter()
            loss, _, _ = model(x.to(device), lens.to(device), counts, targets)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sync(device); times.append(time.perf_counter() - t0)
        drv, cur = mem_gb(device)
        out = {"steps": steps, "step_s": times, "step_s_after_first": float(np.mean(times[1:])) if len(times) > 1 else None,
               "mps_driver_gb": drv, "mps_current_gb": cur, "loss": float(loss.item()), "ok": True}
        del loss
    except RuntimeError as e:
        out = {"steps": steps, "ok": False, "error": str(e)[:300]}
    return out


def bench_llm(device: str, steps: int, n_draw: int, forms: str) -> dict:
    model, tok = load_train_model(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    n_prompt, max_ctx = len(model.prompt_ids), int(model.lm.config.n_positions)
    out: dict = {"n_draw": int(n_draw), "streams": {}}
    todo = []
    for label, f in (("B", forms), ("ctrl", CTRL_FORMS)):
        picked = pick_batches(f, n_draw, n_prompt, max_ctx)
        out["streams"][label] = {"forms": f, "summary": picked["summary"]}
        todo += [(label, "heaviest_encoder", *picked["heaviest_encoder"]), (label, "longest_context", *picked["longest_context"])]
    b, sh = longest_one_batch(max(64, n_draw // 4), n_prompt, max_ctx)
    todo.append(("ref", "longest_8_one", b, sh))
    for label, which, batch, sh in todo:
        r = step_llm(model, opt, params, batch, device, steps)
        r["shape"] = sh
        out["streams"].setdefault(label, {})[which] = r
        name = {"heaviest_encoder": "なぞりの本数 × 長さ² が最大", "longest_context": "文脈の長さが最大", "longest_8_one": "いちばん長い 8 文を一筆に（参考）"}[which]
        print(f"  一体型 {label:4s} {name}（{sh['n_strokes']} 本 × {sh['T']} フレーム、文脈 {sh['max_ctx']} トークン）: " + (
            f"1 ステップ {', '.join(f'{t:.2f}' for t in r['step_s'])} 秒" + (f"、MPS 確保 {r['mps_driver_gb']:.2f}GB" if device == "mps" else "")
            if r["ok"] else f"失敗: {r['error']}"), flush=True)
    del model, opt, params, todo
    free(device)
    return out


# ---------------------------------------------------------------- 4. 本番と同じ道

def run_script(script: str, args: list, log_path: Path) -> tuple:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, "-B", str(HERE / script), *[str(a) for a in args]], cwd=str(HERE), env=env, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pipeline_encoder(out_dir: Path, stamp: str, args, steps: int) -> dict:
    name = f"bench_{stamp}_enc"
    a = ["--init", ENC0, "--name", name, "--steps", steps, "--lr", "2e-4", "--warmup", 200, "--ja_mix", args.ja_mix, "--max_frames", osk.OS_MAX_FRAMES,
         "--seed", 1, "--eval_every", 100000, "--out_dir", out_dir]
    if args.quick:
        a += ["--dev_n", 50, "--long_dev_n", 8]
    if args.device:
        a += ["--device", args.device]
    code, sec = run_script("train_encoder_os.py", a, out_dir / f"{name}.out")
    out: dict = {"name": name, "steps": steps, "returncode": code, "seconds": sec}
    if code != 0:
        out["error"] = (out_dir / f"{name}.out").read_text(encoding="utf-8")[-1500:]
        return out
    rows = read_jsonl(out_dir / f"{name}_lengths.jsonl")
    man = json.loads((out_dir / f"{name}_manifest.json").read_text(encoding="utf-8"))
    keep = rows[DROP_FIRST:] if len(rows) > DROP_FIRST else rows
    mems = [r["mps_mem"] for r in rows if r.get("mps_mem") is not None]
    out.update({"wait_s": stat([r["wait_s"] for r in keep]), "step_s": stat([r["step_s"] for r in keep]),
                "mps_mem_max_gb": max(mems) / 2 ** 30 if mems else None, "eval_s": (man["extra"].get("eval_seconds") or [None])[-1],
                "shapes": len({(r["B"], r["T"]) for r in rows}), "T_max": max(r["T"] for r in rows), "dropped_first": min(DROP_FIRST, len(rows) - len(keep)),
                "device": man.get("device")})
    return out


def pipeline_llm(out_dir: Path, stamp: str, args, steps: int, label: str, forms: str) -> dict:
    name = f"bench_{stamp}_llm{label}"
    a = ["--stage", 3, "--size", "small", "--init", FIX, "--encoder", ENC_RW, "--forms", forms, "--max_stroke_frames", osk.OS_MAX_FRAMES,
         "--max_sent_frames", osk.OS_MAX_FRAMES, "--steps", steps, "--batch", 8, "--lr", "2e-4", "--warmup", 50, "--seed", 1, "--save", "last",
         "--eval_every", 100000, "--out_dir", out_dir, "--name", name]
    if args.quick:
        a += ["--dev_sent", 4, "--dev_word", 2]
    if args.device:
        a += ["--device", args.device]
    code, sec = run_script("train_llm.py", a, out_dir / f"{name}.out")
    out: dict = {"name": name, "forms": forms, "steps": steps, "returncode": code, "seconds": sec}
    if code != 0:
        out["error"] = (out_dir / f"{name}.out").read_text(encoding="utf-8")[-1500:]
        return out
    rows = read_jsonl(out_dir / f"{name}_lengths.jsonl")
    man = json.loads((out_dir / f"{name}_manifest.json").read_text(encoding="utf-8"))
    # 計算の秒：i 番目の行の since_prev_s は、i−1 番目のバッチの計算の時間（最後のバッチの分は、記録に出ない）
    comp = [rows[i + 1]["since_prev_s"] for i in range(len(rows) - 1)]
    waits = [r["wait_s"] for r in rows]
    comp_k, wait_k = (comp[DROP_FIRST:], waits[DROP_FIRST:]) if len(comp) > DROP_FIRST else (comp, waits)
    mems = [r["mps_mem"] for r in rows if r.get("mps_mem") is not None]
    # 開発用の評価 1 回の時間：最後のバッチを渡してから終わりまでの秒 − 1 ステップの計算（中央値）。記録を書く時間も少し入る
    tail = man["extra"]["seconds"] - rows[-1]["t"] if man["extra"].get("seconds") is not None else None
    med = float(np.median(comp_k)) if comp_k else 0.0
    out.update({"wait_s": stat(wait_k), "step_s": stat(comp_k), "mps_mem_max_gb": max(mems) / 2 ** 30 if mems else None,
                "eval_s": max(0.0, tail - med) if tail is not None else None, "first_batch_wait_s": rows[0]["wait_s"],
                "max_stroke": max(r["max_stroke"] for r in rows), "max_ctx": max(r["max_ctx"] for r in rows),
                "skipped": man["extra"].get("skipped"), "emitted": man["extra"].get("emitted"), "device": man.get("device")})
    return out


# ---------------------------------------------------------------- 5. 復号 1 回の時間

def bench_decode(device: str, n: int) -> dict:
    from eval_decode import run as decode_run
    from eval_llm import load
    model, tok = load(FIX, device)
    items = osk.make_eval_items(osk.parse_idx("mon")[:n], ["chunk", "one"])
    out: dict = {"n": int(n), "alpha": EVAL_ALPHA, "set": "mon"}
    for cond in ("chunk", "one"):
        times = []
        for it in items[cond]:
            sync(device); t0 = time.perf_counter()
            decode_run(model, tok, device, [(it["feats"], it["gold_r"], it["gold_s"])], EVAL_ALPHA, 8)
            sync(device); times.append(time.perf_counter() - t0)
        out[cond] = stat(times)
        print(f"  復号 {cond:5s}: 1 文 平均 {out[cond]['mean']:.2f} 秒（{n} 文。監視用の文）", flush=True)
    del model
    free(device)
    return out


# ---------------------------------------------------------------- 6. 見積もり

def estimate(res: dict, K: int, N: int) -> dict:
    """段ごとの所要時間（秒）の見積もり。測れていないものは None。"""
    est: dict = {"K": K, "N": N}
    pipe = res.get("pipeline") or {}
    e = pipe.get("encoder") or {}
    if e.get("step_s", {}).get("mean") is not None:
        per = e["step_s"]["mean"] + e["wait_s"]["mean"]
        n_eval = math.ceil(K / 500)
        est["enc"] = {"seconds": K * per + n_eval * (e.get("eval_s") or 0.0), "per_step_s": per, "evals": n_eval, "eval_s": e.get("eval_s")}
    for label, key in (("Bllm・Bboth（形を混ぜる）", "llm_B"), ("ctrl・ctlnew（文節ごとだけ）", "llm_ctrl")):
        m = pipe.get(key) or {}
        if m.get("step_s", {}).get("mean") is not None:
            per = m["step_s"]["mean"] + m["wait_s"]["mean"]
            n_eval = math.ceil(N / 250)
            est[key] = {"label": label, "seconds": N * per + n_eval * (m.get("eval_s") or 0.0), "per_step_s": per, "evals": n_eval, "eval_s": m.get("eval_s")}
    d = res.get("decode") or {}
    if d.get("chunk", {}).get("mean") is not None:
        n_chunk = 6 * 100 + 200 + 200                  # α を決める 6 値 × 100 文、m1、m2
        n_one = 6 * 100 + 6 * 200 + 200                # α、m1 の one・lift1・lift2・参考 3 条件、m2
        n_one_core = 6 * 100 + 3 * 200 + 200
        # --also_alpha（run_onestroke.sh は、どの評価にも付ける）：選ばれた α が共通の α と違う条件だけ、最初の組をもう一度測る。
        # 最大で、chunk の 200 回 ＋ one・lift1・lift2 の 600 回（どの条件も、選ばれた α が共通の α と違ったとき）
        also_n = 200 + 3 * 200
        also_s = 200 * d["chunk"]["mean"] + 3 * 200 * d["one"]["mean"]
        est["eval"] = {"decodes": n_chunk + n_one, "seconds": n_chunk * d["chunk"]["mean"] + n_one * d["one"]["mean"],
                       "decodes_core": n_chunk + n_one_core, "seconds_core": n_chunk * d["chunk"]["mean"] + n_one_core * d["one"]["mean"],
                       "also_alpha_max": {"decodes": also_n, "seconds": also_s},
                       "seconds_max": n_chunk * d["chunk"]["mean"] + n_one * d["one"]["mean"] + also_s,
                       "seconds_core_max": n_chunk * d["chunk"]["mean"] + n_one_core * d["one"]["mean"] + also_s,
                       "note": "1 モデルぶん。seconds には、--also_alpha の分（最大 800 回。seconds_max には入れてある）と、α の候補を足した分（1 モードあたり 200 回）は入っていない"}
    if all(k in est for k in ("enc", "llm_B", "llm_ctrl", "eval")):
        est["all"] = {"seconds": est["enc"]["seconds"] + 2 * est["llm_B"]["seconds"] + 2 * est["llm_ctrl"]["seconds"] + 6 * est["eval"]["seconds"],
                      "seconds_core": est["enc"]["seconds"] + 2 * est["llm_B"]["seconds"] + est["llm_ctrl"]["seconds"] + 5 * est["eval"]["seconds_core"],
                      "seconds_max": est["enc"]["seconds"] + 2 * est["llm_B"]["seconds"] + 2 * est["llm_ctrl"]["seconds"] + 6 * est["eval"]["seconds_max"],
                      "seconds_core_max": est["enc"]["seconds"] + 2 * est["llm_B"]["seconds"] + est["llm_ctrl"]["seconds"] + 5 * est["eval"]["seconds_core_max"],
                      "note": "読み取り部 ＋ 一体型 4 本 ＋ 評価 6 モデル。P01 の追加学習（数分）と、読み取り部だけの評価（数分）は入っていない。"
                              "core は、ctlnew と参考の条件を外した形（一体型 3 本、評価 5 モデル）"}
    return est


def hm(sec) -> str:
    return "—" if sec is None else f"{sec / 60:.0f} 分" if sec < 5400 else f"{sec / 3600:.1f} 時間"


def bench_md(res: dict) -> str:
    q = res["quick"]
    md = ["# 一筆入力の実験 1：見積もり" + ("（--quick：入口の確認だけ。**値は見積もりには使えない**）" if q else ""), "",
          f"装置 {res['device']}、{res['created']}、全体 {res['seconds']:.0f} 秒。K={res['K']}、N={res['N']}。", "",
          "## 1. データ作りの速さ（1 プロセス。1 例あたり）", "",
          "| 形・種類 | ミリ秒 | フレーム数の平均 |", "|---|---|---|"]
    for k, v in list(res["data"]["forms_ms"].items()) + list(res["data"]["kinds_ms"].items()):
        md.append(f"| {k} | {v['ms']:.1f} | {v['frames']:.0f} |")
    md += ["", "## 2. 読み取り部のいちばん重いバッチ（件数 × 長さ² ≤ 128×384²）", "", "| 件数 × 長さ | 1 ステップ（秒） | MPS 確保（GB） | 使用中（GB） |", "|---|---|---|---|"]
    for r in res["encoder_batches"]:
        md.append(f"| {r['B']} × {r['T']} | " + (f"{', '.join(f'{t:.2f}' for t in r['step_s'])} | {r['mps_driver_gb'] if r['mps_driver_gb'] is None else round(r['mps_driver_gb'], 2)} | "
                                                 f"{r['mps_current_gb'] if r['mps_current_gb'] is None else round(r['mps_current_gb'], 2)} |" if r["ok"] else f"失敗: {r['error'][:80]} | | |"))
    md += ["", "## 3. 一体型のいちばん重いバッチ（本番と同じデータの流れから選んだ）", "",
           "| データの流れ | どのバッチ | なぞりの本数 × 長さ | 文脈（トークン） | 1 ステップ（秒） | MPS 確保（GB） |", "|---|---|---|---|---|---|"]
    for label, s in res["llm_batches"]["streams"].items():
        for which in ("heaviest_encoder", "longest_context", "longest_8_one"):
            if which in s:
                r = s[which]
                md.append(f"| {label} | {which} | {r['shape']['n_strokes']} × {r['shape']['T']} | {r['shape']['max_ctx']} | "
                          + (f"{', '.join(f'{t:.2f}' for t in r['step_s'])} | {r['mps_driver_gb'] if r['mps_driver_gb'] is None else round(r['mps_driver_gb'], 2)} |" if r["ok"] else "失敗 | |"))
    if res.get("pipeline"):
        md += ["", f"## 4. 本番と同じ道（最初の {DROP_FIRST} ステップを捨てた残り）", "",
               "| 何を | ステップ | データを待った秒（平均／中央値／90%／最大） | 計算の秒（平均／中央値／90%／最大） | MPS の最大（GB） | 開発用の評価 1 回（秒） |", "|---|---|---|---|---|---|"]
        for key, r in res["pipeline"].items():
            if r.get("returncode") != 0:
                md.append(f"| {key} | {r.get('steps')} | 失敗（終了コード {r.get('returncode')}） | | | |")
                continue
            f4 = lambda s: "／".join("—" if s[k] is None else f"{s[k]:.3f}" for k in ("mean", "median", "p90", "max"))   # noqa: E731
            md.append(f"| {key} | {r['steps']} | {f4(r['wait_s'])} | {f4(r['step_s'])} | {'—' if r['mps_mem_max_gb'] is None else round(r['mps_mem_max_gb'], 2)} | "
                      f"{'—' if r['eval_s'] is None else round(r['eval_s'], 1)} |")
    md += ["", "## 5. 復号 1 回の時間（_fix、監視用の文、α=0.5）", "", "| 条件 | 平均（秒） | 最大（秒） | 文の数 |", "|---|---|---|---|"]
    for cond in ("chunk", "one"):
        d = res["decode"][cond]
        md.append(f"| {cond} | {d['mean']:.2f} | {d['max']:.2f} | {d['n']} |")
    est = res["estimate"]
    md += ["", "## 6. 見積もり" + ("（--quick の値なので、使えない）" if q else ""), "", "| 段 | 見積もり | 中身 |", "|---|---|---|"]
    if "enc" in est:
        md.append(f"| enc（読み取り部 K={est['K']}） | {hm(est['enc']['seconds'])} | 1 ステップ {est['enc']['per_step_s']:.2f} 秒 ＋ 確認 {est['enc']['evals']} 回 |")
    for key in ("llm_B", "llm_ctrl"):
        if key in est:
            md.append(f"| {est[key]['label']}（N={est['N']}）1 本 | {hm(est[key]['seconds'])} | 1 ステップ {est[key]['per_step_s']:.2f} 秒 ＋ 確認 {est[key]['evals']} 回 |")
    if "eval" in est:
        md.append(f"| 評価 1 モデル | {hm(est['eval']['seconds'])}（core なら {hm(est['eval']['seconds_core'])}）。上の端 {hm(est['eval'].get('seconds_max'))}（core {hm(est['eval'].get('seconds_core_max'))}） | "
                  f"復号 {est['eval']['decodes']} 回（core {est['eval']['decodes_core']} 回）。上の端は、--also_alpha の分（最大 {est['eval'].get('also_alpha_max', {}).get('decodes', 800)} 回）を足した値。"
                  f"α の候補を足した分（選ばれた α が候補の端のときだけ。最大 400 回）と、A の突き合わせの測り直し（最大 200 回）は入っていない |")
    if "all" in est:
        md.append(f"| all（合わせて） | {hm(est['all']['seconds'])}（CORE=1 なら {hm(est['all']['seconds_core'])}）。上の端 {hm(est['all'].get('seconds_max'))}（CORE=1 なら {hm(est['all'].get('seconds_core_max'))}） | "
                  f"{est['all']['note']}。上の端は、どの評価にも --also_alpha の分（最大）を足した値（α の候補を足した分は入っていないので、いちばん上の値ではない） |")
    md += ["", "見積もりで K や N を変えるのは、plan を作る前（測る文の結果を見る前）。本番でも、最初の 100 ステップの実測が見積もりと 3 割以上ずれたら、原因を見る。", ""]
    return "\n".join(md)


def main() -> int:
    ap = argparse.ArgumentParser(description="一筆入力の実験 1 の見積もり（1 ステップの時間とメモリ、所要時間）")
    ap.add_argument("--out_dir", required=True, help="書いてよい場所（results/ の下は不可）")
    ap.add_argument("--K", type=int, default=4000, help="読み取り部の更新数（見積もりに使う）")
    ap.add_argument("--N", type=int, default=2500, help="一体型の更新数（見積もりに使う）")
    ap.add_argument("--forms", default=osk.DEFAULT_FORMS, help="一体型の形の割合（B の割合）")
    ap.add_argument("--ja_mix", default=osk.DEFAULT_JA_MIX, help="読み取り部の、日本語の合成の中の割合")
    ap.add_argument("--quick", action="store_true", help="入口が動くことの確認用（1〜3 ステップ。値は見積もりには使えない）")
    ap.add_argument("--skip_pipeline", action="store_true", help="4（本番と同じ道）を飛ばす")
    ap.add_argument("--device", default="", help="空なら自動（mps → cuda → cpu）")
    args = ap.parse_args()
    try:
        osk.parse_mix(args.forms, osk.FORMS); osk.parse_mix(args.ja_mix, osk.KINDS)
    except ValueError as e:
        ap.error(f"--forms／--ja_mix: {e}")
    out_dir = Path(args.out_dir).resolve()
    if out_dir == R.resolve() or R.resolve() in out_dir.parents:
        ap.error(f"--out_dir を results/ の下に置かない: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    q = args.quick
    stamp = time.strftime("%m%d_%H%M%S")
    t0 = time.time()
    res: dict = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": [str(a) for a in sys.argv], "quick": bool(q), "device": device,
                 "K": int(args.K), "N": int(args.N), "forms": args.forms, "ja_mix": args.ja_mix, "versions": runlog.versions(),
                 "env": {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith("PYTORCH_MPS_")}}
    print(f"見積もり{'（--quick）' if q else ''}: device={device}、出力先 {out_dir}", flush=True)

    print("1. データ作りの速さ", flush=True)
    res["data"] = bench_data(20 if q else 200, args.forms, args.ja_mix)
    print("  形ごと（ミリ秒）: " + "、".join(f"{k} {v['ms']:.1f}" for k, v in res["data"]["forms_ms"].items())
          + " ｜種類ごと: " + "、".join(f"{k} {v['ms']:.1f}" for k, v in res["data"]["kinds_ms"].items()), flush=True)

    print("2. 読み取り部のいちばん重いバッチ", flush=True)
    res["encoder_batches"] = bench_encoder(device, 1 if q else 3)

    print("3. 一体型のいちばん重いバッチ", flush=True)
    res["llm_batches"] = bench_llm(device, 1 if q else 3, 200 if q else 2000, args.forms)

    print("5. 復号 1 回の時間", flush=True)             # 4 は別のプロセスを動かすので、モデルを持たない最後に回す
    res["decode"] = bench_decode(device, 1 if q else 20)   # 20 文ずつ（評価 1 モデルの約 3,000 回に延ばす値なので、5 文では粗い）

    if args.skip_pipeline:
        res["pipeline"] = None
        print("4. 本番と同じ道: 飛ばした（--skip_pipeline）", flush=True)
    else:
        print("4. 本番と同じ道（学習スクリプトを実際に動かす）", flush=True)
        pipe = {"encoder": pipeline_encoder(out_dir, stamp, args, 3 if q else 250),
                "llm_B": pipeline_llm(out_dir, stamp, args, 3 if q else 65, "B", args.forms),
                "llm_ctrl": pipeline_llm(out_dir, stamp, args, 3 if q else 65, "C", CTRL_FORMS)}
        res["pipeline"] = pipe
        for key, r in pipe.items():
            if r["returncode"] != 0:
                print(f"  {key}: 失敗（終了コード {r['returncode']}）\n{r.get('error', '')}", flush=True)
            else:
                print(f"  {key}（{r['steps']} ステップ、全体 {r['seconds']:.0f} 秒）: データを待った秒 平均 {r['wait_s']['mean']:.3f}、計算の秒 平均 {r['step_s']['mean'] if r['step_s']['mean'] is None else round(r['step_s']['mean'], 3)}"
                      f"、MPS の最大 {'—' if r['mps_mem_max_gb'] is None else f'{r['mps_mem_max_gb']:.2f}GB'}、開発用の評価 1 回 {'—' if r['eval_s'] is None else f'{r['eval_s']:.1f} 秒'}", flush=True)

    res["estimate"] = estimate(res, args.K, args.N)
    res["seconds"] = round(time.time() - t0, 1)
    runlog.write_json(out_dir / "os1_bench.json", res, overwrite=True)            # 測り直すたびに書き直す。時刻を付けた控えも残す
    runlog.write_json(out_dir / f"os1_bench_{stamp}.json", res, overwrite=True)
    md = bench_md(res)
    (out_dir / "os1_bench.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(f"書き出し: {out_dir}/os1_bench.json, os1_bench_{stamp}.json, os1_bench.md", flush=True)
    failed = [k for k, r in (res.get("pipeline") or {}).items() if r.get("returncode") != 0]
    failed += [f"読み取り部 {r['B']}×{r['T']}" for r in res["encoder_batches"] if not r["ok"]]
    failed += [f"一体型 {label} {w}" for label, s in res["llm_batches"]["streams"].items() for w in ("heaviest_encoder", "longest_context", "longest_8_one")
               if w in s and not s[w]["ok"]]
    if failed:
        print("失敗したもの: " + "、".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
