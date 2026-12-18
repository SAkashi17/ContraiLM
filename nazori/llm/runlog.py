"""実験の記録（一筆入力の実験 1）：ファイルのハッシュ、重みのハッシュ、実行の記録（manifest）、フォルダの控え。

プログラムを Git で管理していないので、「どのコード・どのデータ・どの重みで回したか」を、結果の横の
<名前>_manifest.json に書き残す。比べる 2 つの学習の設定がそろっているかは、この記録で確かめる（eval_onestroke.py の compare・guard）。

  sha256_file(path)                 ファイルの sha256
  state_hash(state_dict)            重みの辞書の sha256（名前の順に、型・形・バイト列）
  code_hashes()                     llm/*.py と common/*.py の sha256
  manifest(args, files, extra)      実行の記録（辞書）。値は文字列・数・真偽・リスト・辞書だけ
  write_json(path, obj, overwrite)  JSON を書く。同じ名前があれば FileExistsError（overwrite=True で上書き）
  snapshot_dir(path, with_hash)     フォルダの控え（相対パス → 大きさ・更新時刻）。前後で比べて「触っていないこと」を確かめる

読み込んだだけでは何も起きない（ファイルを書かない）。torch と transformers は読み込まない（版は名前だけで調べる）。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PACKAGES = ("torch", "transformers", "peft", "numpy", "scipy")
DATA_HASHED = ("sentences_train.jsonl", "sentences_test.jsonl", "words.jsonl", "futo_train_meta.json", "futo_dev_meta.json")
DATA_SIZE_ONLY = ("futo_train_points.npy", "futo_train_offsets.npy", "futo_train_words.txt",
                  "futo_dev_points.npy", "futo_dev_offsets.npy", "futo_dev_words.txt")   # 大きいので、大きさだけ
ENV_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
ENV_PREFIX = "PYTORCH_MPS_"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def state_hash(state_dict) -> str:
    """重みの辞書（名前 → テンソル）の sha256。名前の順に、名前・型・形・バイト列を足していく。"""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        v = state_dict[name]
        a = np.ascontiguousarray(v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
        h.update(name.encode("utf-8")); h.update(str(a.dtype).encode()); h.update(str(tuple(a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def code_hashes() -> dict:
    """llm/*.py と common/*.py の sha256（Git で管理していないため、コードの版の代わりにする）。"""
    out = {}
    for d in (HERE, HERE.parent / "common"):
        for p in sorted(d.glob("*.py")):
            out[f"{d.name}/{p.name}"] = sha256_file(p)
    return out


def versions() -> dict:
    """Python と主なパッケージの版（パッケージは読み込まずに調べる。入っていなければ None）。"""
    out = {"python": sys.version.split()[0]}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def file_entry(path, with_hash: bool = True) -> dict:
    """ファイル 1 つの記録：場所・あるか・大きさ・sha256。ないファイルは exists=False。"""
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "exists": False, "size": None, "sha256": None}
    return {"path": str(p), "exists": True, "size": int(p.stat().st_size), "sha256": sha256_file(p) if with_hash else None}


def plain(obj):
    """JSON に書ける値（文字列・数・真偽・リスト・辞書・None）に直す。numpy の数は Python の数に、Path は文字列にする。

    直せない型（テンソルなど）は TypeError。黙って文字列にはしない（記録の型が崩れると、あとの照合が黙って外れるため）。
    """
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (Path, os.PathLike)):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [plain(v) for v in obj.tolist()]
    raise TypeError(f"記録に入れられない型: {type(obj).__name__}")


def manifest(args: dict, files: dict, extra: dict | None = None) -> dict:
    """実行の記録を作る（書き出しは write_json）。

    args  : 引数の全部（argparse の vars(args) をそのまま渡してよい）
    files : 名前 → 場所。初期の重み（init）・読み取り部（encoder）・出力の重み（out）など。None や空の場所は飛ばす。
            ないファイルは exists=False で残す。"plan" という名前があれば、それを決めごとのファイルとして記録する。
            なければ、出力の重み（out）と同じフォルダの os1_plan*.json を探して記録する（なければ空）。
    extra : 学習なら、形や種類ごとの出した数・外した数、読み取り部の重みの前後のハッシュ、かかった秒、装置（device）など

    返り値の files は、名前 → {"path", "exists", "size", "sha256"}。渡したファイルのほかに、llm/data の文・単語のデータと
    FUTO の説明（futo_*_meta.json）が、ファイル名を名前にして入る。大きい FUTO の配列は大きさだけ（sha256 は None）。
    """
    args = plain(dict(args))
    extra = plain(dict(extra or {}))
    rec_files = {}
    for name, path in files.items():
        if path is None or str(path) == "":
            continue
        rec_files[str(name)] = file_entry(path)
    for name in DATA_HASHED + DATA_SIZE_ONLY:
        rec_files.setdefault(name, file_entry(DATA / name, with_hash=name in DATA_HASHED))

    plans = {}
    if "plan" in rec_files:
        if rec_files["plan"]["exists"]:
            plans[Path(rec_files["plan"]["path"]).name] = rec_files["plan"]["sha256"]
    elif files.get("out"):
        for p in sorted(Path(files["out"]).parent.glob("os1_plan*.json")):
            plans[p.name] = sha256_file(p)

    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": [str(a) for a in sys.argv],
        "args": args,
        "seed": args.get("seed"),
        "workers": args.get("workers"),
        "files": rec_files,
        "code": code_hashes(),
        "versions": versions(),
        "device": extra.get("device", args.get("device")),
        "platform": platform.platform(),
        "env": {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith(ENV_PREFIX)} | {k: os.environ.get(k) for k in ENV_KEYS},
        "plan": plans,
        "extra": extra,
    }


def write_json(path, obj, overwrite: bool = False) -> None:
    """JSON を書く。同じ名前があれば FileExistsError（overwrite=True で上書き）。フォルダがなければ作る。"""
    p = Path(path)
    text = json.dumps(plain(obj), ensure_ascii=False, indent=1) + "\n"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w" if overwrite else "x", encoding="utf-8") as f:      # "x" は、あれば FileExistsError
        f.write(text)


def snapshot_dir(path, with_hash: bool = False) -> dict:
    """フォルダの控え：相対パス → {"size", "mtime_ns"（, "sha256"）}。リンクはたどらない。フォルダがなければ空の辞書。

    検査の前後で 2 回とり、同じ辞書かどうかで「触っていないこと」を確かめる（test_backcompat.py の BC7 など）。
    """
    root = Path(path)
    out = {}
    if not root.is_dir():
        return out
    for d, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            p = Path(d) / name
            st = p.lstat()
            rec = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
            if with_hash and p.is_file() and not p.is_symlink():
                rec["sha256"] = sha256_file(p)
            out[str(p.relative_to(root))] = rec
    return out
