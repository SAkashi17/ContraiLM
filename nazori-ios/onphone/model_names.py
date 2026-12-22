"""端末用の重みに付ける表示名。保存済みのモデルと結果ファイルの ID は保つ。"""
import argparse
import re
import unicodedata
from pathlib import Path


MODELS = Path(__file__).resolve().parent / "work" / "models"
NAMES = {
    "Mall_EC1": "現行キーボード版",
    "S_phone": "比較用の旧版",
    "R3_G": "初期の端末版",
    "X_EC2": "読み取り部の長期学習版",
    "X_EC1pr": "個人データ追加版",
    "Mall": "4モデル平均・旧読み取り部",
    "Mall_LLL1": "4モデル平均・会話学習前",
    "C1w": "会話と単語の追加学習版",
    "M50": "通常文と会話の平均（1対1）",
    "M75": "通常文と会話の平均（1対3）",
    "Mcc": "会話2モデル平均",
    "M6": "前文ありを含む6モデル平均",
}

# 最終比較の ID は探索設定も表す。重みの場所を調べる場合にだけ使う。
EXPERIMENT_WEIGHTS = {
    "X": "Mall_EC1", "X_wide": "Mall_EC1", "探索を広げた版": "Mall_EC1",
    "S": "S_phone", "EC2": "X_EC2", "EC1_pr": "X_EC1pr",
}


def model_id(name: str) -> str:
    """既存の ID と日本語名のどちらでも選べる。実験名の +b16 等は保持する。"""
    base, sep, suffix = unicodedata.normalize("NFC", name).partition("+")
    return next((k for k, v in NAMES.items() if v == base), base) + sep + suffix


def label(name: str) -> str:
    """sel.sh の合成データ比較で使う。未知の ID はそのまま返す。"""
    key = model_id(name)
    base, sep, suffix = key.partition("+")
    if base not in NAMES or (sep and not re.fullmatch(r"b[0-9]+", suffix)):
        return key
    width = suffix[1:] if sep else "12"
    return f"{NAMES[base]}・幅{width} [{key}]"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--path", metavar="モデル名", help="日本語名または実験 ID で重みの場所を表示（探索設定は含まない）")
    options.add_argument("--id", metavar="モデル名", help="実験用 ID を表示（未登録の ID はそのまま）")
    args = parser.parse_args()
    if args.id is not None:
        print(model_id(args.id))
    elif args.path is None:
        print("モデル名\t保存先（onphone/work/models 内）\t重み3ファイル")
        for key, name in NAMES.items():
            ready = all((MODELS / key / f).is_file() for f in ("model.gguf", "reader.bin", "vocab.bin"))
            print(name, key, "あり" if ready else "未配置", sep="\t")
    else:
        key = model_id(args.path)
        key = EXPERIMENT_WEIGHTS.get(key, key)
        if key not in NAMES:
            parser.error(f"一覧にないモデルです（{args.path}）")
        print(MODELS / key)
