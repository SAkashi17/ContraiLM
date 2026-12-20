"""本体を編集せず、辞書の前の候補を保存し、時間情報を無効にできる計測版をビルド。"""

from pathlib import Path
import argparse
import subprocess
import tempfile

here = Path(__file__).resolve().parent
phone = here.parent
device = phone.parent / "OnDevice"
framework = phone / "xcframework/build-apple/llama.xcframework/macos-arm64_x86_64"
output = phone / "work/ambiguity"
output.mkdir(exist_ok=True, parents=True)

parser = argparse.ArgumentParser()
parser.add_argument("--probe", action="store_true")
probe = parser.parse_args().probe
with tempfile.TemporaryDirectory() as temp:
    swift = []
    for src in sorted(device.glob("*.swift")):
        if src.stem == "DeviceReader":
            continue
        edits = {
            "SentenceReader": [
                ("let weights: Weights", "var beforeDictionary: [Candidate] = []\n    let weights: Weights"),
                (
                    "        if let lexicon, kept == nil",
                    "        beforeDictionary = found.sorted { $0.totalScore > $1.totalScore }\n        if let lexicon, kept == nil",
                ),
            ],
            "Features": [
                ("let ratio = stay[k]", "let ratio = removeTime ? 1.0 : stay[k]"),
            ],
        }.get(src.stem)
        if probe and src.stem == "SentenceReader":
            edits = [
                ("private func score(_ texts:", "func score(_ texts:"),
                (
                    "scores[i] += Double(next[k][Int(weights.eos)])",
                    "continue  // 読みと区切りまで。表記や EOS を採点しない",
                ),
            ]
        if probe and src.stem == "Features":
            edits = None
        if edits:
            source = src.read_text()
            for old, new in edits:
                if source.count(old) != 1:
                    raise RuntimeError(f"計測場所を確認してください {old}")
                source = source.replace(old, new)
            src = Path(temp) / src.name
            src.write_text(source)
        swift.append(src)
    subprocess.run(
        [
            "swiftc",
            "-O",
            "-swift-version",
            "5",
            "-module-cache-path",
            Path(temp) / "modules",
            "-F",
            framework,
            "-framework",
            "llama",
            "-framework",
            "Accelerate",
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            framework,
            *swift,
            (here / "probe" if probe else here) / "main.swift",
            "-o",
            output / ("probe" if probe else "measure"),
        ],
        check=True,
    )
