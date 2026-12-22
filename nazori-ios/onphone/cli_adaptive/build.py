"""再順位付けのための点の内訳を、一時コピーからだけ取得する。"""
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
phone = here.parent
device = phone.parent/"OnDevice"
framework = phone/"xcframework/build-apple/llama.xcframework/macos-arm64_x86_64"
out = phone/"work/adaptive"
out.mkdir(exist_ok=True, parents=True)
source = (device/"SentenceReader.swift").read_text()
for original, replacement in (
    ("let weights: Weights", "var bonusesForRead = [String: Double]()\n    var before = Set<String>()\n    let weights: Weights"),
    ("        if let lexicon, kept == nil", """        bonusesForRead.removeAll()
        before = Set(found.map { $0.reading })
        if let lexicon, kept == nil"""),
    ("        let known = Set(found", "        bonusesForRead = bonuses\n        let known = Set(found"),
):
    assert source.count(original) == 1
    source = source.replace(original, replacement)
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp)/"SentenceReader.swift"
    src.write_text(source)
    files = sorted(p for p in device.glob("*.swift") if p.stem not in ("DeviceReader","SentenceReader"))
    subprocess.run(["swiftc","-O","-swift-version","5","-module-cache-path",out/"modules",
                    "-F",framework,"-framework","llama","-framework","Accelerate",
                    "-Xlinker","-rpath","-Xlinker",framework,*files,src,here/"main.swift","-o",out/"extract"],check=True)
