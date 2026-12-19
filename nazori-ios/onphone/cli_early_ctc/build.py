"""Swift の一時コピーに読み探索の記録を加える。既存の check を変更しない。"""
from pathlib import Path
import subprocess
import tempfile
import argparse

ap = argparse.ArgumentParser()
mode = ap.add_mutually_exclusive_group()
mode.add_argument("--test", action="store_true")
mode.add_argument("--audit", action="store_true")
args = ap.parse_args()
testing = args.test
name, extra = "check_early_ctc", []
here = Path(__file__).resolve().parent
phone = here.parent
device = phone.parent / "OnDevice"
framework = phone / "xcframework/build-apple/llama.xcframework/macos-arm64_x86_64"
source = (device / "SentenceReader.swift").read_text()
for old, new in [
    ("private struct Hypothesis {", "struct Hypothesis {"),
    ("private func includeContinuations(", "func includeContinuations("),
    ("private static func best(", "static func best("),
    ("private static func split(", "static func split("),
    ("            if settings.earlyTrajectory {", "            let seedCount = found.count\n            if settings.earlyTrajectory {"),
    ("            // 点数は書き進めるほど", "            trace.append((found, seedCount, kept, live, done))\n            // 点数は書き進めるほど"),
    ("        let surfaces = try findSurfaces", "        searchMS = elapsed(searchStart)\n        beforeDictionary = readings.map(\\.reading)\n        let surfaces = try findSurfaces"),
    ("        let readings = try findReadings", "        let searchStart = DispatchTime.now().uptimeNanoseconds\n        let readings = try findReadings"),
]:
    if source.count(old) != 1:
        raise RuntimeError(f"計測位置の変更を確認してください {old}")
    source = source.replace(old, new)
if testing:
    name, extra = "test_early_ctc", ["-D", "JOINT_TEST", here / "Tests.swift"]
if args.audit:
    name, extra = "audit_early_ctc", ["-D", "JOINT_AUDIT", here / "Audit.swift"]
    source = source.replace("let seedCount = found.count", "snapshots.append((live, next))\n            let seedCount = found.count")
with tempfile.TemporaryDirectory() as temp:
    src = Path(temp) / "SentenceReader.swift"
    src.write_text(source)
    swift = sorted(p for p in device.glob("*.swift") if p.stem not in ("DeviceReader", "SentenceReader"))
    (phone / "work").mkdir(exist_ok=True)
    subprocess.run(["swiftc", "-Onone" if testing else "-O", "-swift-version", "5", "-module-cache-path", Path(temp)/"modules",
                    "-F", framework, "-framework", "llama", "-framework", "Accelerate",
                    "-Xlinker", "-rpath", "-Xlinker", framework, *swift, src, here / "main.swift",
                    *extra,
                    "-o", phone / "work" / name], check=True)
