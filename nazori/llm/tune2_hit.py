"""読みが合っているか（tune2.py と同じ決まり。tune2.py は引数で動くので、ここだけ分けた）。"""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "nazori-ios/compare")]
import score
hit = lambda c, r: score.kata(c["reading"]) == score.kata(r)  # noqa: E731
