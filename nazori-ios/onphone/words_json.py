import sys
from pathlib import Path
H = Path(__file__).resolve().parent; N = H.parents[1] / "nazori"; sys.path[:0] = [str(N / "llm"), str(N / "common")]
from eval_encoder import load_word_trials as W
