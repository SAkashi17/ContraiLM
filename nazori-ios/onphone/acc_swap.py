"""LLM だけを差し替える（読み取り部・つなぎ部・言葉の埋め込みは PyTorch のまま）。"""
class Swap:
    def __init__(s, m, lm): s.m, s.lm = m, lm
    def __getattr__(s, k): return getattr(s.m, k)
