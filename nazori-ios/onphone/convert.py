"""公式の convert_hf_to_gguf.py を、zenz の語彙でも動くようにして使う（前処理の名前を「default」と答える。文字を番号に直すのは自分の側でするので、使わない）。 python -I convert.py <hf フォルダ> <出力.gguf> <型>"""
import sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H / "pylib"), str(H / "dl_convert")]
import convert_hf_to_gguf as C
C.Model.get_vocab_base_pre = lambda self, tok: "default"
sys.argv = ["convert", sys.argv[1], "--outfile", sys.argv[2], "--outtype", sys.argv[3]]; C.main()
