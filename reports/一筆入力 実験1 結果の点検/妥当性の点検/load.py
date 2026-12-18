import os
import json
from pathlib import Path
R = Path(os.path.expanduser("~") + "/Downloads/人工知能演習/nazori/llm/results/onestroke")
ROLES = {"A": "os1_eval_A.json", "B0": "os1_eval_B0.json", "Bllm": "os1_eval_Bllm_s1.json", "ctrl": "os1_eval_ctrl_s1.json",
         "Bboth": "os1_eval_Bboth_s1.json", "ctlnew": "os1_eval_ctlnew_s1.json"}
def load_all():
    return {k: json.loads((R / v).read_text()) for k, v in ROLES.items()}
