"""LLM が使うメモリ（捨てて読み直せるファイルの分を除いた、iPhone の上限に数えられる分）を測る。 python mem.py <型> <n_ctx> <n_ubatch> [kv8]   ※ 1 回に 1 通り"""
import ctypes as C, re, sys, time
import numpy as np, torch
import llama_lm as K
libc = C.CDLL(None); self_ = C.c_uint32.in_dll(libc, "mach_task_self_")


def foot():                                          # phys_footprint：iOS がキーボードを止めるかどうかを決める数
    buf = (C.c_uint32 * 100)(); n = C.c_uint32(93); assert libc.task_info(self_, 22, buf, C.byref(n)) == 0; return C.c_uint64.from_buffer(buf, 144).value / 2**20


q, n, ub = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); kv8 = "kv8" in sys.argv; a = foot()
K.LINES.clear(); lm = K.LlamaLM(f"work/R3_G/{q}.gguf", n_ctx=n, kv8=kv8, ubatch=ub)
b = foot(); o = lm(inputs_embeds=torch.randn(1, 160, 768) * .1); c = o.past_key_values; T = []
for k in range(30):                                  # 8 本の候補を 30 文字ぶん伸ばす
    c.batch_select_indices(torch.tensor([0] * 8 if k == 0 else list(range(8)))); t = time.time(); o = lm(input_ids=torch.randint(10, 5000, (8, 1)), past_key_values=c); T.append(time.time() - t)
e = foot(); log = "".join(K.LINES); print(f"{q} 記憶 {n} 1 回 {ub}{' 8 ビット' if kv8 else ''}：増えたメモリ 読み込み後 {b - a:.1f} MB、計算後 {e - a:.1f} MB ｜ 8 本を 1 文字 {np.median(T) * 1000:.1f} ms ｜", "、".join(re.findall(r"(?:KV self size|compute buffer size|CPU_Mapped model buffer size)\s*=\s*[\d.]+ MiB", log)))
