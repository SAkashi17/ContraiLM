"""llama.cpp（b4846）を、PyTorch の LLM の代わりに使うための、つなぎ。decode.py・decode2.py をそのまま動かせるように、同じ呼び方をそろえる。
構造体の形は b4846 の llama.h に合わせた手書き。既定値を読んで、ずれていないかを確かめる（_check）。"""
import ctypes as C
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
B = Path(__file__).resolve().parent / "llama/build/bin"; L = C.CDLL(str(B / "libllama.dylib")); p, i32, u32, f32, b1 = C.c_void_p, C.c_int32, C.c_uint32, C.c_float, C.c_bool


class MP(C.Structure): _fields_ = [("devices", p), ("n_gpu_layers", i32), ("split_mode", i32), ("main_gpu", i32), ("tensor_split", p), ("cb", p), ("cb_data", p), ("kv_overrides", p), ("vocab_only", b1), ("use_mmap", b1), ("use_mlock", b1), ("check_tensors", b1)]
class CP(C.Structure): _fields_ = [("n_ctx", u32), ("n_batch", u32), ("n_ubatch", u32), ("n_seq_max", u32), ("n_threads", i32), ("n_threads_batch", i32), ("rope", i32), ("pooling", i32), ("attention", i32), ("rope_freq_base", f32), ("rope_freq_scale", f32), ("yarn_ext", f32), ("yarn_attn", f32), ("yarn_fast", f32), ("yarn_slow", f32), ("yarn_orig_ctx", u32), ("defrag_thold", f32), ("cb_eval", p), ("cb_eval_data", p), ("type_k", i32), ("type_v", i32), ("logits_all", b1), ("embeddings", b1), ("offload_kqv", b1), ("flash_attn", b1), ("no_perf", b1), ("abort_cb", p), ("abort_data", p)]
class Batch(C.Structure): _fields_ = [("n_tokens", i32), ("token", C.POINTER(i32)), ("embd", C.POINTER(f32)), ("pos", C.POINTER(i32)), ("n_seq_id", C.POINTER(i32)), ("seq_id", C.POINTER(C.POINTER(i32))), ("logits", C.POINTER(C.c_int8))]


for n, r, a in (("llama_model_default_params", MP, []), ("llama_context_default_params", CP, []), ("llama_model_load_from_file", p, [C.c_char_p, MP]), ("llama_init_from_model", p, [p, CP]), ("llama_decode", i32, [p, Batch]), ("llama_get_logits_ith", C.POINTER(f32), [p, i32]), ("llama_kv_cache_seq_cp", None, [p, i32, i32, i32, i32]), ("llama_kv_cache_seq_rm", b1, [p, i32, i32, i32]), ("llama_kv_cache_clear", None, [p]), ("llama_state_get_size", C.c_size_t, [p]), ("llama_model_size", C.c_uint64, [p]), ("llama_free", None, [p]), ("llama_model_free", None, [p])):
    g = getattr(L, n); g.restype, g.argtypes = r, a
LOG = C.CFUNCTYPE(None, i32, C.c_char_p, p); LINES = []; _log = LOG(lambda lv, t, d: LINES.append(t.decode("utf-8", "replace"))); L.llama_log_set.argtypes = [LOG, p]; L.llama_log_set(_log, None); L.llama_backend_init()


def _check():
    m, c = L.llama_model_default_params(), L.llama_context_default_params()
    assert m.use_mmap and not m.vocab_only and not m.use_mlock and not m.kv_overrides, "モデルの設定の形が合わない"
    assert (c.n_ctx, c.n_batch, c.n_ubatch, c.n_seq_max, c.type_k, c.type_v, c.yarn_ext, c.yarn_fast, c.yarn_slow, c.offload_kqv, c.logits_all, c.flash_attn) == (512, 2048, 512, 1, 1, 1, -1.0, 32.0, 1.0, True, False, False), "文脈の設定の形が合わない"


_check()


class Cache:
    """候補ごとの続きの記憶。候補の入れ替えは、記憶の写しではなく、番号の付け替えだけで済む。"""
    def __init__(s, lm): s.lm, s.seqs, s.n = lm, [0], 0
    def batch_select_indices(s, idx):
        new = [q for q in range(s.lm.n_seq) if q not in s.seqs][: len(idx)]; assert len(new) == len(idx)
        for q, par in zip(new, idx.tolist()): L.llama_kv_cache_seq_cp(s.lm.ctx, s.seqs[par], q, -1, -1)
        for q in s.seqs: L.llama_kv_cache_seq_rm(s.lm.ctx, q, -1, -1)
        s.seqs = new


class LlamaLM:
    """model.lm の代わり。n_ctx は、記憶の数（候補ごとに枝分かれした所は、別に数える）。"""
    def __init__(s, path, n_ctx=1024, n_seq=64, gpu=0, threads=4, kv8=False, ubatch=512):
        mp = L.llama_model_default_params(); mp.n_gpu_layers = gpu; s._none = (p * 1)(None); mp.devices = mp.devices if gpu else C.cast(s._none, p); s.model = L.llama_model_load_from_file(str(path).encode(), mp); assert s.model, "".join(LINES[-5:])
        c = L.llama_context_default_params(); c.n_ctx, c.n_batch, c.n_ubatch, c.n_seq_max, c.n_threads, c.n_threads_batch = n_ctx, 512, ubatch, n_seq, threads, threads
        if kv8: c.type_k = c.type_v = 8; c.flash_attn = True
        s.ctx = L.llama_init_from_model(s.model, c); assert s.ctx, "".join(LINES[-5:]); s.n_seq, s.V, s.used, s.peak = n_seq, 6000, 0, 0

    def _decode(s, n, seqs, pos, logits, token=None, embd=None):
        T = (i32 * n)(*token) if token is not None else None; E = embd.ctypes.data_as(C.POINTER(f32)) if embd is not None else None
        ids = [(i32 * 1)(q) for q in seqs]; S = (C.POINTER(i32) * n)(*[C.cast(x, C.POINTER(i32)) for x in ids]); b = Batch(n, T, E, (i32 * n)(*pos), (i32 * n)(*[1] * n), S, (C.c_int8 * n)(*logits)); r = L.llama_decode(s.ctx, b); s.used += n; s.peak = max(s.peak, s.used)
        if r: raise RuntimeError(f"llama_decode {r}（記憶が足りない）")

    def _logits(s, i): return np.ctypeslib.as_array(L.llama_get_logits_ith(s.ctx, i), (s.V,)).copy()

    def __call__(s, inputs_embeds=None, input_ids=None, past_key_values=None, use_cache=True):
        if inputs_embeds is not None:
            e = np.ascontiguousarray(inputs_embeds[0].detach().cpu().float().numpy()); n = len(e); L.llama_kv_cache_clear(s.ctx); s.used = 0; c = Cache(s); s._decode(n, [0] * n, range(n), [0] * (n - 1) + [1], embd=e); c.n = n; out = [s._logits(n - 1)]
        else:
            c = past_key_values; t = input_ids[:, 0].tolist(); s._decode(len(t), c.seqs, [c.n] * len(t), [1] * len(t), token=t); c.n += 1; out = [s._logits(i) for i in range(len(t))]
        return SimpleNamespace(logits=torch.from_numpy(np.stack(out))[:, None], past_key_values=c)

    def close(s): L.llama_free(s.ctx); L.llama_model_free(s.model)
