from pathlib import Path
import os, sys, itertools, time
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
LLM = str(Path(__file__).resolve().parents[3] / "nazori/llm")
sys.path.insert(0, LLM)
sys.dont_write_bytecode = True
import numpy as np
import onestroke as osk
t0 = time.time()
N = 600
def take(forms):
    ds = osk.MixedFormSamples("small", seed=1, forms=osk.parse_mix(forms, osk.FORMS), max_stroke_frames=1024, max_sent_frames=1024)
    out = []
    for feats, tgt, tag in itertools.islice(iter(ds), N):
        out.append((tag["n"], tag["sid"], tag["sp"], tag["form"], len(feats), sum(len(f) for f in feats), len(tgt), tuple(map(tuple, tag["skipped"]))))
    return out
a = take("one:0.5,lift1:0.15,lift2:0.1,chunk:0.25")
b = take("chunk:1")
print("took %.1fs" % (time.time() - t0))
da = {r[0]: r for r in a}; db = {r[0]: r for r in b}
common = sorted(set(da) & set(db))
print("examples (w=0): mixed", len(a), "chunk-only", len(b), "common n:", len(common))
same_sid = sum(da[n][1] == db[n][1] and da[n][2] == db[n][2] for n in common)
print("same (sid, spelling) at same n:", same_sid, "/", len(common))
print("same target length at same n:", sum(da[n][6] == db[n][6] for n in common), "/", len(common))
# where form == chunk or word in mixed: frames identical?
same_traj = [(da[n][3], da[n][5] == db[n][5] and da[n][4] == db[n][4]) for n in common if da[n][3] in ("chunk", "word")]
print("mixed-run items of form chunk/word: n=%d, identical n_strokes+frames to chunk-only run: %d" % (len(same_traj), sum(x[1] for x in same_traj)))
import collections
print("mixed forms:", collections.Counter(r[3] for r in a))
print("skips carried mixed:", [r[7] for r in a if r[7]], " chunk-only:", [r[7] for r in b if r[7]])
# sentence-only stats: frames & strokes per form
for nm, rows in (("mixed", a), ("chunk-only", b)):
    s = [r for r in rows if r[1] >= 0]
    print(nm, "sentences:", len(s), "mean strokes %.2f" % np.mean([r[4] for r in s]), "mean total frames %.1f" % np.mean([r[5] for r in s]), "mean target tokens %.1f" % np.mean([r[6] for r in s]))
one = [r for r in a if r[3] == "one"]
print("one: mean frames %.1f, >768: %d/%d" % (np.mean([r[5] for r in one]), sum(r[5] > 768 for r in one), len(one)))
# are train sentence ids ever colliding with test? (different corpora, by construction)
