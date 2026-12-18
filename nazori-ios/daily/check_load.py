import os
import sys; from pathlib import Path
sys.dont_write_bytecode=True
R=Path(os.path.expanduser("~") + "/Downloads/人工知能演習"); sys.path[:0]=[str(R/"nazori/llm"),str(R/"nazori/common")]
import itertools, torch, onestroke as os1
os1.DATA=R/"nazori-ios/daily/out"
c=os1.load_corpus("train","d50"); print("文",len(c.sents),"単語",len(c.words))
import inspect; print(inspect.signature(os1.MixedFormSamples.__init__))
kw=dict(size="small",seed=0,forms=(("merge",.6),("chunk",.2),("one",.2)))
P=inspect.signature(os1.MixedFormSamples.__init__).parameters
for k,v in (("corpus","d50"),("tag","d50"),("synth","stitcho"),("merge_p",(.1,.9)),("p_iphone",.5)):
    if k in P: kw[k]=v
d=os1.MixedFormSamples(**kw); from collections import Counter
n=Counter(); tok=os1.load_tokenizer("small") if hasattr(os1,"load_tokenizer") else None
for x in itertools.islice(iter(d),60): n[len(x[0]) if isinstance(x[0],list) else type(x[0]).__name__]+=1; last=x
print("作れた例",sum(n.values()),"線の本数",dict(n)); t=last[1]; print(tok.decode(t) if tok is not None and not isinstance(t,dict) else type(t))
