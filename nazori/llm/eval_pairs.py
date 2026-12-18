"""「きて／きって」のような、重なりだけが違う組の区別（P01 の単語モードの線。モデルの学習には使っていない重みで測る）。
  python eval_pairs.py C1=results/doubles/dw_enc_C1.pt D1=results/doubles/dw_enc_D1.pt      # 「重み@複製の上限」も可
AUC は、重なりの多い綴りと少ない綴りの CTC の点の差で、どちらをなぞったかを分けられる度合い。差の区間は、組を単位にしたブートストラップ。"""
import sys,json,collections
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/"common")]
import numpy as np, torch, torch.nn.functional as Fn
torch.set_num_threads(3)
from kana_romaji import kana_to_romaji as kr, to_hiragana
from eval_pilot import spellings
from encoder import load_encoder
import feats
from feats import featurize, SYM2ID
from scipy.stats import binomtest
col=lambda s:"".join(c for i,c in enumerate(s) if i==0 or s[i-1]!=c)
def edit(p,g):
    D=np.zeros((len(p)+1,len(g)+1),int); D[:,0]=range(len(p)+1); D[0]=range(len(g)+1)
    for i in range(1,len(p)+1):
        for j in range(1,len(g)+1): D[i,j]=min(D[i-1,j]+1,D[i,j-1]+1,D[i-1,j-1]+(p[i-1]!=g[j-1]))
    i,j=len(p),len(g); M=[None]*len(g)
    while i or j:
        if i and j and D[i,j]==D[i-1,j-1]+(p[i-1]!=g[j-1]): i-=1;j-=1; M[j]=p[i]
        elif j and D[i,j]==D[i,j-1]+1: j-=1
        else: i-=1
    return M,int(D[-1,-1])
# (2) 単語の線の、重なりだけが違う組（文脈なし）
W=[json.loads(l) for l in open(HERE.parent/"webapp/data/traces/P01.jsonl",encoding="utf-8")]; W=[r for r in W if r["phase"]=="trial" and r["status"]=="accepted" and r.get("task")!="sentences"]
rd=sorted({to_hiragana(r["reading"]) for r in W}); by=collections.defaultdict(list)
for x in rd: by[col(kr(x,"hepburn"))].append(x)
pairs={k:v for k,v in by.items() if len(v)>1}; print("線の数",len(W),"組",len(pairs),list(pairs.values())[:12])
T=[(to_hiragana(r["reading"]),np.array(r["points"],float)) for r in W if len(by[col(kr(to_hiragana(r["reading"]),"hepburn"))])>1]; print("組に入る線",len(T))
@torch.no_grad()
def judge(p):
    p,_,cap=str(p).partition("@"); feats.MAX_EXTRA=int(cap or 4); m=load_encoder(Path(p)).eval(); out=[]
    for x,P in T:
        f=torch.as_tensor(featurize(P))[None]; lp,ol=m(f,torch.tensor([f.shape[1]]))[:2]; lp=lp[0,:int(ol[0])]
        s={}
        for y in by[col(kr(x,"hepburn"))]:
            b=-1e9
            for g in spellings(y):
                t=torch.tensor([SYM2ID[c] for c in g]); b=max(b,-float(Fn.ctc_loss(lp[:,None],t[None],torch.tensor([len(lp)]),torch.tensor([len(t)]),reduction="sum")))
            s[y]=b
        o=max((v for k,v in s.items() if k!=x)); n=lambda z:len(kr(z,"hepburn")); longer=n(x)==max(n(k) for k in s); out.append((s[x]-o,longer))
    return out
from sklearn.metrics import roc_auc_score
grp=np.array(["/".join(by[col(kr(x,"hepburn"))]) for x,_ in T]); G=sorted(set(grp)); R={}
for a in sys.argv[1:]:
    n,p=a.split("=",1); o=judge(p); v=np.array([x[0] for x in o]); l=np.array([x[1] for x in o]); R[n]=(np.where(l,v,-v),l)
    z=R[n][0]; print(f"{n}: AUC {roc_auc_score(l,z):.3f}｜そのままの判定 {np.mean(v>0):.1%}（重なる方が正解 {np.mean(v[l]>0):.0%}、ほか {np.mean(v[~l]>0):.0%}）")
def within(z,l):
    """同じ組の中だけで比べる：重なる方をなぞった線の点が、ほかの線の点より高い割合（単語ごとの偏りの影響を受けない）"""
    c=[(a>b)+.5*(a==b) for g in G for a in z[(grp==g)&l] for b in z[(grp==g)&~l]]; return np.mean(c)
for n,(z,l) in R.items():
    m=np.array([z[grp==g].mean() for g in G]); r=np.concatenate([z[grp==g]-z[grp==g].mean() for g in G]); print(f"   {n}: 同じ組の中での区別 {within(z,l):.3f}｜点のばらつき 単語ごとの平均 {m.std():.2f}、同じ組の中 {r.std():.2f}")
rng=np.random.default_rng(0); W=[np.concatenate([np.where(grp==G[k])[0] for k in rng.integers(0,len(G),len(G))]) for _ in range(3000)]
ref=sys.argv[1].split("=")[0]
for n in list(R)[1:]:
    d=[roc_auc_score(R[n][1][w],R[n][0][w])-roc_auc_score(R[ref][1][w],R[ref][0][w]) for w in W]; print(f"   {n} − {ref}: {roc_auc_score(R[n][1],R[n][0])-roc_auc_score(R[ref][1],R[ref][0]):+.3f}（95% {np.percentile(d,2.5):+.3f}〜{np.percentile(d,97.5):+.3f}）")
