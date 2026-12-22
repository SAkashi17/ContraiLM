"""Xの候補を固定し、滞在時間、辞書、追加学習した順位モデルの寄与を分離する。"""
import itertools
import json
from pathlib import Path
import sys
from functools import lru_cache

import jaconv
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

phone = Path(__file__).resolve().parents[1]
work = phone/"work"
out = work/"adaptive"
nazori = phone.parents[1]/"nazori"
sys.path.insert(0,str(nazori/"common"))
from kana_romaji import kana_to_romaji
from keyboard import key_positions

pos = key_positions()
def read(p):
    return json.loads(p.read_text())

@lru_cache(maxsize=4096)
def runs(kana):
    spelling = kana_to_romaji(kana, "hepburn")
    parts = [(key,len(list(items))) for key,items in itertools.groupby(spelling)]
    return "".join(k for k,n in parts), np.array([n>1 for k,n in parts],dtype=int)


def dwell_features(stroke,keys):
    """通過順に各キーへ対応。半径0.6キーの円の中にいた時間とほかのキーの中央値を比べる。"""
    pts=np.array(stroke,dtype=float)
    if len(keys)<2 or len(pts)<len(keys) or not all(k in pos for k in keys):
        return None
    t=pts[:,2]
    if t[-1]<=t[0] or np.any(np.diff(t)<0):
        return None
    dist=np.linalg.norm(np.array([pos[k] for k in keys])[:,None,:]-pts[:,:2],axis=2)
    cost=dist**2
    for i in range(1,len(keys)):
        cost[i,1:]+=np.minimum.accumulate(cost[i-1,:-1])
        cost[i,0]=np.inf
    stop=len(t)
    idx=[]
    for row in cost[::-1]:
        stop=int(row[:stop].argmin())
        idx.append(stop)
    idx=idx[::-1]
    d=dist[np.arange(len(keys)),idx]
    # 距離の中点で担当区間を切る。キーの中央に留まった時間にも対応する。
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts[:,:2],axis=0),axis=1))]
    mid=np.searchsorted(s,(s[idx[1:]]+s[idx[:-1]])/2)
    cuts=np.r_[0,mid,len(t)-1]
    dt=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        inside=(dist[i,a:b]+dist[i,a+1:b+1])*.5<.6
        dt.append(np.diff(t[a:b+1])[inside].sum())
    dt=np.array(dt)
    ref=np.array([np.median(np.delete(dt,i)) for i in range(len(dt))])
    ratio=np.log((dt+.02)/(ref+.02))
    speed=(t[-1]-t[0])/len(keys)
    features=np.column_stack((np.log(dt+.02),ratio,np.log((dt+.02)/(speed+.02)),
                             [float(i in (0,len(keys)-1)) for i in range(len(keys))]))
    return features,d


def fit_dwell():
    records=[r for r in map(json.loads,(nazori/"webapp/data/traces/P01.jsonl").read_text().splitlines())
             if r["phase"]=="trial" and r["status"]=="accepted" and r.get("task")!="sentences" and r.get("set")!="pair"]
    assert len(records)==100
    heldout={runs(r["reading"])[0] for r in read(work/"pairs.json")}
    X=[]; y=[]
    for r in records:
        keys,target=runs(r["reading"])
        assert keys not in heldout
        data=dwell_features(r["points"],keys)
        if data is None: continue
        features,dist=data
        for j,c in enumerate(keys):
            # 語末の「ん」の綴り方は揺れる。促音と母音を対象にする。
            if c in "aeiouktspgbdzjfhmc" and dist[j] <= .8:
                X.append(features[j])
                y.append(target[j])
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.25,class_weight="balanced",max_iter=500))
    model.fit(X,y)
    print("時間モデル 学習キー数・重なり数", len(X),sum(y))
    return model


def examples(group):
    inputs=read(work/(group+".json"))
    rows=read(out/(group+".json"))
    assert len(inputs)==len(rows)
    saved={"golden_real":"cur_golden_real","short_all":"cur_short_all","pairs":"ambiguity/pairs_full"}.get(group)
    ref=read(work/(saved+".json")) if saved else None
    data=[]
    for index,(g,row) in enumerate(zip(inputs,rows)):
        assert row["id"]==g.get("id",str(index))
        raw=row["items"]
        assert all(raw[i]["total"]>=raw[i+1]["total"] for i in range(len(raw)-1))
        if ref is not None:
            assert ref[index]["id"]==row["id"]
            assert [c["kana"] for c in raw]==[p[0] for p in ref[index]["cands"]]
        # 読みの重複は、同じ読みで最も高得点の表記だけ残す。
        unique={}
        for c in raw: unique.setdefault(c["kana"],c)
        items=list(unique.values())
        assert items[0]["kana"]==raw[0]["kana"]
        data.append((g.get("strokes",[None]*len(g.get("feats",[]))),items,jaconv.hira2kata(g["reading"])))
    return data


def changes(model,strokes,items):
    """1位とキーの順序が一致し、重なりだけ違う候補に限定。辞書の加点と未知語の減点を共に緩める。"""
    zeros=np.zeros(len(items))
    first=items[0]
    if len(strokes)!=1 or strokes[0] is None or len(first["kana"])>8 or len(items)<2:
        return zeros,zeros,zeros
    keys,ref=runs(first["kana"])
    same=[runs(c["kana"]) for c in items]
    if not any(k==keys and np.any(n!=ref) for k,n in same):
        return zeros,zeros,zeros
    location=dwell_features(strokes[0],keys)
    if location is None: return zeros,zeros,zeros
    feats,dist=location
    logits=np.clip(model.decision_function(feats),-3.,3.)
    delta,lex,fixed=zeros.copy(),zeros.copy(),zeros.copy()
    for i,(c,(k,n)) in enumerate(zip(items,same)):
        if not i or k!=keys:continue
        diff=np.flatnonzero(n!=ref)
        if len(diff)!=1:continue
        j=int(diff[0])
        if keys[j] not in "aeiouktspgbdzjfhmc" or dist[j]>.8:continue
        evidence=float(logits[j]*(n[j]-ref[j]))
        confidence=min(1.,abs(evidence)/2)*np.clip((.8-dist[j])/.4,0,1)
        fixed[i]=evidence
        delta[i]=confidence*evidence
        lex[i]=-.8*confidence*(c["dict"]-first["dict"])
    return delta,lex,fixed


def rank_features(c):
    # 同じ入力の2候補の差を学習する。正解や候補順位を特徴に入れない。
    n=len(c["kana"])
    return np.array([c["total"]-c["dict"]-.25*c["ctc"],c["ctc"],c["dict"],
                     n, int(c["fromSearch"])],dtype=float)


def fit_rank(data):
    X=[]; y=[]; weights=[]
    for _,items,goal in data:
        right=next((c for c in items if c["kana"]==goal),None)
        if right is None or len(items)<2:continue
        for c in items:
            if c is right:continue
            pair=rank_features(right)-rank_features(c)
            X.extend([pair,-pair])
            y.extend([1,0])
            weights.extend([1/(len(items)-1)]*2)
    clf=LogisticRegression(C=.5,fit_intercept=False,max_iter=1000)
    clf.fit(X,y,sample_weight=weights)
    w=clf.coef_[0]
    print("順位学習 正負ペア",len(y)//2, "係数", np.round(w,4))
    return w/max(.1,w[0])


def edits(a,b):
    prev=list(range(len(b)+1))
    for i,ch in enumerate(a,1):
        row=[i]
        for j,c in enumerate(b,1):
            row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(c!=ch)))
        prev=row
    return prev[-1]


def ablations(data,dwell,weights):
    counts={}
    for strokes,items,goal in data:
        base=np.array([c["total"] for c in items])
        d,l,fixed=changes(dwell,strokes,items)
        learned=np.array([rank_features(c)@weights for c in items])
        # Xと学習した点の差を等分し、再学習で元の点を消さない。
        blend=.5*(learned+base)
        for mode,s in dict(X=base,fixed=base+fixed,dwell=base+d,lex=base+l,
                           adaptive=base+d+l,rank=blend,combined=blend+d+l).items():
            pred=items[int(np.argmax(s))]["kana"]
            counts.setdefault(mode,[]).append((pred==goal,pred!=items[0]["kana"],edits(pred,goal)))
    table={}
    for name,values in counts.items():
        g=sum(ok and not old for (ok,_,_),(old,_,_) in zip(values,counts["X"]))
        b=sum(old and not ok for (ok,_,_),(old,_,_) in zip(values,counts["X"]))
        table[name]=dict(n=len(data),characters=sum(len(g) for _,_,g in data),edits=sum(r[2] for r in values),hits=sum(r[0] for r in values),changed=sum(r[1] for r in values),
                         gain=g,loss=b,p=binomtest(g,g+b).pvalue if g+b else 1.)
        print(name,table[name]["hits"],"変化",table[name]["changed"],"改善",g,"悪化",b)
    return table


def main():
    dwell=fit_dwell()
    short=fit_rank(examples("shortdev"))
    long=fit_rank(examples("dev"))
    scale,clf=dwell.steps[0][1],dwell.steps[1][1]
    parameters=dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),w=clf.coef_[0].tolist(),
                    bias=float(clf.intercept_[0]),short=short.tolist(),long=long.tolist())
    (out/"weights.json").write_text(json.dumps(parameters,indent=2))
    scores={}
    for group in ("pairs","short_all","golden_real","additional","sel_syn400"):
        data=examples(group)
        print(group,len(data))
        scores[group]=ablations(data,dwell,long if group in ("golden_real","sel_syn400") else short)
    (out/"scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False))


if __name__=="__main__":main()
