"""重なりだけが違う候補を対にして学習する。評価するキーの列を一組ずつ学習から除く。"""
from collections import Counter
import json
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from rank import dwell_features, examples, out, rank_features, runs


def local_examples(strokes,items):
    # 正解を知らずに、1位と同じキーの並びを持つ候補だけを対象にする。
    if len(strokes)!=1 or strokes[0] is None or len(items)<2 or len(items[0]["kana"])>8:
        return None
    keys,_=runs(items[0]["kana"])
    similar=[(i,n) for i,c in enumerate(items) for path,n in [runs(c["kana"])] if path==keys]
    if len(similar)<2:return None
    data=dwell_features(strokes[0],keys)
    if data is None:return None
    f,d=data
    if max(d)>.8:return None
    # 時間と回数を分離する。1位と重なりの位置が同じ表記を時間だけで並べ替えない。
    def phi(i,n):
        return np.r_[rank_features(items[i]),n.sum(),n@f]
    return keys,[(i,n,phi(i,n)) for i,n in similar]


def fit(data,heldout):
    X=[];y=[]
    for group,obs,items,goal in data:
        if group in heldout or obs is None:continue
        keys,candidates=obs
        if keys in heldout or group!=keys:continue
        for i,ni,u in candidates:
            if items[i]["kana"]!=goal:continue
            for j,nj,v in candidates:
                if i==j or np.sum(ni!=nj)!=1:continue
                X.extend([u-v,v-u]);y.extend([1,0])
    # 反転した対も入れ、切片なし。対を逆にしたときに必ず符号が反転する。
    scale=np.maximum(np.std(X,axis=0),.1)
    model=LogisticRegression(fit_intercept=False,C=.25,max_iter=500)
    model.fit(X/scale,y)
    return model.coef_[0]/scale


def apply(obs,weights,threshold,items,local):
    if obs is None:return 0
    _,candidates=obs
    _,n0,base=candidates[0]
    best=threshold
    idx=0
    for i,n,v in candidates[1:]:
        if np.sum(n!=n0)!=1:continue
        margin=(v-base)@weights
        if local:
            # 現行1位のリードが3点以上なら動かさない。差が小さいほど対照学習の点を多く使う。
            gap=items[0]["total"]-items[i]["total"]
            margin=.5*max(0,1-gap/3)*margin-gap
        if margin>best:best,idx=margin,i
    return idx


def main():
    pairs=examples("pairs")
    data=[(runs(g)[0],local_examples(s,c),c,g) for s,c,g in pairs]
    groups={row[0] for row in data}
    assert len(groups)==19
    models={k:fit(data,{k}) for k in groups}
    full=fit(data,set())
    results={}
    # 独立データでは全学習版と、同じキー列の語を除外する版を使い分ける。
    for name in ("pairs","short_all","golden_real","additional"):
        cases=examples(name)
        rows=[]
        for s,c,g in cases:
            obs=local_examples(s,c)
            if name=="pairs":
                # 評価例を学習データから分けるときだけ正解のグループを参照する。
                weights=models[runs(g)[0]]
            else:
                weights=models.get(obs[0],full) if obs else full
            rows.append((c,g,obs,weights))
        for label,threshold in (("contrast",0.),("guard",logit(.8)),("local",0.)):
            tally=Counter(n=len(rows))
            for c,g,obs,w in rows:
                i=apply(obs,w,threshold,c,label=="local")
                base=c[0]["kana"]==g
                correct=c[i]["kana"]==g
                tally.update({"initial":int(base),"correct":int(correct),"changed":int(i!=0),
                              "gained":int(correct and not base),"lost":int(base and not correct)})
            print(name,label,dict(tally))
            results[f"{name}_{label}"]=dict(tally)
    (out/"contrast.json").write_text(json.dumps(results,indent=2))
    # 全件学習版は将来の新規入力用。117本の評価には使わない。
    (out/"contrast_weights.json").write_text(json.dumps(full.tolist()))


if __name__=="__main__":main()
