"""データ名も正解も参照せず、入力本数・1位の読みの長さ・複数方式の一致だけで選ぶ。"""
import json
import numpy as np
from contrast import local_examples, apply, fit
from rank import examples, rank_features, fit_rank, fit_dwell, changes, runs, edits, out


def choose(strokes,candidates,long,dwell,contrast):
    base=np.array([c["total"] for c in candidates])
    if len(strokes)>1 or len(candidates[0]["kana"])>12:
        learned=np.array([rank_features(c)@long for c in candidates])
        return int(np.argmax(base+learned))
    if not strokes or strokes[0] is None: return 0
    d,l,_=changes(dwell,strokes,candidates)
    proposed=int(np.argmax(base+d+l))
    if proposed:
        match=apply(local_examples(strokes,candidates),contrast,0.,candidates,True)
        if proposed==match:return proposed
    return 0


def main():
    long=fit_rank(examples("dev"))
    dwell=fit_dwell()
    pairs=examples("pairs")
    train=[(runs(g)[0],local_examples(s,c),c,g) for s,c,g in pairs]
    models={group:fit(train,{group}) for group in sorted({r[0] for r in train})}
    model=fit(train,set())
    result={}
    for group in ("pairs","short_all","golden_real","additional","sel_syn400"):
        data=examples(group)
        before=after=gain=loss=old_errors=new_errors=flips=0
        for strokes,items,goal in data:
            # 117件ではその組を除外した重みで評価する。その他は1位のキー列が既知なら該当組を除く。
            heldout=runs(goal if group=="pairs" else items[0]["kana"])[0]
            w=models.get(heldout,model)
            index=choose(strokes,items,long,dwell,w)
            old,new=items[0]["kana"],items[index]["kana"]
            before+=old==goal
            after+=new==goal
            flips+=old!=new
            gain+=old!=goal and new==goal
            loss+=old==goal and new!=goal
            old_errors+=edits(old,goal)
            new_errors+=edits(new,goal)
        result[group]=dict(n=len(data),before=before,after=after,changed=flips,gain=gain,loss=loss,
                           old_errors=old_errors,new_errors=new_errors,characters=sum(len(g) for _,_,g in data))
        print(group,result[group])
    (out/"selective.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":main()
