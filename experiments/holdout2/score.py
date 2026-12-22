import sys; sys.path.insert(0,'.')
import copy,json,numpy as np
from autolabel.task import load_task
from autolabel.post import postprocess_image
from autolabel.score import load_gt,evaluate
O='runs/holdout2'; cfg=load_task('tasks/retail_shelf.yaml'); g=load_gt('data/holdout2/gt.json'); names=sorted(i['file_name'] for i in g['images'])
new=copy.deepcopy(cfg); nopf=copy.deepcopy(cfg); nopf['modules']['find']=['sam3']; old=copy.deepcopy(nopf); old['classes']['product']['prompts']['box']=.4
P={}
for k,c in(('old',old),('no_pf',nopf),('current',new)):
    d={n:postprocess_image(c,O,n) for n in names}
    m=evaluate(c,d,g,set(names),with_ap=False)['classes']['product']; print(k,{x:m[x] for x in('n_gt','n_pred','recall','precision','count_err','dup_rate','frag_merge_rate')})
    r=[]
    for n in names:
        q=evaluate(c,{n:d[n]},g,{n},with_ap=False)['classes']['product']; r.append((round(q['recall']*q['n_gt']),q['n_gt'],q['n_pred'],round(q['precision']*q['n_pred'])))
    P[k]=np.array(r,float)
rng=np.random.default_rng(0); I=rng.integers(0,len(names),(4000,len(names)))
def rp(a): s=a[I].sum(1); return s[:,0]/s[:,1],s[:,3]/s[:,2]
for k in P: print(k,'95% recall/precision',[np.percentile(x,[2.5,97.5]).round(3).tolist() for x in rp(P[k])])
for b in('old','no_pf'): print('current -',b,[np.percentile(x-y,[2.5,50,97.5]).round(3).tolist() for x,y in zip(rp(P['current']),rp(P[b]))])
c=P['current']; o=np.argsort(c[:,0]/c[:,1])
print('worst recall',[(names[i],*c[i].astype(int)) for i in o[:8]]); w=np.argsort(c[:,3]/np.maximum(1,c[:,2])); print('worst precision',[(names[i],*c[i].astype(int)) for i in w[:8]])
print('images >= .85/.80:',int(((c[:,0]/c[:,1]>=.85)&(c[:,3]/c[:,2]>=.8)).sum()),'median recall/precision',np.median(c[:,0]/c[:,1]).round(3),np.median(c[:,3]/c[:,2]).round(3))
json.dump({k:v.tolist() for k,v in P.items()},open(O+'/per_image.json','w'))
