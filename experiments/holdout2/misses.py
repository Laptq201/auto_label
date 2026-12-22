import sys; sys.path.insert(0,'.')
import json,cv2,numpy as np
from collections import Counter
from autolabel.task import load_task
from autolabel.post import postprocess_image
from autolabel.predict import read_gz,raw_path
from autolabel.pf_rpn import mask_path,box_path
from autolabel.common import rle_decode
O='runs/holdout2'; cfg=load_task('tasks/retail_shelf.yaml'); g=json.load(open('data/holdout2/gt.json'))
def iou(A,B):
    A=np.array(A,float).reshape(-1,4);B=np.array(B,float).reshape(-1,4)
    w=(np.minimum(A[:,None,2:],B[None,:,2:])-np.maximum(A[:,None,:2],B[None,:,:2])).clip(0); i=w.prod(2)
    ar=lambda z:(z[:,2:]-z[:,:2]).prod(1); return i/(ar(A)[:,None]+ar(B)[None]-i+1e-9)
from scipy.optimize import linear_sum_assignment as L
tot=Counter(); per={}
for im in g['images']:
    n=im['file_name']; G=np.array([[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in g['annotations'] if a['image_id']==im['id']])
    d=postprocess_image(cfg,O,n); M=iou(G,[s['bbox'] for s in d['segments']]); r,c=L(-M); hit={i for i,j in zip(r,c) if M[i,j]>=.5}
    D=[(s['dropped_by'] if 'dropped_by' in s else s.get('by'),s['source'],s['bbox']) for s in d['dropped']]
    raw={p:[(s['score'],s['bbox']) for s in read_gz(raw_path(O,p,n))['segments']] for p in('product','box')}
    pf=json.load(open(box_path(O,n)))['boxes']; C=Counter()
    X=iou(G,[x[2] for x in D]) if D else np.zeros((len(G),1)); R={p:iou(G,[b for _,b in raw[p]]) if raw[p] else np.zeros((len(G),1)) for p in raw}; F=iou(G,[b[:4] for b in pf])
    for i in range(len(G)):
        if i in hit: continue
        if X[i].max()>=.5: k='dropped:'+str(D[X[i].argmax()][0])
        elif max(R[p][i].max() for p in R)>=.5: k='sam3 below threshold'
        elif F[i].max()>=.5: k='pf_rpn only, below 0.9'
        else: k='no candidate'
        C[k]+=1
    tot+=C; per[n]=(len(G),dict(C),int(np.median(np.sqrt((G[:,2:]-G[:,:2]).prod(1)))),(im['width'],im['height']))
print('missed',tot)
for n in sorted(per,key=lambda n:-sum(per[n][1].values()))[:12]: print(n,per[n])
T=[]
for n in('test_1296.jpg','test_167.jpg','test_129.jpg','test_911.jpg','test_89.jpg','test_128.jpg'):
    a=cv2.imread('data/holdout2/'+n); im=next(i for i in g['images'] if i['file_name']==n); d=postprocess_image(cfg,O,n); o=a.copy()
    for s in d['segments']:
        m=rle_decode(s['rle'],*s['size']); x1,y1,x2,y2=s['bbox']; o[y1:y2,x1:x2][m]={'product':(0,200,0),'box':(255,120,0),'pf_rpn':(255,0,255)}[s['source']]
    a=cv2.addWeighted(a,.6,o,.4,0)
    for q in g['annotations']:
        if q['image_id']==im['id']: x,y,w,h=map(int,q['bbox']); cv2.rectangle(a,(x,y),(x+w,y+h),(0,255,255),3)
    s=900/a.shape[0]; a=cv2.resize(a,(int(a.shape[1]*s),900)); cv2.putText(a,n,(10,40),0,1.2,(0,0,255),3); T.append(a)
w=max(sum(t.shape[1] for t in T[i:i+3]) for i in(0,3)); rows=[cv2.copyMakeBorder(cv2.hconcat(T[i:i+3]),0,0,0,w-sum(t.shape[1] for t in T[i:i+3]),cv2.BORDER_CONSTANT) for i in(0,3)]
cv2.imwrite(O+'/worst6.jpg',cv2.vconcat(rows))
