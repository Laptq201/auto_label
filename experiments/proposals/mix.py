"""Add proposals to the final SAM3 result and measure recall / precision by box. Run from the repo root."""
import sys,json,random; sys.path[:0]=['.','experiments/proposals']
import numpy as np,cv2
from score import iou,nms
from autolabel.task import load_task
from autolabel.post import postprocess_image
from autolabel.predict import raw_path,read_gz
from autolabel.score import load_gt,match_image
g=load_gt('data/verify30/gt.json'); cfg=load_task('tasks/retail_shelf.yaml')
G={};F={};R={};sp={}
for i in g['images']:
    n=i['file_name']; sp[n]=i['split']
    G[n]=np.array([[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in g['annotations'] if a['image_id']==i['id']],float)
    F[n]=np.array([s['bbox'] for s in postprocess_image(cfg,'runs/verify1',n)['segments']],float)
    R[n]=np.array([s['bbox'] for p in('product','box') for s in read_gz(raw_path('runs/verify1',p,n))['segments'] if s['score']>=.1],float)
def tp(P,gt):   # greedy one-to-one, best IoU first
    M=iou(P,gt); c=0; ua=np.zeros(len(P),bool); ub=np.zeros(len(gt),bool)
    for k in np.argsort(-M,axis=None):
        a,b=divmod(int(k),M.shape[1])
        if M[a,b]<.5: break
        if ua[a] or ub[b]: continue
        c+=1; ua[a]=ub[b]=True
    return c
def ios(a,b):
    lt,rb=np.maximum(a[:,None,:2],b[None,:,:2]),np.minimum(a[:,None,2:],b[None,:,2:]); i=np.clip(rb-lt,0,None).prod(2); ar=lambda x:(x[:,2:]-x[:,:2]).prod(1)
    return i/np.minimum(ar(a)[:,None],ar(b)[None])
B={}
for nme,f in(('PF-RPN','pfrpn'),('WeDetect-B','wedetect_base'),('WeDetect-L','wedetect_large')):
    P=json.load(open(f'runs/proposals/out/{f}.json')); B[nme]={n:nms(np.array(P[n]['tiles']),.7,900) for n in G}
def pr(P,names):
    t=sum(tp(P[n],G[n]) for n in names); return round(t/sum(len(G[n]) for n in names),3),round(t/sum(len(P[n]) for n in names),3),sum(len(P[n]) for n in names)
def add(base,b):
    k=list(base)
    for x in b[:,:4]:
        if not len(k) or ios(x[None],np.array(k)).max()<=.6: k.append(x)
    return np.array(k).reshape(-1,4)
for bx in(.4,.6,2):
    cfg['classes']['product']['prompts']['box']=min(bx,1.0)
    F={n:np.array([s['bbox'] for s in postprocess_image(cfg,'runs/verify1',n)['segments']],float) for n in G}
    for m,ts in(('PF-RPN',(9,1.,.95,.9,.87,.85,.8)),('WeDetect-B',(.06,.03,.02)),('WeDetect-L',(.12,.05))):
        for t in ts:
            U={n:add(F[n],B[m][n][B[m][n][:,4]>=t]) for n in G}
            print('box thr',bx,m,t,*[(s,)+pr(U,[n for n in G if sp[n]==s]) for s in('dev','test')],'F1',*[round(2*a*b/(a+b),3) for a,b,_ in [pr(U,[n for n in G if sp[n]==s]) for s in('dev','test')]])
            if bx==.6 and m=='PF-RPN' and t==.9:
                d=sorted(((tp(U[n],G[n])-tp(F[n],G[n]),len(U[n])-len(F[n]),n,len(G[n])) for n in G),reverse=True); print(d[:6],'total gain',sum(x[0] for x in d))
