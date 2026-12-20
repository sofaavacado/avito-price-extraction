"""Train and lock the pipeline using train only; val labels read by evaluate_v3.py."""
import argparse, csv, hashlib, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from context import extra, group_feats

SEED=2027
VERTICALS=['Goods','Transport','Realty','Services']
# Fixed experiment design, set before evaluating val:
BLENDS=(0.,.25,.5,.75,1.) # listwise probability weight
THRESHOLDS=np.arange(.05,.96,.025)
def group_ids(rows):
    g=rows.di.to_numpy()
    start=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    length=np.diff(np.r_[start,len(g)])
    return start,length
def listwise_fit(X,rows,y):
    # Explicit NONE logit 0; exact duplicate text is a single choice (mean of exp).
    X=X.astype(np.float64,copy=False)
    start,lens=group_ids(rows)
    dup=rows.groupby(['di','raw'],sort=False).raw.transform('size').to_numpy()
    adj=np.log(dup)
    n=len(start)
    positive=np.add.reduceat(y,start)>0
    reg=.35 # fixed L2 penalty in summed per-dialogue objective
    def objective(w):
        logits=X@w-adj
        mx=np.maximum(0,np.maximum.reduceat(logits,start))
        ex=np.exp(logits-np.repeat(mx,lens))
        ne=np.exp(-mx)
        D=np.add.reduceat(ex,start)+ne
        Y=np.where(positive,np.add.reduceat(ex*y,start),ne)
        Y=np.maximum(Y,1e-250)
        loss=np.log(D).sum()-np.log(Y).sum()+.5*reg*np.dot(w,w)
        grad=ex/np.repeat(D,lens)-ex*y/np.repeat(Y,lens)
        return loss/n,(X.T@grad+reg*w)/n
    result=minimize(objective,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':65,'ftol':1e-6,'maxcor':6})
    return result.x

def listwise_predict(X,rows,w):
    start,lens=group_ids(rows)
    dup=rows.groupby(['di','raw'],sort=False).raw.transform('size').to_numpy()
    v=X@w-np.log(dup)
    mx=np.maximum(0,np.maximum.reduceat(v,start))
    ex=np.exp(v-np.repeat(mx,lens)); den=np.add.reduceat(ex,start)+np.exp(-mx)
    p=ex/np.repeat(den,lens)
    # Collapse duplicate exact strings: probabilities refer to distinct answer strings.
    z=rows[['di','raw']].copy();z['p']=p
    return z.groupby(['di','raw'],sort=False).p.transform('sum').to_numpy()

def best(rows,p,n):
    idx=rows.assign(p=p).groupby('di',sort=False).p.idxmax().to_numpy()
    raw=np.full(n,'NONE',dtype=object);q=np.full(n,-1.)
    di=rows.di.iloc[idx].to_numpy();raw[di]=rows.raw.iloc[idx];q[di]=p[idx]
    return raw,q

def score(d,p):
    return {v:float(2*np.sum((d.target.to_numpy()==p)&(p!='NONE')&(d.vertical.to_numpy()==v))/max(1,np.sum((d.target!='NONE')&(d.vertical==v))+np.sum((p!='NONE')&(d.vertical.to_numpy()==v)))) for v in VERTICALS}

def tune(d,r,q):
    ts={}
    for v in VERTICALS:
        m=d.vertical.to_numpy()==v;t=d.target.to_numpy()[m];qq=q[m];rr=r[m];T=np.sum(t!='NONE')
        pred=qq[None,:]>=THRESHOLDS[:,None]
        f=2*np.sum(pred&(rr==t)[None,:]&(t!='NONE')[None,:],axis=1)/np.maximum(1,T+np.sum(pred,axis=1))
        ts[v]=float(np.median(THRESHOLDS[np.isclose(f,f.max())]))
    return ts

def labels(d,r,q,ts):return np.where(q>=d.vertical.map(ts).to_numpy(),r,'NONE')

def main():
    a=argparse.ArgumentParser();a.add_argument('--data',default='data');a.add_argument('--cache',default='features.pkl');a.add_argument('--output-dir',default='v3_results');args=a.parse_args()
    result=Path(args.output_dir);result.mkdir(parents=True,exist_ok=True)
    data=Path(args.data)
    train=pd.read_csv(data/'train.csv',dtype=str,keep_default_na=False)
    # Validation target column explicitly excluded during model fitting and prediction.
    val=pd.read_csv(data/'val.csv',usecols=['chat_id','vertical','payload'],dtype=str,keep_default_na=False)
    test=pd.read_csv(data/'test.csv',usecols=['chat_id','vertical','payload'],dtype=str,keep_default_na=False)
    with open(args.cache,'rb') as f:raw=pickle.load(f)
    # Drop cached validation/test labels immediately; all non-train data is unlabeled.
    raw=[raw[0],(raw[1][0],raw[1][1],raw[1][2],None),(raw[2][0],raw[2][1],raw[2][2],None)]
    strata=train.vertical+'_'+(train.target!='NONE').astype(str)
    fit_idx,cal_idx=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(train,strata,groups=train.chat_id))
    assert not set(train.chat_id.iloc[fit_idx]) & set(train.chat_id.iloc[cal_idx])
    def subset(idx):
        idx=np.sort(idx)
        di=raw[0][0].di.to_numpy();ix=np.flatnonzero(np.isin(di,idx))
        r=raw[0][0].iloc[ix].copy().reset_index(drop=True)
        r.di=np.searchsorted(idx,r.di.to_numpy())
        return train.iloc[idx].reset_index(drop=True),(r,raw[0][1][ix],[raw[0][2][i] for i in ix],raw[0][3][ix])
    fit,cf=subset(fit_idx);cal,cc=subset(cal_idx)
    d=[fit,cal,val,test];cd=[cf,cc,raw[1],raw[2]]
    ext=[extra(q,c) for q,c in zip(d,cd)]
    print('fit dialogues',len(fit),'calibration dialogues',len(cal),flush=True)
    mat=[[] for _ in d]
    # Two distinct lexical views: marked local context and character boundary context.
    corpora=[[[' '.join([t[0],t[3]]) for t in c[2]] for c in cd],
             [[t[1] for t in c[2]] for c in cd],
             [x[1] for x in ext]]
    specs=[dict(ngram_range=(1,2),min_df=3,max_features=60000),
           dict(analyzer='char',ngram_range=(3,5),min_df=4,max_features=80000),
           dict(ngram_range=(1,2),min_df=3,max_features=60000)]
    for corp,spec in zip(corpora,specs):
        v=TfidfVectorizer(**spec,sublinear_tf=True,dtype=np.float32)
        mat[0].append(v.fit_transform(corp[0]))
        for i in range(1,4):mat[i].append(v.transform(corp[i]))
    scaler=StandardScaler().fit(ext[0][0])
    union=[]
    for i in range(4):
        num=np.clip(scaler.transform(ext[i][0]),-8,8)*.13
        union.append(sparse.hstack([*mat[i],sparse.csr_matrix(num),sparse.csr_matrix(np.ones((len(num),1),np.float32))],format='csr'))
    print('vectorization complete',flush=True)
    tr=cf[0];y=cf[3]
    oof=np.zeros((len(tr),4));pred=[np.zeros((len(c[0]),4)) for c in cd[1:]]
    st=fit.vertical+'_'+(fit.target!='NONE').astype(str)
    for k,(fi,ho) in enumerate(StratifiedGroupKFold(4,shuffle=True,random_state=SEED).split(fit,st,groups=fit.chat_id)):
        ix=np.flatnonzero(tr.di.isin(fi));hx=np.flatnonzero(tr.di.isin(ho))
        for j in range(3):
            model=LogisticRegression(C=4,solver='liblinear',max_iter=100,random_state=SEED)
            model.fit(mat[0][j][ix],y[ix])
            oof[hx,j]=model.predict_proba(mat[0][j][hx])[:,1]
            for a in range(3):pred[a][:,j]+=model.predict_proba(mat[a+1][j])[:,1]/4
        w=listwise_fit(union[0][ix],tr.iloc[ix].reset_index(drop=True),y[ix])
        oof[hx,3]=listwise_predict(union[0][hx],tr.iloc[hx].reset_index(drop=True),w)
        for a in range(3):pred[a][:,3]+=listwise_predict(union[a+1],cd[a+1][0],w)/4
        print('OOF fold',k+1,flush=True)
    Z=[]
    for j,p in enumerate([oof,*pred]):
        Z.append(np.hstack([ext[j][0],*[group_feats(cd[j][0],p[:,k]) for k in range(4)]]))
    tree=[np.zeros(len(c[0])) for c in cd[1:]]
    # Balance vertical contribution at training time (not using val prevalence).
    counts=fit.vertical.value_counts()
    weight=fit.vertical.iloc[tr.di].map(len(fit)/(4*counts)).to_numpy()
    for leaves in [15,31,63]:
        model=HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=leaves,learning_rate=.06,l2_regularization=4,min_samples_leaf=20,early_stopping=False,random_state=SEED)
        model.fit(Z[0],y,sample_weight=weight)
        for a in range(3):tree[a]+=model.predict_proba(Z[a+1])[:,1]/3
        print('boosting',leaves,flush=True)
    # Only internal train-calibration labels used for model selection and thresholding.
    trials=[]
    for w in BLENDS:
        r,q=best(cc[0],(1-w)*tree[0]+w*pred[0][:,3],len(cal))
        ts=tune(cal,r,q);f=score(cal,labels(cal,r,q,ts));m=float(np.mean(list(f.values())))
        trials.append(dict(weight=w,thresholds=ts,f1=f,macro=m))
    chosen=max(trials,key=lambda t:(t['macro'],-t['weight']))
    manifest={'seed':SEED,'fit_dialogues':len(fit),'calibration_dialogues':len(cal),'trials':trials,'chosen':chosen,
      'fit_chat_ids_sha256':hashlib.sha256('\n'.join(fit.chat_id).encode()).hexdigest(),
      'calibration_chat_ids_sha256':hashlib.sha256('\n'.join(cal.chat_id).encode()).hexdigest(),
      'note':'Configuration chosen exclusively on held-out train calibration. No val or test labels consumed. No refit on val.'}
    w=chosen['weight'];ts=chosen['thresholds']
    for i,name in enumerate(['val','test'],start=1):
        r,q=best(cd[i+1][0],(1-w)*tree[i]+w*pred[i][:,3],len(d[i+1]))
        out=labels(d[i+1],r,q,ts)
        for row,text in zip(d[i+1].itertuples(),out):
            assert text=='NONE' or any(text in m['text'] and not m['side'] for m in json.loads(row.payload))
        path=result/('validation_predictions_v3.csv' if name=='val' else 'answer_v3.csv')
        pd.DataFrame({'chat_id':d[i+1].chat_id,'target_price':out}).to_csv(path,index=False,quoting=csv.QUOTE_MINIMAL)
        manifest[name+'_prediction_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (result/'locked_config.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('LOCKED',json.dumps(chosen),flush=True)

if __name__=='__main__':main()
