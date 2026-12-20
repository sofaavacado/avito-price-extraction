import argparse, csv, json, re, math, os, time, collections, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')
SEED=42
NUM=r'\d+(?:(?:[.,:’\'][ \u00a0]?)\d+|[ \u00a0\u202f]+\d{3}(?!\d))*'
WORD=r'(?:один|одна|одну|единичку|два|две|двух|три|тр[её]х|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|пятьсят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|полтора|полторы|полтос|полтинник|сотк[ауи]|десятк[ауи]|пят[её]рк[ауи]|двестиписят|пару|полмиллиона|милл?ион(?:а|ов)?|мильон(?:а|ов)?|лям(?:а|ов|он|чик)?|лимон(?:а|ов)?|тысяч[аиу]?|тыщ[аиу]?|сотен)'
# More than one suffix is allowed (e.g. "тысяч рублей", "млн. руб.").
SUFFIX=r'(?:тысяч(?:ами|ах|и|а|у)?|тысч|тысяче|тыщ(?:а|и|у)?|тыс|тысич|тисич|тисяч|тысячь|тысячь|тысч|тис|тыч|тыч|тсч|тч|тыр|ты|тиш|тым|мр|лур|рт|м\.л|ть|ток|л|млрд|миллиард(?:а|ов)?|милл?ион(?:а|ов)?|мильон(?:а|ов)?|млн|мил|миль|мл|лям(?:а|ов)?|лимон(?:а|ов)?|кк|[кk]|т\.?[ \u00a0]*р|т\.?[ \u00a0]*руб(?:лей|ля)?|т|м|руб(?:лей|ля|ль|ле)?|р|рэ|₽|€|\$|доллар(?:ов|а)?|дирхам|штук|сот|нал(?:ичными)?)'
SRE=re.compile(r'[ \u00a0\u202f]*\.?[ \u00a0\u202f]*'+SUFFIX+r'(?![А-Яа-яЁёA-Za-z])',re.I)
NUMRE=re.compile(NUM)
WORDRE=re.compile(r'(?<![\w])'+WORD+r'(?![\w])',re.I)
PLACE=re.compile(r'<[^>]+>|\\u[0-9a-fA-F]{4}')
CLEAN_PLACE=re.compile(r'<([A-Za-z_]+)[^>]*>')
ALT_END=re.compile(r'(?i)\s*(?:\+\s*(?:ку|коммуналка|счетчики)|(?:с|за)\s+(?:ку|ндс|квадрат|куб|человека)|(?:в|/)\s*(?:месяц(?:а)?|сутки|час|мес)|(?:рублей|руб|р)\s+за\s+квадрат|[+-]\s*[+-]|потолок|максимум|ежемесячный)(?!\w)')
def mask(t):
    t=CLEAN_PLACE.sub(lambda m:' '+m.group(1).lower()+' ',t)
    t=re.sub(r'\\u[0-9a-fA-F]{4}',' эмодзи ',t.lower()).replace('ё','е')
    return re.sub(r'\s+',' ',re.sub(r'\d+(?:[.,]\d+)*',' число ',t)).strip()
def shape(t):
    return re.sub(r'\d+','D',t.lower().replace('ё','е'))
def spans(t):
    banned=[(m.start(),m.end()) for m in PLACE.finditer(t)]
    def ok(a,b):return not any(a<e and b>s for s,e in banned)
    cand=set()
    def add(a,b):
        if b>a and ok(a,b):
            cand.add((a,b))
    def suffixes(a,b):
        add(a,b)
        e=b
        for _ in range(3):
            m=re.compile(r"[ \u00a0]*[₽€$]").match(t,e) or SRE.match(t,e)
            if not m:break
            e=m.end()
            add(a,e)
            if e<len(t) and t[e]=='.':add(a,e+1)
        if e<len(t) and t[e]=='.' and e>b: add(a,e+1)
        for end in (b,e):
            m=ALT_END.match(t,end)
            if m:add(a,m.end())
        # compound million/thousand notations (e.g. 1 млн 200 тыс)
        if e>b and re.search(r'млн|мил|лям|[мm]$',t[b:e],re.I):
            m=re.compile(r'[ \u00a0]*'+NUM).match(t,e)
            if m:
                add(a,m.end())
                m2=SRE.match(t,m.end())
                if m2:
                    add(a,m2.end())
                    m3=SRE.match(t,m2.end())
                    if m3:add(a,m3.end())
    for m in NUMRE.finditer(t):
        a,b=m.span()
        if not ok(a,b):continue
        suffixes(a,b)
        # Multiple-part spans can be adjacent quantities or prices. Include the constituent numbers.
        parts=list(re.finditer(r'\d+',m.group()))
        if len(parts)>1:
            for p in parts:
                # Do not include an integer prefix ending at decimal comma/dot unless space.
                if p.start()==0 and len(parts)==2 and re.search(r'[.,:]\s*',m.group()):continue
                suffixes(a+p.start(),a+p.end())
            for p in parts[1:]:
                suffixes(a+p.start(),b)
        if b<len(t) and t[b]=='.':add(a,b+1)
        plus=re.match(r"\s*\+\s*"+NUM,t[b:])
        if plus:suffixes(a,b+plus.end())
        # often range with a shared monetary unit; both endpoints considered.
        r=re.match(r'\s*[-–—/]\s*'+NUM,t[b:])
        if r:
            suffixes(a,b+r.end())
    ws=list(WORDRE.finditer(t))
    for j,m in enumerate(ws):
        a,b=m.span()
        if not ok(a,b):continue
        suffixes(a,b)
        for k in range(j+1,min(j+6,len(ws))):
            if not t[b:ws[k].start()].strip():
                b=ws[k].end();suffixes(a,b)
            else:break
        q=re.match(r'\s+'+NUM,t[b:])
        if q:suffixes(a,b+q.end())
    for m in re.finditer(r'(?i)\bпол цены\b',t):add(*m.span())
    return sorted(cand)
SCALE=re.compile(r'мил|млн|лям|лимон|\d\s*м\b|\d\s*кк\b',re.I)
THOUS=re.compile(r'тыс|тыщ|тысяч|тыр|\d\s*(?:т\.?\s*р|т|к|k)\b',re.I)
CURRENCY=re.compile(r'руб|₽|\$|€|\d\s*р\b|доллар',re.I)
def value(t):
    b=NUMRE.search(t)
    if not b:
        d={'миллион':1e6,'лям':1e6,'тысяча':1000,'тысячу':1000,'сотку':100,'полтинник':50,'полтора':1.5,'два':2,'три':3,'четыре':4,'пять':5,'шесть':6,'семь':7,'восемь':8,'девять':9}
        return float(d.get(t.lower(),0))
    n=re.sub(r'\s','',b.group())
    try:
        if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+',n):v=float(re.sub('[.,]','',n))
        elif n.count('.')+n.count(',')>1:v=float(re.sub('[.,:]','',n))
        else:v=float(n.replace(',','.').replace(':','.'))
    except:v=0
    if SCALE.search(t) and v<1e6:v*=1e6
    elif THOUS.search(t) and v<1000:v*=1000
    return v
def comparable(t,vert):
    v=value(t)
    if not (SCALE.search(t) or THOUS.search(t) or CURRENCY.search(t)):
        if vert=='Transport':
            if 0<v<10:v*=1e6
            elif 10<=v<10000:v*=1000
        elif vert=='Realty':
            if 0<v<10:v*=1e6
            elif 10<=v<10000:v*=1000
    return v
KEYS=[
r'забер|возьм|беру|купл|покуп|приобрет|забрать|взять',
r'отдад|отда[её]те|продад|продашь|соглас|уступ|договор',
r'бюджет|располага|готов|могу|можем|максим|потолок|предел|рассчитыва|расчи[тт]|на руках|есть только|не больше|не более|хватит',
r'цен[ауеы]|стоимост|дешев|дорог|торг|предлож|сумм|ден[ьег]|налич',
r'скидк|сниз|скин|сбав|сброс|убав|минус|вычесть',
r'достав|пересыл|транспортн|самовывоз|почт[ауы]',
r'обмен|доплат|плюс|разниц',
r'год|месяц|недел|дн[ея]|суток|час|минут|сегодня|завтра|вечер|утра|обед',
r'м²|кв\.?\s*м|метр|соток|км|пробег|размер|литр|штук|шт\b|комнат|этаж|грам|килограмм',
r'дорого|не устраива|не подходит|нет смысл|не буду|не готов|не могу',
r'друг[аоуи]|рын[ок]|стоит|наш[её]л|видел|прода[её]тся|аналог',
r'здравствуйте|привет|добрый|доброе|доброго|добрый день',
r'за\b|до\b|по\b|в\s+районе|около',
r'ипотек|кредит|первонач|взнос|залог|предоплат|аванс|комисси',
r'ценник|бабк|рубл|тысяч|тыс|миллион|нал'
]
KEYS=[re.compile(x,re.I) for x in KEYS]
def stats(t):
    return [int(bool(r.search(t))) for r in KEYS]
def safe(s,n):return s[:n] if len(s)<=n else s[:n//2]+' '+s[-n//2:]
def candidate_data(df):
    rows=[]; texts=[]; features=[]; targets=[]
    for di,r in enumerate(df.itertuples(index=False)):
        ms=json.loads(r.payload)
        msgs=[str(m.get('text','')) for m in ms]
        sides=[bool(m.get('side')) for m in ms]
        allsp=[spans(t) for t in msgs]
        buyer_all=[(i,a,b,msgs[i][a:b]) for i,s in enumerate(sides) if not s for a,b in allsp[i]]
        sell_vals=[comparable(msgs[i][a:b],r.vertical) for i,s in enumerate(sides) if s for a,b in allsp[i] if re.search(r'\d',msgs[i][a:b])]
        if not buyer_all:continue
        bc=collections.Counter(x[3] for x in buyer_all)
        bvals=[comparable(x[3],r.vertical) for x in buyer_all]
        numunique=len(bc)
        for i,a,b,raw in buyer_all:
            t=msgs[i]; left=t[:a]; right=t[b:]
            prior=msgs[i-1] if i>0 else ''
            aft=msgs[i+1] if i+1<len(ms) else ''
            prevsell=next((msgs[j] for j in range(i-1,-1,-1) if sides[j]),'')
            nextsell=next((msgs[j] for j in range(i+1,len(ms)) if sides[j]),'')
            v=value(raw); vc=comparable(raw,r.vertical)
            local_left=mask(left[-180:]);local_right=mask(right[:180])
            marked=local_left+' ЦЕНАМЕТКА '+local_right
            # Include candidate formatting, local syntactic boundaries, dialogue context.
            normshape=shape(raw).replace(' ','_')
            shape_text=' формат_'+normshape+' '
            # Separate features for identifying price semantics and precise span boundaries.
            tex1=r.vertical+' '+marked+' '+shape_text
            tex2='left '+mask(left[-75:])+' VALUE '+mask(right[:75])+' shape '+normshape
            tex3='before '+mask(safe(prevsell,200))+' after '+mask(safe(nextsell,200))
            tex4=r.vertical+' '+mask(safe(t,500))+' '+shape_text
            texts.append((tex1,tex2,tex3,tex4))
            same=[(x,y) for x,y in allsp[i] if x<=a and y>=b]
            starts=[(x,y) for x,y in allsp[i] if x==a]
            sameend=[(x,y) for x,y in allsp[i] if y==b]
            other=[val for z,val in zip(buyer_all,bvals) if z[0]!=i or z[1]!=a]
            seller=[x for x in sell_vals if x>0]
            cntdigits=sum(c.isdigit() for c in raw)
            f=[int(r.vertical==k) for k in ('Goods','Transport','Realty','Services')]
            f+= [i,len(ms),i/max(1,len(ms)-1),sum(not x for x in sides),sum(sides),len(t),a,b,a/max(1,len(t)),b/max(1,len(t)),len(raw),cntdigits,len(raw)-cntdigits, len(re.findall(r'\d+',raw)),raw.count(' '),raw.count(','),raw.count('.'),raw.count('\xa0'),raw[-1:].isdigit(),raw[-1:]=='.',raw[:1].isdigit(),bool(SCALE.search(raw)),bool(THOUS.search(raw)),bool(CURRENCY.search(raw)),bool(re.search('[a-zа-я]',raw,re.I)),raw.isupper(),bool(re.search(r'[-–—/]',raw)),math.log1p(v),math.log1p(vc),v%10==0,v%100==0,v%1000==0, 1900<=v<=2030,0<v<24,0<v<100, len(buyer_all),numunique,len(allsp[i]),len(same),len(starts),len(sameend),max(y for x,y in starts)-b,a-min(x for x,y in sameend),bc[raw],
            int(vc==max(bvals)),sum(x>vc for x in other),sum(x<vc for x in other),math.log1p(max(bvals)),math.log1p(max(other,default=0)),math.log1p(max(seller,default=0)),sum(abs(x-vc)<.01 for x in seller),min((abs(math.log1p(x)-math.log1p(vc)) for x in seller),default=99),
            len(left.strip()),len(right.strip()),bool(re.search(r'\w$',left)),bool(re.match(r'\w',right)),bool(re.search(r'[?!.]\s*$',left)),bool(re.match(r'\s*[?!.]',right)),bool(re.search(r'\d\s*[-–—]\s*$',left)),bool(re.match(r'\s*[-–—]\s*\d',right)), t.count('?'), t.count('!'), len(t.split()), i>0 and sides[i-1], i+1<len(ms) and sides[i+1],len(prevsell),len(nextsell)]
            for ctx in (left[-60:],right[:60],t,prevsell,nextsell):
                f+=stats(ctx)
            # Compact delimiter and lexical features.
            f += [len(re.findall(r'\d+',left)),len(re.findall(r'\d+',right)),sum(c.isalpha() for c in t),len(re.findall(r'\d+',prevsell)),len(re.findall(r'\d+',nextsell)),bool(re.match(r'\s*[a-zа-яё]{1,3}\b',right,re.I)), bool(re.search(r'[.,]\s*$',left)), bool(re.match(r'[.,]\d',right)),bool(re.search(r'\d\s*$',left)),bool(re.match(r'\s*\d',right))]
            features.append(f)
            rows.append((di,raw,i,a,b))
            targets.append(raw==getattr(r,'target',''))
    return pd.DataFrame(rows,columns=['di','raw','mi','start','end']), np.asarray(features,dtype=np.float32), texts,np.asarray(targets,dtype=np.int8)

def score(df,preds):
    a=[]
    for v in ['Goods','Transport','Realty','Services']:
        f=df.vertical==v
        t=df.target[f].to_numpy();p=np.asarray(preds)[f]
        T=(t!='NONE').sum();P=(p!='NONE').sum();C=((p==t)&(t!='NONE')).sum()
        a.append(float(2*C/max(1,T+P)))
    return a,float(np.mean(a))
def predict_labels(df,rows,p,thresholds):
    idx=rows.assign(p=p).groupby('di',sort=False).p.idxmax().to_numpy()
    rr=rows.iloc[idx]; out=np.full(len(df),'NONE',dtype=object)
    for di,raw,prob in zip(rr.di,rr.raw,p[idx]):
        if prob>=thresholds.get(df.vertical.iloc[di],.35):out[di]=raw
    return out
def tune(df,rows,p):
    th={};idx=rows.assign(p=p).groupby('di',sort=False).p.idxmax().to_numpy()
    best_raw=np.full(len(df),'NONE',dtype=object);bestp=np.full(len(df),-1.)
    best_raw[rows.di.iloc[idx]]=rows.raw.iloc[idx];bestp[rows.di.iloc[idx]]=p[idx]
    for v in df.vertical.unique():
        sel=df.vertical==v;t=df.target[sel].to_numpy();r=best_raw[sel];q=bestp[sel]
        vals=[]
        for threshold in np.arange(.05,.81,.01):
            guess=np.where(q>=threshold,r,'NONE');C=((guess==t)&(t!='NONE')).sum();P=(guess!='NONE').sum();T=(t!='NONE').sum();vals.append((2*C/max(1,P+T),threshold))
        m=max(x[0] for x in vals)
        th[v]=float(np.mean([x[1] for x in vals if x[0]>=m-.0005]))
    return th

def make_vectorizers():
    return [
        (0,TfidfVectorizer(analyzer='word',ngram_range=(1,3),min_df=2,max_features=110000,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[^\w\s]',dtype=np.float32)),
        (1,TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=3,max_features=160000,sublinear_tf=True,dtype=np.float32)),
        (2,TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=4,max_features=110000,sublinear_tf=True,dtype=np.float32)),
        (3,TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,max_features=80000,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b|[^\w\s]',dtype=np.float32)),
    ]
def group_features(rows, probs):
    out=[]
    for j in range(probs.shape[1]):
        p=probs[:,j];df=rows[['di','mi','start','raw']].copy();df['p']=p
        g=df.groupby('di',sort=False).p
        msg=df.groupby(['di','mi'],sort=False).p
        start=df.groupby(['di','mi','start'],sort=False).p
        same=df.groupby(['di','raw'],sort=False).p
        out.extend([g.transform('max').to_numpy(),g.transform('mean').to_numpy(),g.rank(method='min',ascending=False).to_numpy(),g.transform('sum').to_numpy(),
                    msg.transform('max').to_numpy(),start.transform('max').to_numpy(),same.transform('max').to_numpy(),same.transform('sum').to_numpy(),
                    p-g.transform('max').to_numpy(),p-start.transform('max').to_numpy()])
    return np.asarray(out,dtype=np.float32).T

def fit_pipeline(train, others, train_data, other_data, folds=5, fit_seed=SEED, return_baseline=False):
    from catboost import CatBoostClassifier
    tr, x, tx, y=train_data
    vecs=make_vectorizers()
    oof=np.zeros((len(tr),len(vecs)+1),dtype=np.float32)
    others_pred=[np.zeros((len(o[0]),len(vecs)+1),dtype=np.float32) for o in other_data]
    # Vocabulary uses only the training split, without any validation/test examples.
    X=[];OT=[[] for _ in others]
    for k,(col,vec) in enumerate(vecs):
        X.append(vec.fit_transform([t[col] for t in tx]))
        for z,od in enumerate(other_data):OT[z].append(vec.transform([t[col] for t in od[2]]))
        print('tfidf',k,X[-1].shape,flush=True)
    X.append(sparse.hstack([X[0],X[1],X[2]*.75,X[3]*.75],format='csr'))
    for z,o in enumerate(OT):o.append(sparse.hstack([o[0],o[1],o[2]*.75,o[3]*.75],format='csr'))
    labels=train.vertical+'_'+(train.target!='NONE').astype(str)
    splits=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=fit_seed).split(train,labels))
    for fold,(train_idx,hold_idx) in enumerate(splits):
        a=np.flatnonzero(tr.di.isin(train_idx));b=np.flatnonzero(tr.di.isin(hold_idx))
        for k,m in enumerate(X):
            clf=LogisticRegression(C=8 if k!=4 else 3.5,max_iter=180,solver='liblinear',random_state=fit_seed)
            clf.fit(m[a],y[a])
            oof[b,k]=clf.predict_proba(m[b])[:,1]
            for z,o in enumerate(OT):others_pred[z][:,k]+=clf.predict_proba(o[k])[:,1]/folds
        print('linear OOF fold',fold+1,flush=True)
    # Group-aware probability features compare nearby overlapping spans and competing prices.
    Z=np.hstack([x,oof,group_features(tr,oof)])
    OO=[np.hstack([d[1],p,group_features(d[0],p)]) for d,p in zip(other_data,others_pred)]
    del X,OT
    # Ensemble several depths; training fold scores only, no val labels used in fitting.
    preds=[np.zeros(len(d[0]),dtype=np.float64) for d in other_data]
    base=[]
    for depth,iterations in [(5,850),(7,900),(9,750)]:
        model=CatBoostClassifier(iterations=iterations,depth=depth,learning_rate=.045,l2_leaf_reg=6,random_seed=fit_seed+depth,loss_function='Logloss',verbose=False,thread_count=6,allow_writing_files=False)
        model.fit(Z,y)
        for k,z in enumerate(OO):
            p=model.predict_proba(z)[:,1]
            preds[k]+=p/3
        print('catboost depth',depth,flush=True)
    return preds

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='data')
    parser.add_argument('--output',default='answer.csv')
    parser.add_argument('--cache',default=None,help='Optional file for cached candidate features')
    parser.add_argument('--train-all',action='store_true',help='Refit on train and val after local evaluation')
    args=parser.parse_args()
    d=[pd.read_csv(Path(args.data)/f'{x}.csv',dtype=str,keep_default_na=False) for x in ('train','val','test')]
    if args.cache and Path(args.cache).exists():
        import pickle
        with open(args.cache,'rb') as f:cd=pickle.load(f)
    else:
        cd=[]
        for name,df in zip(('train','val','test'),d):
            dat=candidate_data(df);cd.append(dat)
            print(name,len(dat[0]),'candidates',flush=True)
            if 'target' in df:
                print('candidate recall:',len(dat[0][dat[3]==1].di.unique())/(df.target!='NONE').sum(),flush=True)
        if args.cache:
            import pickle
            with open(args.cache,'wb') as f:pickle.dump(cd,f)
    val_pred,test_pred=fit_pipeline(d[0],d[1:],cd[0],cd[1:])
    fixed={v:.35 for v in d[1].vertical.unique()}
    print('fixed threshold scores',score(d[1],predict_labels(d[1],cd[1][0],val_pred,fixed)),flush=True)
    thresholds=tune(d[1],cd[1][0],val_pred)
    val_labels=predict_labels(d[1],cd[1][0],val_pred,thresholds)
    print('thresholds',thresholds,flush=True)
    print('validation scores',score(d[1],val_labels),flush=True)
    pd.DataFrame({'chat_id':d[1].chat_id,'target_price':val_labels}).to_csv('validation_predictions.csv',index=False)
    np.savez('model_scores.npz',val=val_pred,test=test_pred)
    if args.train_all:
        combined=pd.concat(d[:2],ignore_index=True)
        # Reuse cached extracted features, offsetting dialogue ids.
        vr=cd[1][0].copy();vr.di+=len(d[0])
        train_data=(pd.concat([cd[0][0],vr],ignore_index=True),np.vstack([cd[0][1],cd[1][1]]),cd[0][2]+cd[1][2],np.concatenate([cd[0][3],cd[1][3]]))
        pred_all,=fit_pipeline(combined,[d[2]],train_data,[cd[2]],fit_seed=SEED+7)
        test_pred=.35*test_pred+.65*pred_all
    test_labels=predict_labels(d[2],cd[2][0],test_pred,thresholds)
    answer=pd.DataFrame({'chat_id':d[2].chat_id,'target_price':test_labels})
    answer.to_csv(args.output,index=False,encoding='utf-8',quoting=csv.QUOTE_MINIMAL)
    assert len(answer)==len(d[2]) and answer.chat_id.is_unique
    assert (answer.target_price!='').all()
    print('written',args.output,len(answer),'positive',(answer.target_price!='NONE').sum(),flush=True)

if __name__=='__main__':main()
