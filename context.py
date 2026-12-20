"""Independent, dialogue-aware candidate model. Fits only labeled train."""
import argparse, pickle, re, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier

SEED=123
SIGNALS=[
 r'цен[ауеы]|стоимост|сколько|поч[её]м|прайс|расцен',
 r'бюджет|потолок|максим|предел|рассчитыва|располага|готов|могу|можем|на руках|не больше|не более',
 r'купл|покуп|забер|возьм|беру|приобрет|отдад|продад|продам|уступ',
 r'выкуп|скуп|сда[мю]|готов отдать',
 r'за\b|по\b|до\b|около|в районе|порядка',
 r'час|минут|сутки|день|месяц|недел|за раз|сеанс|слайд|штук|квадрат',
 r'достав|выезд|работ|услуг|ремонт|заказ|материал',
 r'предоплат|аванс|залог|доплат|скидк|торг',
 r'год|возраст|км|пробег|метр|м²|гб|литр|этаж|размер|вес|номер',
 r'руб|₽|тыс|тыщ|миллион|млн|лям|ценник|ден[ьег]',
 r'дорого|дешев|не устраива|не готов|не могу|не подходит',
 r'предлож|интерес|соглас|устро|договор|подойдет|подойдёт|можно',
]
SIGNALS=[re.compile(x,re.I) for x in SIGNALS]
def norm(t):
    t=re.sub(r'<[^>]+>',' TAG ',t.lower().replace('ё','е'))
    return re.sub(r'\d+(?:[.,]\d+)*',' NUM ',t)
def signals(t):return [int(bool(r.search(t))) for r in SIGNALS]
def extra(df,cd):
    rows,x,tx,y=cd
    allm=[json.loads(p) for p in df.payload]
    out=[];texts=[]
    for r in rows.itertuples(index=False):
        ms=allm[r.di]; t=ms[r.mi]['text']; l=t[:r.start]; rr=t[r.end:]
        seller_before=[m['text'] for m in ms[:r.mi] if m['side']]
        seller_after=[m['text'] for m in ms[r.mi+1:] if m['side']]
        prev=seller_before[-1] if seller_before else ''
        nxt=seller_after[0] if seller_after else ''
        recent=' '.join(seller_before[-3:])
        f=[]
        for ctx in (l[-45:],rr[:45],t,prev,nxt,recent):f+=signals(ctx)
        f += [len(t.strip())-len(r.raw), int(t.strip()==r.raw), int(l.strip()==''), int(rr.strip() in ('','.','?','!')), int('?' in prev),int('?' in t),
              len(seller_before),len(seller_after),len(ms)-r.mi, sum(m['text'].strip()==r.raw for m in ms if not m['side']),
              sum(r.raw in m['text'] for m in ms if m['side']), int(r.raw in prev), int(r.raw in nxt)]
        out.append(f)
        # Exclude vertical in lexical views to transfer evidence between categories.
        texts.append('LEFT '+norm(l[-140:])+' VALUE '+norm(rr[:140])+' FORMAT '+re.sub(r'\d+','D',r.raw.lower())+' PREV '+norm(prev[-240:])+' NEXT '+norm(nxt[:180]))
    return np.hstack([x,np.asarray(out,np.float32)]),texts

def group_feats(rows,p):
    d=rows[['di','mi','start','raw']].copy();d['p']=p
    g=d.groupby('di',sort=False).p; msg=d.groupby(['di','mi'],sort=False).p
    same=d.groupby(['di','raw'],sort=False).p
    return np.column_stack([p,g.transform('max'),g.transform('mean'),g.transform('sum'),g.rank(ascending=False,method='min'),p-g.transform('max'),msg.transform('max'),same.transform('max'),same.transform('sum')])
