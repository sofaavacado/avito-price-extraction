"""Generate candidate cache; do not read validation/test labels."""
import argparse,pickle
from pathlib import Path
import pandas as pd
from solution import candidate_data
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--cache',default='features.pkl');a=p.parse_args()
    result=[]
    for name in ('train','val','test'):
        columns=['chat_id','vertical','payload']+(['target'] if name=='train' else [])
        d=pd.read_csv(Path(a.data)/f'{name}.csv',usecols=columns,dtype=str,keep_default_na=False)
        r=candidate_data(d)
        if name!='train':r=(r[0],r[1],r[2],None)
        result.append(r)
        print(name,len(r[0]),flush=True)
    with open(a.cache,'wb') as f:pickle.dump(result,f)
if __name__=='__main__':main()
