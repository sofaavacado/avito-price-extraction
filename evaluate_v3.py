"""Read validation labels only after fitting has locked predictions and settings."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from train_v3 import score
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--output-dir',default='v3_results');a=p.parse_args()
    r=Path(a.output_dir);m=json.loads((r/'locked_config.json').read_text())
    path=r/'validation_predictions_v3.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==m['val_prediction_sha256']
    assert hashlib.sha256((r/'answer_v3.csv').read_bytes()).hexdigest()==m['test_prediction_sha256']
    d=pd.read_csv(Path(a.data)/'val.csv',dtype=str,keep_default_na=False)
    y=pd.read_csv(path,dtype=str,keep_default_na=False)
    assert y.chat_id.tolist()==d.chat_id.tolist() and y.chat_id.is_unique
    f=score(d,y.target_price.to_numpy())
    out={'macro_f1':float(np.mean(list(f.values()))),'f1':f,'protocol':'val labels used only in evaluation, but val was used in earlier project versions; not a new independent test.'}
    (r/'metrics_v3.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
