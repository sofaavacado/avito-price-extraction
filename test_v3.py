import unittest
import numpy as np
import pandas as pd
from scipy import sparse
from train_v3 import listwise_predict,listwise_fit,best,labels,score
class TestV3(unittest.TestCase):
    def test_duplicates(self):
        rows=pd.DataFrame({'di':[0,0,0,1],'raw':['10','10','20','30']})
        x=sparse.csr_matrix(np.zeros((4,1)))
        p=listwise_predict(x,rows,np.zeros(1))
        np.testing.assert_allclose(p,[1/3,1/3,1/3,.5])
    def test_learning(self):
        rows=pd.DataFrame({'di':[0,0,1,1,2,2,3,3],'raw':['a','b']*4})
        x=sparse.csr_matrix([[2],[-2],[2],[-2],[-2],[-2],[-2],[-2]],dtype=float)
        y=np.array([1,0,1,0,0,0,0,0])
        w=listwise_fit(x,rows,y)
        p=listwise_predict(x,rows,w)
        self.assertGreater(p[0],p[1])
        self.assertGreater(p[0],p[4])
    def test_metric(self):
        d=pd.DataFrame({'vertical':['Goods']*3,'target':['10','NONE','20']})
        self.assertAlmostEqual(score(d,np.array(['10','NONE','NONE']))['Goods'],2/3)
if __name__=='__main__':unittest.main()
