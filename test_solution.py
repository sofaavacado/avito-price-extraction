"""Small smoke tests for the extraction and the competition metric."""
import unittest
import pandas as pd
from solution import spans, score, predict_labels

class TestExtraction(unittest.TestCase):
    def assertCandidate(self, message, wanted):
        self.assertIn(wanted, [message[a:b] for a,b in spans(message)])
    def test_examples(self):
        for message,wanted in [
            ('За 12,5к заберу', '12,5к'),
            ('Ну максимум 13 тысяч', '13 тысяч'),
            ('Готов дать 1 200 000 ₽.', '1 200 000 ₽'),
            ('Бюджет 20–25 тыс', '25 тыс'),
            ('Могу 1,3 млн. руб.', '1,3 млн. руб.'),
            ('За пятьсот тысяч отдадите?', 'пятьсот тысяч'),
        ]:self.assertCandidate(message,wanted)
    def test_placeholders(self):
        t='Позвоните <PHONE-#0>, за 500 отдадите?'
        self.assertNotIn('0',[t[a:b] for a,b in spans(t)])
    def test_metric(self):
        d=pd.DataFrame({'vertical':['Goods']*5,'target':['13 тысяч','NONE','8.5к','шесть сотен','NONE']})
        f,_=score(d,['13 тысяч','1 лям','8к','NONE','NONE'])
        self.assertAlmostEqual(f[0],1/3)

if __name__=='__main__':unittest.main()
