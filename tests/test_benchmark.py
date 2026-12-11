import unittest
from pathlib import Path
import pandas as pd
from benchmark import prepare,evaluate

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.data=pd.read_csv(Path(__file__).resolve().parents[1]/'diabetes.csv')
    def test_preprocessing(self):
        X,y=prepare(self.data)
        self.assertNotIn('Outcome',X)
        self.assertFalse((X.Glucose==0).any())
        self.assertEqual(len(X),len(y))
    def test_real_data_execution(self):
        m=evaluate(self.data)
        self.assertEqual(m['n_train']+m['n_test'],len(self.data))
        for k in ['roc_auc','balanced_accuracy','brier']:
            self.assertTrue(0<=m[k]<=1)
    def test_repeatability(self):
        self.assertEqual(evaluate(self.data),evaluate(self.data))
