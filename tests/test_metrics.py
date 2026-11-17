import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from p1lib import aggregate,rank,metric,contributions,bootstrap
from run_p1 import base_predictions
class MetricsTest(unittest.TestCase):
    def test_candidate_misses_and_joint_ranking(self):
        docs=[{'gold':['rare','miss','head']},{'gold':['rare']}];pred=[['head','rare'],['head']]
        freq={'rare':1,'miss':0,'head':100}
        result=metric(docs,pred,'pooled_tail',freq)
        self.assertEqual(result['positives'],3);self.assertAlmostEqual(result['recall_micro'],1/3)
        self.assertAlmostEqual(result['recall_macro'],.25)
    def test_top2_and_singleton(self):
        a=np.array([[.9,.2],[.1,.8],[.5,.6]])
        np.testing.assert_allclose(aggregate(a,'top2'),[.7,.7]);np.testing.assert_allclose(aggregate(a[:1],'top2'),a[0])
    def test_tie_uses_id_not_candidate_retrieval_order(self):
        result=base_predictions(np.array([[1.,1.,1.]]),np.array([2,1,0]),['10','2','3'])
        self.assertEqual(result['full_max'],['10','2','3'])
    def test_paired_bootstrap_identity_and_no_support(self):
        self.assertEqual(bootstrap([1,0],[2,1],100,42,other=[1,0]),[0.,0.])
        self.assertEqual(bootstrap([0,0],[0,0],100,42),[None,None])
    def test_fraction_denominator_is_all_positives(self):
        freq={str(i):1 for i in range(8)}
        result=metric([{'gold':list(freq)}],[list(freq)[:5]],'all',freq)
        self.assertEqual(result['recall_micro'],5/8)
if __name__=='__main__':unittest.main()
