"""Exercise the complete persisted pipeline using deterministic synthetic scores."""
import sys,tempfile,unittest,shutil,io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import run_p1
import model_runtime
import collect_results
from p1lib import read,save,ROOT
class FakeReader:
    def __init__(self,*args,**kwargs):self.audit={'texts':0,'shortened_texts':0,'pairs':0,'shortened_concept_pairs':0,'seconds':0.}
    def encode(self,texts,allow_shorten=False):
        self.audit['texts']+=len(texts)
        out=[]
        for text in texts:
            rng=np.random.default_rng(sum((i+1)*ord(c) for i,c in enumerate(text)));v=rng.normal(size=6);out.append(v/np.linalg.norm(v))
        return np.array(out,dtype=np.float32)
    def historical_text(self,text):return text,{'shortened':False}
    def score_pairs(self,chunks,concepts):
        self.audit['pairs']+=len(chunks)*len(concepts)
        return self.encode(chunks)@self.encode(concepts).T
    def score_historical(self,text,concepts):return self.score_pairs([text],concepts)[0],{'shortened_document_pairs':0}
class PipelineTest(unittest.TestCase):
    def test_persisted_end_to_end(self):
        docs=[{'id':f'd{i}','gold':['a','b'],'lead512_text':'alpha beta','eligible':{f'u{u}_k{k}':True for u in (64,128,256) for k in (2,4,8)},
               'windows':{str(u):[{'text':f'alpha sentence {j}', 'start':j*u,'end':(j+1)*u} for j in range(8)] for u in (64,128,256)}} for i in range(3)]
        concepts=[{'concept_id':c,'text':c+' text'} for c in 'abcdef']
        metadata={c:{'prefLabel':['alpha'],'altLabel':[]} for c in 'abcdef'};freq={c:1 for c in 'abcdef'};manifest={'common226':[d['id'] for d in docs]}
        original_read=run_p1.read
        def small_bootstrap(path):
            r=original_read(path)
            if Path(path).name=='protocol.json':r['bootstrap_replicates']=5
            return r
        with tempfile.TemporaryDirectory() as temp,patch.object(model_runtime,'Reader',FakeReader),patch.object(run_p1,'read',small_bootstrap):
            folder=Path(temp)
            run_p1.embedding_stage('bge',folder,docs,concepts,'cpu',4)
            run_p1.candidate_stage('bge',folder,docs,concepts,freq,manifest)
            run_p1.s2_stage('bge',folder,docs,concepts,'cpu',4)
            run_p1.gate1('bge',folder,docs,concepts,metadata,freq)
            run_p1.summarize('bge',folder,docs,freq,manifest)
            choices=read(folder/'choices.json');self.assertEqual(len(choices),6)
            self.assertTrue(all(r['m']==50 for r in choices))
            self.assertTrue((folder/'paired_differences.csv').exists())
            self.assertEqual(len(read(folder/'gate1_instances.json')),36)
            # Cached checkpoints can be re-entered without additional model scoring.
            with patch.object(FakeReader,'score_pairs',side_effect=AssertionError('Should reuse checkpoints')):
                run_p1.s2_stage('bge',folder,docs,concepts,'cpu',4)
            with tempfile.TemporaryDirectory() as summarytemp:
                summaryroot=Path(summarytemp)
                protocol=read(ROOT/'protocol.json');protocol['bootstrap_replicates']=5
                save(summaryroot/'protocol.json',protocol);save(summaryroot/'models.lock.json',{})
                for key in ('bge','e5','mpnet'):
                    target=summaryroot/'results'/key;shutil.copytree(folder,target)
                    save(target/'COMPLETE.json',{'P1_encoder_complete':True});save(target/'run_identity.json',{'fingerprint':'synthetic-fixture'})
                    copied=read(target/'choices.json')
                    for r in copied:r['encoder']=key
                    save(target/'choices.json',copied)
                with patch.object(collect_results,'ROOT',summaryroot),patch.object(collect_results,'load_inputs',return_value=(docs,concepts,metadata,freq,manifest)):
                    with redirect_stdout(io.StringIO()):collect_results.main()
                selected=read(summaryroot/'results/summary/P1_choice_for_P2_review.json')
                self.assertFalse(selected['test_read']);self.assertFalse(selected['selectors_compared'])
                self.assertIn('NOT a locked',selected['status'])
if __name__=='__main__':unittest.main()
