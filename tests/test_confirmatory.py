"""Independent oracles for selectors, native budgets, persistence and dev-only reporting."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer,models,pre_tokenizers,decoders
from p1lib import ROOT,read
from p3_core import mmr,fit_clusters
from p3_stats import bootstrap_weights
from confirmatory.core import (RCD_GRID,rcd,relevance,k_center,largest_cluster,graphcluster,
                              pagerank,pgr_select,centrality_order,grid_names)
from confirmatory.packing import prefix_exact,joint_pack,companion_stream
from confirmatory.pipeline import companion_inputs
from confirmatory.reader import strict_score,TextScores
from confirmatory.report import choose,paired_interval,h3_choice
from confirmatory.io import protect_output
from profile_confirmatory import sample_ids,timing_specs
from run_confirmatory import cached,store
import run_confirmatory
from p1lib import save
from run_p3 import process_document,seal
from p3_core import LiteralMatcher


def norm(v):
    v=np.asarray(v,dtype=float);n=np.linalg.norm(v,axis=1)
    return np.divide(v,n[:,None],out=np.zeros_like(v),where=n[:,None]!=0)


class SelectorTests(unittest.TestCase):
    def test_rcd_against_explicit_set_objective(self):
        v=norm(np.random.default_rng(30).normal(size=(12,5)))
        kernel=(1+v@v.T)/2;rel=(1+relevance(v))/2;k=4
        for a,b,c in RCD_GRID:
            def objective(s):
                if not s:return 0.
                return a*rel[s].sum()/k+b*kernel[:,s].max(axis=1).mean()+c*np.linalg.slogdet(np.eye(len(s))+kernel[np.ix_(s,s)])[1]/(k*np.log(2))
            picked=[]
            for _ in range(k):
                best=max((i for i in range(len(v)) if i not in picked),key=lambda i:objective(picked+[i])-objective(picked))
                picked.append(best)
            self.assertEqual(rcd(v,k,(a,b,c)),sorted(picked))

    def test_kcenter_scalar_farthest_first(self):
        v=norm(np.random.default_rng(8).normal(size=(17,4)));chosen=[centrality_order(v)[0]]
        while len(chosen)<8:
            chosen.append(max((i for i in range(len(v)) if i not in chosen),key=lambda i:min(1-v[i]@v[j] for j in chosen)))
        self.assertEqual(k_center(v,8),sorted(chosen))

    def test_graph_component_coverage_and_ties(self):
        v=np.array([[1,0],[1,0],[0,1],[0,1],[-1,0],[-1,0]],float)
        chosen=graphcluster(v,3,.9)
        self.assertEqual(len({i//2 for i in chosen}),3)
        self.assertTrue(all(i%2==0 for i in chosen))
        for threshold in (.5,.95):self.assertEqual(graphcluster(np.ones((16,3)),4,threshold),[0,1,2,3])

    def test_largest_cluster_spills_without_duplicates(self):
        v=norm(np.random.default_rng(91).normal(size=(18,3)))
        f=read(ROOT/'p2/freeze.json');labels,centers=fit_clusters(v,4,f)
        groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
        groups.sort(key=lambda g:(-len(g),g[0]));order=[]
        for ids in groups:order.extend(sorted(ids,key=lambda i:(np.linalg.norm(v[i]-centers[labels[i]]),i)))
        self.assertEqual(largest_cluster(v,4,f),sorted(order[:4]))

    def test_degenerate_and_invalid_geometry(self):
        for method in (k_center,lambda v,k:rcd(v,k,(1,1,1)),lambda v,k:graphcluster(v,k,.5)):
            self.assertEqual(method(np.zeros((16,3)),4),[0,1,2,3])
            with self.assertRaises(ValueError):method(np.array([[np.nan,0]]),1)
        self.assertEqual(centrality_order(np.zeros((5,2))),list(range(5)))

    def test_centrality_is_existing_mmr_one(self):
        v=norm(np.random.default_rng(11).normal(size=(25,7))).astype(np.float32)
        for k in (2,4,8):self.assertEqual(sorted(centrality_order(v)[:k]),mmr(v,k,1))

    def test_pagerank_matches_linear_system_with_dangling_rows(self):
        x=csr_matrix([[1.,0,0],[1.,0,0],[0,1.,0],[0,0,0]])
        rank,sim,_=pagerank(x)
        center=np.asarray(x.mean(axis=0)).ravel();cos=np.array([center[0],center[0],center[1],0])/np.linalg.norm(center)
        pos=np.exp(-.015*np.arange(4));prior=.4*pos/pos.sum()+.6*cos/cos.sum()
        graph=np.where(sim>=.1,sim,0);np.fill_diagonal(graph,0)
        for i,row in enumerate(graph):graph[i]=row/row.sum() if row.sum() else prior
        expected=np.linalg.solve(np.eye(4)-.85*graph.T,.15*prior)
        np.testing.assert_allclose(rank,expected,atol=1e-6)
        self.assertAlmostEqual(rank.sum(),1)
        with self.assertRaises(RuntimeError):pagerank(x,tolerance=0,max_iterations=1)

    def test_zero_tfidf_and_empty_graph(self):
        rank,_,_=pagerank(csr_matrix((4,3)))
        self.assertTrue(np.isfinite(rank).all());self.assertAlmostEqual(rank.sum(),1)
        self.assertEqual(len(pagerank(csr_matrix((0,3)))[0]),0)

    def test_pgr_skips_overflow_and_no_empty_fallback(self):
        rank=np.array([.7,.2,.1]);sim=np.eye(3)
        row=pgr_select(rank,sim,[100,60,40],[500,60,40],100,200,1.)
        self.assertEqual(row['selected'],[1,2]);self.assertEqual(row['source_tokens'],100)
        self.assertEqual(row['native_capacity_skipped'],1)
        row=pgr_select(rank,sim,[200]*3,[300]*3,128,100,.4)
        self.assertTrue(row['empty_selection']);self.assertEqual(row['selected'],[])


def tokenizer():
    t=Tokenizer(models.WordPiece({'[UNK]':0,'a':1,'b':2,'word':3,'##ing':4,'long':5,'##er':6}))
    t.pre_tokenizer=pre_tokenizers.Whitespace();t.decoder=decoders.WordPiece()
    return t


class PackingTests(unittest.TestCase):
    def test_exact_payload_and_pairs(self):
        tok=tokenizer();streams={'pgr':' '.join(['a']*129),'centrality':' '.join(['b']*129),'cluster':' '.join(['word']*129)}
        packed,info=joint_pack(tok,streams,129)
        self.assertEqual(info['cuts'],[64,128,129])
        for units in packed.values():self.assertEqual([len(tok.encode(t,add_special_tokens=False).ids) for t in units],[64,64,1])

    def test_wordpiece_cut_retreat_is_shared(self):
        tok=tokenizer();a=' '.join(['a']*63+['wording','a'])
        b=' '.join(['b']*66)
        packed,info=joint_pack(tok,{'pgr':a,'centrality':b},66)
        self.assertEqual(info['cuts'][0],63)
        self.assertEqual([len(tok.encode(t,add_special_tokens=False).ids) for t in packed['centrality']],[63,3])

    def test_empty_mismatch_and_prefix(self):
        tok=tokenizer();packed,info=joint_pack(tok,{'pgr':'','centrality':''},0)
        self.assertEqual(packed,{'pgr':[],'centrality':[]});self.assertEqual(info['units'],0)
        with self.assertRaises(ValueError):joint_pack(tok,{'pgr':'a','centrality':'b b'},1)
        self.assertEqual(prefix_exact(tok,'a b word',2),'a b')
        self.assertEqual(companion_stream(tok,[{'text':'a a'},{'text':'b b'}],[1,0],3),'a\nb b')

    def test_extra_unit_is_reported_and_cluster_does_not_add_evidence(self):
        tok=tokenizer()
        a=' '.join(['a']*63+['wording']+['a']*63)
        _,info=joint_pack(tok,{'pgr':a,'centrality':' '.join(['b']*128)},128)
        self.assertEqual(info['extra_units'],1)
        windows=[{'text':' '.join(['a']*63)} for _ in range(16)]
        fixed={'centrality_order':list(range(16)),
               'methods':{'cluster:centroid_euclidean/k4':{'selected':[0,1,2,3]}}}
        sd={'sentences':[{'text':' '.join(['b']*256)}]}
        sr={'methods':{'pgr:0.4/k4':{'source_tokens':256,'selected':[0]}}}
        packed,info=companion_inputs({'windows':{'64':windows}},sd,fixed,sr,'pgr:0.4',tok,4)
        self.assertEqual(info['cluster_pair']['budget_reduction'],4)
        for name in ('pgr','centrality'):
            self.assertEqual(sum(len(tok.encode(t).ids) for t in packed[name]),256)
        for name in ('cluster','pgr_cluster'):
            self.assertEqual(sum(len(tok.encode(t).ids) for t in packed[name]),252)


class ScoringAndReportingTests(unittest.TestCase):
    def reader(self):
        class Tok:
            def __call__(self,texts,**kwargs):return {'input_ids':[[1]*len(x.split()) for x in texts]}
            def num_special_tokens_to_add(self,pair):return 4
        class Reader:
            tok=Tok();maximum=10
            def __init__(self):self.audit={'shortened_concept_pairs':0};self.calls=0
            def score_pairs(self,texts,concepts):self.calls+=1;return np.ones((len(texts),len(concepts)),dtype=np.float32)
        return Reader()

    def test_native_overflow_fails_before_inference(self):
        reader=self.reader()
        with self.assertRaises(ValueError):strict_score(reader,['a '*5],['c '*2])
        self.assertEqual(reader.calls,0)
        self.assertEqual(strict_score(reader,[],['a']).shape,(0,1))
        self.assertEqual(strict_score(reader,['a a'],['c c']).shape,(1,1))

    def test_record_integrity_resume_and_scores(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'fixed';folder.mkdir()
            store(folder,{'id':'x','methods':{}},'fingerprint')
            self.assertEqual(cached(folder,'x','fingerprint')['id'],'x')
            path=folder/'x.json';record=json.loads(path.read_text());record['methods']={'edited':1};path.write_text(json.dumps(record))
            with self.assertRaises(RuntimeError):cached(folder,'x','fingerprint')
        with self.assertRaises(ValueError):protect_output(ROOT/'inputs/anything',ROOT/'results',ROOT/'results/p3')
        with self.assertRaises(ValueError):protect_output(ROOT/'results/p3/child',ROOT/'results',ROOT/'results/p3')

    def test_dev_tie_rule_and_candidate_misses(self):
        docs=[{'id':'d','gold':['tail','unreachable'],'content_tokens':1024}];freq={'tail':1,'unreachable':0}
        methods={name+'/k4':{'predictions':['tail'],'selected':[0]} for grid in grid_names().values() for name,_ in grid}
        chosen,trials=choose(docs,[{'methods':methods}],freq)
        self.assertEqual(chosen,{'rcd':'rcd:111','graphcluster':'graphcluster:0.5','pgr_sentence':'pgr:0'})
        self.assertEqual(len(trials),18)
        self.assertTrue(all(t['recall']==.5 for t in trials))

    def test_random_mean_and_document_bootstrap(self):
        docs=[{'gold':['a'],'id':'a'},{'gold':['b','c'],'id':'b'}];freq={'a':1,'b':2,'c':0}
        rec=[{'methods':{'new':{'predictions':['a']},'r1':{'predictions':['a']},'r2':{'predictions':[]}}},
             {'methods':{'new':{'predictions':['b']},'r1':{'predictions':[]},'r2':{'predictions':['c']}}}]
        result=paired_interval(docs,rec,'new',['r1','r2'],freq,bootstrap_weights(2,50,3))
        self.assertAlmostEqual(result['difference'],1/3)

    def test_timing_sample_and_random_seeds(self):
        docs=[{'id':str(i)} for i in range(100)]
        self.assertEqual(sample_ids(docs),sample_ids(list(reversed(docs))))
        self.assertEqual(len(sample_ids(docs)),64)
        systems=timing_specs({'rcd':'rcd:111','graphcluster':'graphcluster:0.5','pgr_sentence':'pgr:0'},[1,2,3,4,5])
        self.assertEqual(sum(name=='random_mean' for name,_,k in systems),15)
        self.assertTrue(any(key=='full' for _,key,_ in systems))


class WorkflowTests(unittest.TestCase):
    def test_full_persisted_dev_workflow_resume_and_raw_score_tamper(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        import model_runtime
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p1=root/'p1';p3=root/'p3';output=root/'output'
            (p1/'e5/embeddings').mkdir(parents=True);(p1/'e5/u64_s2').mkdir()
            (p3/'documents').mkdir(parents=True)
            ids=[f'{i:04}' for i in range(200)];concepts=[{'concept_id':c,'text':'word'} for c in ids]
            metadata={c:{'prefLabel':['word'],'altLabel':[]} for c in ids}
            freeze=read(ROOT/'p2/freeze.json');docs=[];sentence_docs={}
            tok=tokenizer();v=norm(np.random.default_rng(8).normal(size=(16,5))).astype(np.float32)
            for number in range(2):
                identifier=f'dev{number}';texts=[' '.join(['a']*64) for _ in range(16)]
                windows=[{'start':64*i,'end':64*(i+1),'text':text} for i,text in enumerate(texts)]
                doc={'id':identifier,'gold':[ids[-1],ids[0]],'content_tokens':1024,'windows':{'64':windows}}
                scores=np.tile(np.arange(200,dtype=np.float32),(16,1));sims=np.zeros((16,50))
                old=process_document({'id':identifier,'windows':doc['windows']},v,scores,ids,sims,[1]*200,[64]*16,0,freeze,LiteralMatcher(metadata),np.arange(200,dtype=np.float32))
                old['fingerprint']='p3fixture';save(p3/'documents'/f'{identifier}.json',seal(old))
                np.savez_compressed(p1/'e5/embeddings'/f'u64_{identifier}.npz',vectors=v)
                np.savez_compressed(p1/'e5/u64_s2'/f'{identifier}.npz',scores=scores,concept_ids=np.asarray(ids))
                sentence_docs[identifier]={'id':identifier,'text':'a a b b','sentences':[
                    {'text':'a a','source_tokens':2,'native_tokens':2,'char_start':0,'char_end':3,'source_start':0,'source_end':2},
                    {'text':'b b','source_tokens':2,'native_tokens':2,'char_start':4,'char_end':7,'source_start':2,'source_end':4}]}
                docs.append(doc)
            data={'docs':docs,'concepts':concepts,'metadata':metadata,'freq':{c:1 for c in ids},'sentences':sentence_docs,
                'tfidf':TfidfVectorizer().fit(['word','alpha beta']), 'source':tok,'native':tok,
                'manifest':{'universal_sentence_capacity':400},'freeze':freeze,'p3_fingerprint':'p3fixture'}
            # Default TF-IDF ignores single-character tokens, deliberately exercising zero rows.
            class FakeTok:
                def __call__(self,texts,**kwargs):return {'input_ids':[tok.encode(t,add_special_tokens=False).ids for t in texts]}
                def num_special_tokens_to_add(self,pair):return 0
            class FakeReader:
                calls=0
                def __init__(self,*args):self.tok=FakeTok();self.maximum=512;self.audit={'shortened_concept_pairs':0}
                def score_pairs(self,texts,concepts):
                    FakeReader.calls+=1
                    return np.tile(np.arange(len(concepts),dtype=np.float32),(len(texts),1))
            with patch.object(run_confirmatory,'verified_sources',return_value=data), \
                 patch.object(run_confirmatory,'identity',return_value={'fingerprint':'fixture'}), \
                 patch.object(model_runtime,'Reader',FakeReader):
                run_confirmatory.run(p1,p3,output,'all','cuda',32)
                self.assertTrue((output/'COMPLETE.json').exists())
                selection=read(output/'DEV_SELECTION.json')
                self.assertEqual(len(selection['trials']),18)
                self.assertFalse(selection['test_read'])
                self.assertFalse(read(output/'execution_manifest_DRAFT.json')['test_access_authorized'])
                calls=FakeReader.calls
                run_confirmatory.run(p1,p3,output,'all','cuda',32)
                self.assertEqual(FakeReader.calls,calls)
                score=output/'scores/sentences_dev0.npz'
                with score.open('ab') as f:f.write(b'changed')
                with self.assertRaises(RuntimeError):run_confirmatory.run(p1,p3,output,'all','cuda',32)


if __name__=='__main__':unittest.main()
