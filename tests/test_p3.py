"""Independent selector/statistic checks and a synthetic persisted P3 workflow."""
import copy
import io
import json
import re
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from p1lib import ROOT, read, save, metric
from p3_core import (LiteralMatcher, norm, random_order, mmr, fit_clusters, representatives,
                     candidate_select, predict, token_coverage, duplication, grids)
from p3_stats import GoldTable, bootstrap_weights, doc_ratio, ols_effects, detectable_difference
from run_p3 import process_document, seal, check_record, exclusive, protect_output, canonical_hash
from p3_report import summarize, choose_winners, prediction_hits
from profile_p3 import select_one, profile_document
import run_p3


def specification():
    f=copy.deepcopy(read(ROOT/'p2/freeze.json'))
    f['uncertainty']['replicates']=24  # Synthetic fixture only; never changes the on-disk freeze.
    return f


def normalized(rng,shape):
    value=rng.normal(size=shape).astype(np.float32)
    return value/np.linalg.norm(value,axis=1,keepdims=True)


class SelectorTests(unittest.TestCase):
    def test_score_ties_and_missing_gold(self):
        ids=['10','100','2','3','4','5']
        scores=np.zeros((3,6),dtype=np.float32)
        self.assertEqual(predict(scores,ids,[0,2]),ids[:5])
        with self.assertRaises(ValueError):predict(scores,list(reversed(ids)),[0])
        docs=[{'id':'x','gold':['10','missing'],'content_tokens':1024}]
        table=GoldTable(docs,{'10':1,'missing':0},10,1)
        m=table.bands['pooled_tail'].metric(table.hits([ids[:5]]))
        self.assertEqual(m['positives'],2);self.assertEqual(m['recall_micro'],.5)

    def test_random_is_nested_and_document_specific(self):
        p=random_order('doc1',40,20261117)
        self.assertEqual(len(set(p)),40)
        np.testing.assert_array_equal(p,random_order('doc1',40,20261117))
        self.assertTrue(set(p[:2])<=set(p[:4])<=set(p[:8]))
        self.assertFalse(np.array_equal(p,random_order('doc2',40,20261117)))

    def test_mmr_against_scalar_greedy(self):
        v=normalized(np.random.default_rng(3),(18,5))
        center=v.mean(axis=0); rel=v@center/(np.linalg.norm(v,axis=1)*np.linalg.norm(center))
        for weight in (0,.4,1):
            selected=[]
            for _ in range(8):
                def value(i):
                    redundancy=max(float(v[i]@v[j]/(np.linalg.norm(v[i])*np.linalg.norm(v[j]))) for j in selected) if selected else 0
                    return weight*float(rel[i])-(1-weight)*redundancy
                best=max((i for i in range(len(v)) if i not in selected),key=value)
                selected.append(best)
            self.assertEqual(mmr(v,8,weight),sorted(selected))
        identical=np.ones((16,3),dtype=np.float32)/np.sqrt(3)
        self.assertEqual(mmr(identical,4,.4),[0,1,2,3])

    def test_candidate_facility_against_set_objective(self):
        sim=np.random.default_rng(12).uniform(-1,1,(18,50))
        for weight in ('uniform','reciprocal_log_rank'):
            q=10; coverage=(1+sim[:,:q])/2
            w=np.ones(q) if weight=='uniform' else 1/np.log2(1+np.arange(1,q+1))
            selected=[]
            def objective(indices):return float(coverage[indices].max(axis=0)@w) if indices else 0.
            for _ in range(4):
                old=objective(selected)
                selected.append(max((i for i in range(len(sim)) if i not in selected),key=lambda i:objective(selected+[i])-old))
            self.assertEqual(candidate_select(sim,4,q,weight),sorted(selected))
        self.assertEqual(candidate_select(np.zeros((16,50)),4,10,'uniform'),[0,1,2,3])

    def test_representative_distances_and_degeneracy(self):
        v=np.asarray([[1,0],[.9,.1],[0,1],[-1,0],[-.9,.1],[0,-1]],dtype=np.float32)
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        labels=np.array([0,0,0,1,1,1]);centers=np.stack([v[:3].mean(0),v[3:].mean(0)])
        for variant in specification()['selectors']['cluster']['grid_in_tie_order']:
            selected,fallback=representatives(v,labels,centers,2,variant)
            self.assertEqual(fallback,0);self.assertEqual(set(labels[selected]),{0,1})
            if variant=='medoid_euclidean':
                self.assertEqual(selected,[1,3])
        identical=np.ones((16,3),dtype=np.float32)/np.sqrt(3)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            labels,centers=fit_clusters(identical,4,specification())
        chosen,missing=representatives(identical,labels,centers,4,'centroid_euclidean')
        self.assertEqual(missing,3);self.assertEqual(chosen,[0,1,2,3])

    def test_source_overlap_and_duplication(self):
        windows=[{'start':0,'end':64},{'start':64,'end':128},{'start':90,'end':154}]
        self.assertEqual(token_coverage(windows,[1,2]),{'processed_source_tokens':128,'unique_source_tokens':90,'overlapping_pair':True})
        self.assertEqual(token_coverage(windows,[0,2])['unique_source_tokens'],128)
        v=np.asarray([[1.,0],[1.,0],[0,1]])
        self.assertAlmostEqual(duplication(v,[0,1,2]),2/3)

    def test_literal_matches_regex_including_overlapping_aliases(self):
        metadata={'a':{'prefLabel':['European Union'],'altLabel':['EU']},
                  'b':{'prefLabel':['Union'],'altLabel':['European']},
                  'c':{'prefLabel':['union'],'altLabel':['a+b','école']}}
        matcher=LiteralMatcher(metadata)
        texts=['European UNION and EU','reunion EU_','ÉCOLE a+b','European','Union','xEUx','']
        for text in texts:
            expected={}
            for c,fields in metadata.items():
                for alias in fields['prefLabel']+fields['altLabel']:
                    alias=norm(alias)
                    if re.search(r'(?<!\w)'+re.escape(alias)+r'(?!\w)',norm(text)):
                        expected[c]=max(expected.get(c,0),len(alias))
            self.assertEqual(matcher.match(text),expected)
        split=LiteralMatcher({'x':{'prefLabel':['European Union'],'altLabel':[]}})
        self.assertEqual(split.predictions([{'text':'European'},{'text':'Union'}])['full']['predictions'],[])
        self.assertEqual(matcher.predictions([{'text':'nothing'}])['full']['predictions'],[])


class StatisticsTests(unittest.TestCase):
    def test_metrics_match_existing_document_bootstrap(self):
        docs=[{'id':'a','gold':['x','z'],'content_tokens':1024},
              {'id':'b','gold':['x','y'],'content_tokens':1600},
              {'id':'c','gold':['y'],'content_tokens':2100}]
        freq={'x':100,'y':3,'z':0};preds=[['x'],['y'],[]]
        table=GoldTable(docs,freq,50,20261117);hits=table.hits(preds)
        for band in ('all','frequent','pooled_tail','zero_shot','one_shot'):
            got=table.bands[band].metric(hits);expected=metric(docs,preds,band,freq,50,20261117)
            for key in ('recall_micro','recall_macro','micro_ci_low','micro_ci_high','macro_ci_low','macro_ci_high'):
                if expected[key] is None:self.assertIsNone(got[key])
                else:self.assertAlmostEqual(got[key],expected[key],places=12)
        mean=(hits+np.zeros(len(hits)))/2
        self.assertAlmostEqual(table.bands['all'].metric(mean)['recall_micro'],1/5)
        self.assertAlmostEqual(table.bands['all'].metric(mean)['recall_macro'],table.bands['all'].metric(hits)['recall_macro']/2)
        paired=table.bands['all'].paired(hits,hits)
        self.assertEqual(paired['difference'],0);self.assertEqual(paired['ci_low'],0)

    def test_regression_unsupported_and_power(self):
        docs=[{'id':str(i),'gold':['x'],'content_tokens':1024} for i in range(4)]
        table=GoldTable(docs,{'x':1},12,1)
        rows=ols_effects(table,np.ones(4))
        self.assertTrue(all(r['status']=='UNSUPPORTED_RANK_DEFICIENT' for r in rows))
        self.assertEqual(detectable_difference(np.zeros(4),np.ones(4),4)['mde_80pct_power'],0)
        self.assertIsNone(doc_ratio(np.zeros(4),np.zeros(4),table.weights)['fraction'])

    def test_regression_recovers_known_adjusted_coefficients(self):
        docs=[{'id':str(i),'gold':(['a','b'] if i%2 else ['a','b','c']),
               'content_tokens':1024+i*i*113} for i in range(8)]
        table=GoldTable(docs,{'a':100,'b':3,'c':0},40,20261117)
        lengths=np.log1p([d['content_tokens'] for d in docs])[table.document]
        counts=np.asarray([len(d['gold']) for d in docs])[table.document]
        y=.3+.2*(table.frequency<=50)+.1*(lengths-lengths.mean())-.02*(counts-counts.mean())
        rows=ols_effects(table,y)
        for row,expected in zip(rows,[.3,.2,.1,-.02]):
            self.assertEqual(row['status'],'OK')
            self.assertAlmostEqual(row['coefficient'],expected,places=10)
            self.assertAlmostEqual(row['ci_low'],expected,places=9)
            self.assertAlmostEqual(row['ci_high'],expected,places=9)

    def test_tamper_guard_and_exclusive_lock(self):
        record=seal({'id':'x','fingerprint':'abc','value':2})
        check_record(record,'x','abc')
        record['value']=3
        with self.assertRaises(RuntimeError):check_record(record,'x','abc')
        with tempfile.TemporaryDirectory() as temp:
            with exclusive(Path(temp)):
                with self.assertRaises(RuntimeError):
                    with exclusive(Path(temp)):pass
            with exclusive(Path(temp)):pass
        with self.assertRaises(ValueError):protect_output(ROOT/'p2/new',ROOT/'results')


class SyntheticWorkflowTests(unittest.TestCase):
    def test_runner_resumes_and_rejects_changed_identity(self):
        freeze=specification();freeze['uncertainty']['replicates']=8
        rng=np.random.default_rng(56); ids=[f'c{i:03}' for i in range(200)]
        concepts=[{'concept_id':c,'text':c} for c in ids]
        metadata={c:{'prefLabel':[c],'altLabel':[]} for c in ids};freq={c:1 for c in ids}
        docs=[{'id':f'd{i}','gold':['c000','c001'],'content_tokens':1024,
               'windows':{'64':[{'text':f'c{j:03}','start':64*j,'end':64*(j+1)} for j in range(16)]}} for i in range(2)]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);results=root/'results';out=results/'p3'
            (root/'p2').mkdir();(root/'model_metadata/reranker').mkdir(parents=True)
            tokenpath=root/'model_metadata/reranker/tokenizer.json';tokenpath.write_text('{}')
            freeze['models']['scorer']['metadata_hashes']['tokenizer.json']=run_p3.sha(tokenpath)
            save(root/'p2/freeze.json',freeze);save(root/'p2/populations.json',{'E4':['d0','d1']})
            (results/'e5/embeddings').mkdir(parents=True);(results/'e5/u64_s2').mkdir()
            cv=normalized(rng,(200,5));np.savez(results/'e5/embeddings/concepts.npz',vectors=cv)
            base=[];proxies=[]
            for d in docs:
                v=normalized(rng,(16,5));scores=rng.normal(size=(16,200)).astype(np.float32)
                np.savez(results/'e5/embeddings'/f'u64_{d["id"]}.npz',vectors=v)
                np.savez(results/'e5/u64_s2'/f'{d["id"]}.npz',scores=scores,historical=scores[0],concept_ids=np.asarray(ids))
                preds={'full_max':predict(scores,ids,list(range(16))),'historical':predict(scores[0],ids)}
                preds.update({f'lead{k}_max':predict(scores,ids,list(range(k))) for k in (2,4,8)})
                save(results/'e5/u64_s2'/f'{d["id"]}.json',{'predictions':preds})
                base.append({'id':d['id'],'candidate_orders':{'max':ids}})
                for c in d['gold']:
                    for proxy in ('embedding','lexical'):
                        proxies.append({'unit':64,'document':d['id'],'concept':c,'proxy':proxy,'matched':True,'window':0})
            save(results/'e5/u64_base.json',base);save(results/'e5/gate1_instances.json',proxies)
            tokenizer=SimpleNamespace(encode_batch=lambda texts,**kw:[SimpleNamespace(ids=[1]*8) for t in texts],
                                      num_special_tokens_to_add=lambda **kw:4)
            with patch.object(run_p3,'ROOT',root),patch.object(run_p3,'verify',return_value={'status':'PASS'}),\
                 patch.object(run_p3,'identity',return_value={'fingerprint':'fixture'}),\
                 patch.object(run_p3,'load_inputs',return_value=(docs,concepts,metadata,freq,{})),\
                 patch.object(run_p3.Tokenizer,'from_file',return_value=tokenizer),redirect_stdout(io.StringIO()):
                run_p3.run(results,out,'select')
                with patch.object(run_p3,'process_document',side_effect=AssertionError('Must reuse checkpoints')):
                    run_p3.run(results,out,'select')
                    run_p3.run(results,out,'summarize')
                    run_p3.run(results,out,'all')
                self.assertEqual(read(out/'COMPLETE.json')['documents'],2)
                with patch.object(run_p3,'identity',return_value={'fingerprint':'changed'}):
                    with self.assertRaises(RuntimeError):run_p3.run(results,out,'all')
                checkpoint=out/'documents/d0.json';changed=read(checkpoint);changed['id']='tampered';save(checkpoint,changed)
                with self.assertRaises(RuntimeError):run_p3.run(results,out,'all')

    def test_saved_selection_reporting_and_live_profile(self):
        freeze=specification();rng=np.random.default_rng(8)
        concepts=[{'concept_id':f'c{i:03}','text':f'term {i:03}'} for i in range(200)]+[{'concept_id':'c999','text':'unseen'}]
        ids=[c['concept_id'] for c in concepts];lookup={c:i for i,c in enumerate(ids)}
        metadata={c['concept_id']:{'prefLabel':[c['text']],'altLabel':[]} for c in concepts}
        freq={c:(100 if i%4==0 else 20 if i%4==1 else 1 if i%4==2 else 0) for i,c in enumerate(ids)}
        cv=normalized(rng,(len(ids),8));matcher=LiteralMatcher(metadata)
        docs=[];records=[];proxies=[];vectors_by_id={};bases={}
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);results=folder/'results';(results/'e5/embeddings').mkdir(parents=True)
            for i in range(6):
                n=16+i*2;v=normalized(rng,(n,8));vectors_by_id[str(i)]=v
                windows=[{'text':f'term {j:03}', 'start':j*64,'end':(j+1)*64} for j in range(n)]
                gold=['c000','c001','c002']+(['c999'] if i%2 else [])+(['c004','c005'] if i in (2,5) else [])
                doc={'id':str(i),'gold':gold,'content_tokens':n*64,'windows':{'64':windows}}
                docs.append(doc)
                scores=rng.normal(size=(n,200)).astype(np.float32)
                candidate_ids=ids[:200];order=np.argsort(-(v@cv[:200].T).max(0),kind='stable')
                ordered=[candidate_ids[j] for j in order];bases[str(i)]={'candidate_orders':{'max':ordered}}
                sim=v@cv[[lookup[c] for c in ordered[:50]]].T
                record=process_document({'id':str(i),'windows':doc['windows']},v,scores,candidate_ids,sim,
                       [5]*200,[8]*n,4,freeze,matcher,scores[0])
                record['fingerprint']='synthetic';records.append(seal(record))
                np.savez(results/'e5/embeddings'/f'u64_{i}.npz',vectors=v)
                for c in gold:
                    best=int(np.argmax(v@cv[lookup[c]]))
                    for proxy in ('embedding','lexical'):
                        matched=proxy=='embedding' or c!='c999'
                        proxies.append({'document':str(i),'concept':c,'unit':64,'proxy':proxy,'matched':matched,'window':best})
                for method,row in record['methods'].items():
                    if '/k' in method:self.assertEqual(len(row['selected']),int(method.rsplit('k',1)[1]))
                fake_base=bases[str(i)]
                for key in ('lead/k4','random:20261117/k4','mmr:0.4/k4','cluster:centroid_euclidean/k4','candidate:10:uniform/k4'):
                    self.assertEqual(select_one(key,4,str(i),v,sim,freeze),record['methods'][key]['selected'])
            save(results/'e5/gate1_instances.json',proxies)
            table=GoldTable(docs,freq,24,20261117);hits=prediction_hits(table,records)
            chosen,tuning=choose_winners(table,hits,freeze,records)
            modified={k:(np.zeros_like(v) if '/k2' in k or '/k8' in k else v) for k,v in hits.items()}
            self.assertEqual(chosen,choose_winners(table,modified,freeze,records)[0])
            with redirect_stdout(io.StringIO()):summarize(docs,records,freq,freeze,folder,results,cv,lookup)
            self.assertEqual(read(folder/'summary/chosen_configurations.json')['chosen'],chosen)
            self.assertEqual(len(read(folder/'summary/detectability_assumptions.json')),6)
            self.assertTrue((folder/'summary/frequency_effects.csv').exists())
            self.assertFalse(read(folder/'summary/P4_review_inputs.json')['test_read'])
            # Test timing mechanics with fakes: no GPU, no model weights, no real dev labels.
            class Encoder:
                def encode(self,texts):return vectors_by_id['0']
            class Reranker:
                def score_pairs(self,texts,concepts):return np.zeros((len(texts),len(concepts)),dtype=np.float32)
            rows=profile_document({'id':'0','windows':docs[0]['windows']},records[0],bases['0'],concepts,cv,
                    Encoder(),Reranker(),[('lead','lead/k4',4)],freeze,lambda:None,lambda:None,lambda:123)
            self.assertEqual(rows[0]['reranker_pairs'],800)
            self.assertTrue(rows[0]['live_selection_matches_frozen'])
            self.assertGreaterEqual(rows[0]['end_to_end_warm_seconds'],rows[0]['reranking_seconds'])


if __name__=='__main__':unittest.main()
