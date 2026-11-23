"""Access gates, preprocessing, fixed decisions and score replay (dev/synthetic)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from p1lib import ROOT,read,save
from execution.data import text_document,read_test,resources
from execution.engine import fixed_selections,chosen_sentences
from execution.verify import check_authorization,protect_output
from execution.analysis import claim_decisions,paired,report
from p3_stats import bootstrap_weights


class AccessTests(unittest.TestCase):
    def test_no_archive_access_without_authorization(self):
        with patch('execution.data.zipfile.ZipFile',side_effect=AssertionError('Archive touched')):
            with self.assertRaises(PermissionError):read_test(Path('UNOPENED_TEST_ARCHIVE.zip'),None,'lock',None)

    def test_authorization_requires_exact_lock_and_passing_smoke(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'approval.json';save(p,{'status':'USER_AUTHORIZED_TEST_EXECUTION','execution_lock_sha256_lf':'wrong'})
            with self.assertRaises(PermissionError):check_authorization(p,'right')

    def test_output_cannot_replace_evidence(self):
        for output in (ROOT/'inputs',ROOT/'results/confirmatory_dev',ROOT/'results/execution'):
            with self.assertRaises(ValueError):protect_output(output,ROOT/'results/confirmatory_dev')

    def test_authorized_json_prediction_discards_gold(self):
        import zipfile
        data=resources()
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'synthetic.zip'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('test.jsonl',json.dumps(dict(celex_id='synthetic',header='law '*1100,recitals='',main_body=[],eurovoc_concepts=['should_never_enter_prediction'])))
            with patch('execution.verify.check_authorization',return_value={}):
                docs=read_test(p,'synthetic_auth','synthetic_lock',data['source'])
            self.assertNotIn('gold',docs[0]);self.assertNotIn('label_count',docs[0]);self.assertTrue(docs[0]['eligible']['E4'])

    def test_tampered_score_checkpoint_rejected(self):
        from run_execution import checkpoint
        from run_p3 import seal
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t);dest=folder/'documents'/'d';dest.mkdir(parents=True)
            save(dest/'record.json',seal({'id':'d','fingerprint':'fp','raw_scores_sha256':{'fixed.npz':'wrong'}}))
            (dest/'fixed.npz').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):checkpoint(folder,'d','fp')

    def test_prediction_seal_precedes_evaluation_and_completed_runs_are_reused(self):
        import run_execution as run
        from p1lib import sha
        from run_p3 import seal
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);output=root/'run';archive=root/'synthetic.bin';archive.write_bytes(b'synthetic')
            approval=root/'authorization.json';save(approval,{'synthetic':True})
            doc={'id':'synthetic','text_sha256':'text','content_tokens':1024,
                 'eligible':{'E2':True,'E4':True,'E8':True}}
            def source(*args,**kwargs):return [{**doc,**({'gold':['x']} if kwargs.get('with_gold') else {})}]
            def infer(docs,folder,fp,data):
                dest=folder/'documents'/'synthetic';dest.mkdir(parents=True)
                (dest/'fixed.npz').write_bytes(b'scores');(dest/'additional.npz').write_bytes(b'scores2')
                row=seal({'id':'synthetic','fingerprint':fp,'text_sha256':'text','methods':{},
                    'raw_scores_sha256':{n:sha(dest/n) for n in ('fixed.npz','additional.npz')}})
                save(dest/'record.json',row);return [row]
            def fake_report(docs,records,data,folder,**kwargs):
                self.assertTrue((output/'PREDICTIONS_SEALED.json').exists())
                self.assertTrue((output/'EVALUATION_STARTED.json').exists())
                save(folder/'decision.json',{'synthetic':True})
            real_read=run.read
            def read_override(path):
                if Path(path)==ROOT/'execution/manifest.json':return {'dataset_archive_sha256_raw':sha(archive)}
                return real_read(path)
            with ExitStack() as stack:
                import io
                from contextlib import redirect_stdout
                stack.enter_context(redirect_stdout(io.StringIO()))
                for name,value in [('verify',{'execution_lock_sha256_lf':'lock'}),('check_authorization',{'run_directory':str(output.resolve())}),
                                   ('protect_output',None),('resources',{'source':None,'freq':{'x':1}})]:
                    stack.enter_context(patch.object(run,name,return_value=value))
                stack.enter_context(patch.object(run,'read',side_effect=read_override))
                src=stack.enter_context(patch.object(run,'read_test',side_effect=source))
                inf=stack.enter_context(patch.object(run,'infer',side_effect=infer))
                rep=stack.enter_context(patch('execution.analysis.report',side_effect=fake_report))
                run.predict(archive,approval,root/'dev',output)
                self.assertEqual(src.call_count,1);self.assertEqual(inf.call_count,1);self.assertEqual(rep.call_count,0)
                run.predict(archive,approval,root/'dev',output)
                self.assertEqual(src.call_count,1);self.assertEqual(inf.call_count,1)
                run.evaluate(archive,approval,root/'dev',output)
                self.assertEqual(src.call_count,2);self.assertEqual(rep.call_count,1)
                run.evaluate(archive,approval,root/'dev',output)
                self.assertEqual(src.call_count,2);self.assertEqual(rep.call_count,1)
                (output/'documents/synthetic/fixed.npz').write_bytes(b'tampered')
                with self.assertRaises(RuntimeError):run.evaluate(archive,approval,root/'dev',output)
                self.assertEqual(src.call_count,2)


class DesignTests(unittest.TestCase):
    def test_degenerate_geometry_is_recorded_without_dropping_document(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r=fixed_selections({'id':'synthetic'},np.zeros((16,4)),np.zeros((16,50)),{'freeze':read(ROOT/'p2/freeze.json')})
        self.assertEqual(r['geometry']['zero_vectors'],16)
        self.assertTrue(r['geometry']['zero_document_mean'])
        for k in (2,4,8):
            self.assertEqual(r['geometry']['actual_clusters'][str(k)],1)
            self.assertEqual(r['methods'][f'cluster:centroid_euclidean/k{k}']['cluster_fallback'],k-1)

    def test_joint_primary_and_h3_gate(self):
        rows=[dict(comparison='centrality-lead',family='primary',ci_low=.01),dict(comparison='centrality-random_mean',family='primary',ci_low=.01)]
        rows += [dict(comparison='centrality-'+str(i),family='secondary',ci_low=.01) for i in range(8)]
        rows += [dict(comparison='cluster-rcd',family='secondary',ci_low=.01)]
        self.assertTrue(claim_decisions(rows,[.01,-.01])['original_H3_pass'])
        self.assertFalse(claim_decisions(rows,[0,-.01])['original_H3_pass'])
        rows[0]['ci_low']=0
        d=claim_decisions(rows,[.01,.01]);self.assertFalse(d['primary_joint_pass']);self.assertFalse(d['secondary_formal_claims_allowed'])

    def test_eligibility_and_final_overlap(self):
        tok=resources()['source']
        for n in (63,64,65,1023,1024,1025):
            d=text_document('synthetic',' '.join(['law']*n),tok)
            self.assertEqual(d['content_tokens'],n);self.assertEqual(d['eligible']['E4'],n>=1024)
            if n>=64:self.assertEqual(d['windows']['64'][-1]['end'],n)
        d=text_document('synthetic',' '.join(['law']*1025),tok)
        self.assertEqual(d['windows']['64'][-1]['start'],961)
        self.assertEqual(text_document('31997D0292(01)','law',tok)['id'],'31997D0292(01)')
        with self.assertRaises(ValueError):text_document('../escape','law',tok)

    def test_paired_recall_keeps_candidate_misses_and_seed_mean(self):
        docs=[{'id':'a','gold':['x','y']},{'id':'b','gold':['x']}];freq={'x':1,'y':0}
        seeds=[20261117,20261118,20261119,20261120,20261121]
        methods=['mmr:1','lead','cluster:centroid_euclidean','candidate:10:uniform','mmr:0.8','k_center','rcd:110','graphcluster:0.9','largest_cluster','matched_centrality','matched_pgr']+[f'random:{s}' for s in seeds]
        records=[{'methods':{m+'/k4':{'predictions':[]} for m in methods}} for _ in docs]
        records[0]['methods']['mmr:1/k4']['predictions']=['x']
        records[0]['methods'][f'random:{seeds[0]}/k4']['predictions']=['x']
        r=paired(docs,records,freq,bootstrap_weights(2,100,20261117),seeds)
        self.assertAlmostEqual(r[0]['difference'],1/3)
        self.assertAlmostEqual(r[1]['difference'],.8/3)
        self.assertEqual(len(r),11)

    def test_empty_population_reports_no_claim(self):
        with tempfile.TemporaryDirectory() as t:
            d=report([],[],{},Path(t));self.assertFalse(d['primary_joint_pass'])


if __name__=='__main__':unittest.main()
