"""Run P4 controls on the frozen 982-document DEVELOPMENT bundle only."""
import argparse
import platform
import time
from pathlib import Path
import numpy as np

from p1lib import ROOT,read,save,sha
from run_p3 import exclusive,seal,check_record
from confirmatory.io import (identity,protect_output,verified_sources,load_p3,verify_outputs,output_hashes)
from confirmatory.pipeline import fixed_document,sentence_document,companion_document
from confirmatory.report import choose,h3_choice,summarize


def cached(folder,doc_id,fingerprint):
    path=folder/(doc_id+'.json')
    if not path.exists():return None
    value=read(path);check_record(value,doc_id,fingerprint)
    for name,h in value.get('score_files_sha256_raw',{}).items():
        score=(folder.parent/name).resolve()
        if not score.is_relative_to(folder.parent.resolve()) or sha(score)!=h:
            raise RuntimeError('Changed raw scores: '+name)
    return value


def store(folder,record,fingerprint,score_file=None):
    record['fingerprint']=fingerprint
    if score_file:
        record['score_files_sha256_raw']={str(score_file.relative_to(folder.parent)).replace('\\','/'):sha(score_file)}
    save(folder/(record['id']+'.json'),seal(record))


def merge_records(fixed,sentence=None,companion=None):
    result=dict(fixed);result['methods']=dict(fixed['methods'])
    for extra in (sentence,companion):
        if extra:result['methods'].update(extra['methods'])
    return result


def run(p1,p3,output,stage,device,batch):
    if batch!=32:raise ValueError('Frozen batch size is 32')
    if stage not in ('fixed','smoke','all','report'):raise ValueError('Development stages only')
    if stage=='all' and device!='cuda':raise ValueError('Full live development scoring requires LONI CUDA; use smoke for CPU checks')
    protect_output(output,p1,p3)
    print('Verifying P2, P3, P4 and the development-only sentence bundle...',flush=True)
    data=verified_sources(p1,p3);ident=identity(stage,device);fingerprint=ident['fingerprint']
    docs=data['docs'][:2] if stage=='smoke' else data['docs']
    lookup={c['concept_id']:c['text'] for c in data['concepts']}
    with exclusive(output):
        if (output/'identity.json').exists():
            if read(output/'identity.json')!=ident:raise RuntimeError('Code/environment changed; use a NEW output folder')
        elif any(p.name!='RUN.lock' for p in output.iterdir()):
            raise RuntimeError('Nonempty output without an identity')
        else:save(output/'identity.json',ident)
        if (output/'COMPLETE.json').exists():
            complete=read(output/'COMPLETE.json')
            if complete['fingerprint']!=fingerprint or complete['documents']!=len(docs):
                raise RuntimeError('Completion identity or population differs')
            verify_outputs(output,complete)
            print('CONFIRMATORY DEV ALREADY COMPLETE',flush=True);return
        for sub in ('fixed','sentences','companions','scores','summary'):(output/sub).mkdir(exist_ok=True)
        save(output/'environment.json',{'platform':platform.platform(),'device':device,'batch_size':batch,
                                       'scope':'development only','test_read':False})
        for i,doc in enumerate(docs):
            if cached(output/'fixed',doc['id'],fingerprint) is not None:continue
            if stage=='report':raise RuntimeError('Missing fixed checkpoint')
            old=load_p3(p3,doc['id'],data['p3_fingerprint'])
            with np.load(p1/'e5/embeddings'/f'u64_{doc["id"]}.npz',allow_pickle=False) as f:v=f['vectors']
            with np.load(p1/'e5/u64_s2'/f'{doc["id"]}.npz',allow_pickle=False) as f:
                scores=f['scores'];ids=f['concept_ids'].tolist()
            if ids!=old['candidate_ids']:raise RuntimeError('P1/P3 candidate mismatch')
            clean={'id':doc['id'],'windows':doc['windows']}
            record=fixed_document(clean,v,scores,ids,old,data['native'],[lookup[c] for c in ids],data['freeze'])
            store(output/'fixed',record,fingerprint)
            if i%25==0 or i==len(docs)-1:print(f'Fixed-window dev checkpoints {i+1}/{len(docs)}',flush=True)
        fixed=[cached(output/'fixed',d['id'],fingerprint) for d in docs]
        if stage=='fixed':
            summarize(docs,fixed,data['freq'],data['freeze'],output,complete=False)
            save(output/'FIXED_COMPLETE.json',{'status':'FIXED_DEV_CONTROLS_COMPLETE','documents':len(docs),
                'fingerprint':fingerprint,'test_read':False,'pgr_pending':True,
                'output_sha256_raw':output_hashes(output,['fixed','summary'])})
            print('FIXED DEV CONTROLS COMPLETE; PGR live scoring remains',flush=True);return
        reader=None
        def get_reader():
            nonlocal reader
            if reader is None:
                from model_runtime import Reader
                reader=Reader('reranker',device,batch)
            return reader
        for i,(doc,base) in enumerate(zip(docs,fixed)):
            if cached(output/'sentences',doc['id'],fingerprint) is not None:continue
            if stage=='report':raise RuntimeError('Missing sentence checkpoint')
            ids=base['candidate_ids'];path=output/'scores'/f'sentences_{doc["id"]}.npz'
            record=sentence_document(data['sentences'][doc['id']],data['tfidf'],
                data['manifest']['universal_sentence_capacity'],get_reader(),[lookup[c] for c in ids],ids,data['native'],path)
            store(output/'sentences',record,fingerprint,path)
            print(f'PGR sentence dev checkpoints {i+1}/{len(docs)}',flush=True)
        sentences=[cached(output/'sentences',d['id'],fingerprint) for d in docs]
        combined=[merge_records(a,b) for a,b in zip(fixed,sentences)]
        if stage=='smoke':
            # No gold evaluation, winner selection or grid tuning on the smoke subset.
            chosen={'pgr_sentence':'pgr:0.4'}
        else:
            chosen,trials=choose(docs,combined,data['freq'])
            selection={'chosen':chosen,'trials':trials,'population':'dev E4','k':4,
                'best_label_blind_control':h3_choice(docs,combined,chosen,data['freeze']['selectors']['random']['seeds'],data['freq']),
                'test_read':False,'fingerprint':fingerprint}
            if (output/'DEV_SELECTION.json').exists() and read(output/'DEV_SELECTION.json')!=selection:
                raise RuntimeError('Calibration choices changed on resume')
            save(output/'DEV_SELECTION.json',selection)
        for i,(doc,base,sent) in enumerate(zip(docs,fixed,sentences)):
            if cached(output/'companions',doc['id'],fingerprint) is not None:continue
            if stage=='report':raise RuntimeError('Missing companion checkpoint')
            ids=base['candidate_ids'];path=output/'scores'/f'companions_{doc["id"]}.npz'
            record=companion_document({'id':doc['id'],'windows':doc['windows']},data['sentences'][doc['id']],
                base,sent,chosen['pgr_sentence'],data['source'],data['native'],get_reader(),[lookup[c] for c in ids],ids,path)
            store(output/'companions',record,fingerprint,path)
            print(f'Matched-payload dev checkpoints {i+1}/{len(docs)}',flush=True)
        companions=[cached(output/'companions',d['id'],fingerprint) for d in docs]
        if stage=='smoke':
            save(output/'SMOKE_PASS.json',{'status':'PASS','documents':len(docs),'gold_evaluated':False,
                'tuning_performed':False,'test_read':False,'fingerprint':fingerprint,
                'note':'PGR weight 0.4 used only to exercise the companion path; no family winner selected'})
            print('CONFIRMATORY DEV SMOKE PASSED; no gold evaluation or tuning',flush=True);return
        records=[merge_records(a,b,c) for a,b,c in zip(fixed,sentences,companions)]
        choice=summarize(docs,records,data['freq'],data['freeze'],output)
        save(output/'execution_manifest_DRAFT.json',{'status':'DEV_CALIBRATION_COMPLETE_NOT_TEST_AUTHORIZED',
            'identity':ident,'dev_selection':choice,'prepared_input_manifest':data['manifest'],
            'test_access_authorized':False,'test_read':False,'timing_complete':False,
            'remaining':['Review dev outputs and live timing','Seal a separate execution manifest','User instruction before test access']})
        save(output/'COMPLETE.json',{'status':'CONFIRMATORY_DEV_CALIBRATION_COMPLETE',
            'fingerprint':fingerprint,'documents':len(docs),'test_read':False,
            'output_sha256_raw':{**output_hashes(output,['fixed','sentences','companions','scores','summary']),
                'DEV_SELECTION.json':sha(output/'DEV_SELECTION.json'),
                'execution_manifest_DRAFT.json':sha(output/'execution_manifest_DRAFT.json')}})
        print('CONFIRMATORY DEV CALIBRATION COMPLETE; timing and execution lock remain separate',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,default=ROOT/'results')
    p.add_argument('--p3-root',type=Path,default=ROOT/'results/p3')
    p.add_argument('--output',type=Path,default=ROOT/'results/confirmatory_dev')
    p.add_argument('--stage',choices=['fixed','smoke','all','report'],default='all')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--batch-size',type=int,default=32)
    a=p.parse_args()
    if a.batch_size!=32:raise SystemExit('The implementation freezes batch size 32')
    protect_output(a.output,a.results_root,a.p3_root)
    try:
        run(a.results_root.resolve(),a.p3_root.resolve(),a.output.resolve(),a.stage,a.device,a.batch_size)
    except Exception as error:
        save(a.output/f'FAILURE_{time.time_ns()}.json',{'stage':a.stage,'error_type':type(error).__name__,
             'error':str(error),'test_read':False,'grid_expansion_permitted':False})
        raise
