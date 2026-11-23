"""Locked P4 execution. Defaults to no test access; dev smoke is separate."""
import argparse
from datetime import datetime,timezone
import gzip
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np
from p1lib import ROOT,read,save,sha
from p2.verify_freeze import digest
from run_p3 import exclusive,seal,check_record,canonical_hash
from confirmatory.io import verify_outputs
from execution.verify import verify,check_authorization,protect_output
from execution.data import resources,text_document,sentences,read_test
from execution.engine import predict_document


def now():return datetime.now(timezone.utc).isoformat()


def file_manifest(folder):
    return {str(p.relative_to(folder)).replace('\\','/'):sha(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p.name!='RUN.lock' and '.partial' not in p.name}


def checkpoint(folder,identifier,fingerprint):
    p=folder/'documents'/identifier/'record.json'
    if not p.exists():return None
    r=read(p);check_record(r,identifier,fingerprint)
    for name,wanted in r['raw_scores_sha256'].items():
        q=p.parent/name
        if name not in ('fixed.npz','additional.npz') or sha(q)!=wanted:raise RuntimeError('Changed raw prediction scores')
    return r


def initialize(folder,identity):
    p=folder/'identity.json'
    if p.exists():
        if read(p)!=identity:raise RuntimeError('Execution identity changed; do not mix runs')
    elif any(x.name!='RUN.lock' for x in folder.iterdir()):raise RuntimeError('Nonempty output without matching identity')
    else:save(p,identity)
    return canonical_hash(identity)


def live_setup(data):
    from model_runtime import Reader
    from prepare_confirmatory import segmenter
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0)!=read(ROOT/'execution/manifest.json')['gpu_name']:
        raise RuntimeError('Use the frozen NVIDIA A100 80GB PCIe GPU type')
    return Reader('e5','cuda',32),Reader('reranker','cuda',32),segmenter()


def infer(docs,folder,fp,data,prepared=None):
    from p3_core import LiteralMatcher
    from run_p1 import arraysave
    encoder=reader=nlp=None;cv=None;matcher=LiteralMatcher(data['metadata']);result=[]
    concept_cache=folder/'concepts.npz'
    if concept_cache.exists():
        if not (folder/'concepts.sha256.json').exists() or sha(concept_cache)!=read(folder/'concepts.sha256.json')['sha256_raw']:
            raise RuntimeError('Changed or unsealed concept cache')
    elif any((folder/'documents').glob('*/record.json')):
        raise RuntimeError('Existing predictions without their concept cache')
    for index,doc in enumerate(docs):
        old=checkpoint(folder,doc['id'],fp)
        if old is not None:
            if old['text_sha256']!=doc['text_sha256']:raise RuntimeError('Changed document text')
            result.append(old);continue
        if encoder is None:
            encoder,reader,nlp=live_setup(data)
            p=folder/'concepts.npz'
            if p.exists():
                if not (folder/'concepts.sha256.json').exists() or sha(p)!=read(folder/'concepts.sha256.json')['sha256_raw']:
                    raise RuntimeError('Changed or unsealed concept cache')
                with np.load(p,allow_pickle=False) as z:cv=z['vectors']
            else:
                cv=encoder.encode([c['text'] for c in data['concepts']],allow_shorten=True)
                arraysave(p,vectors=cv);save(folder/'concepts.sha256.json',{'sha256_raw':sha(p)})
        sd=sentences(doc,nlp,data['source'],data['native'])
        if prepared is not None and sd!=prepared[doc['id']]:raise RuntimeError('Live sentence preprocessing differs from dev reference')
        dest=folder/'documents'/doc['id'];dest.mkdir(parents=True,exist_ok=True)
        row=predict_document(doc,sd,data,encoder,reader,cv,matcher,dest)
        row['fingerprint']=fp;row['raw_scores_sha256']={n:sha(dest/n) for n in ('fixed.npz','additional.npz')}
        save(dest/'record.json',seal(row));result.append(row)
        print(f'Sealed prediction checkpoints {index+1}/{len(docs)}',flush=True)
    return result


def identity(lock,mode,authorization=None):
    return dict(execution_lock_sha256_lf=lock,mode=mode,python=platform.python_version(),
                platform=platform.platform(),authorization_sha256_raw=sha(authorization) if authorization else None)


def smoke(dev_root,output):
    checked=verify(dev_root,runtime=True);lock=checked['execution_lock_sha256_lf'];protect_output(output,dev_root)
    data=resources()
    with gzip.open(ROOT/'inputs/confirmatory/sentences.jsonl.gz','rt',encoding='utf-8') as f:
        prepared={r['id']:r for r in map(json.loads,f)}
    ids=sorted(prepared)[:2]
    docs=[text_document(i,prepared[i]['text'],data['source']) for i in ids]
    with exclusive(output):
        fp=initialize(output,identity(lock,'dev_smoke'))
        if (output/'COMPLETE.json').exists():verify_outputs(output,read(output/'COMPLETE.json'));print('EXECUTION DEV SMOKE ALREADY COMPLETE');return
        records=infer(docs,output,fp,data,prepared)
        max_difference=0.;checks=0
        for r in records:
            original={}
            for phase in ('fixed','sentences','companions'):original.update(read(dev_root/phase/(r['id']+'.json'))['methods'])
            for key,row in r['methods'].items():
                if row['predictions']!=original[key]['predictions']:raise RuntimeError('Live dev prediction drift: '+r['id']+'/'+key)
                if 'selected' in row and row['selected']!=original[key]['selected']:raise RuntimeError('Live dev selection drift')
                for field in ('source_tokens','reranker_pairs','native_pair_tokens'):
                    if field in row and field in original[key] and row[field]!=original[key][field]:raise RuntimeError('Live dev budget drift')
                checks+=1
            if r['candidate_ids']!=read(dev_root/'fixed'/(r['id']+'.json'))['candidate_ids']:raise RuntimeError('Live candidate drift')
            expected={}
            for phase in ('sentences','companions'):
                with np.load(dev_root/'scores'/f'{phase}_{r["id"]}.npz',allow_pickle=False) as z:
                    for text,values in zip(z['texts'].tolist(),z['scores']):expected.setdefault(text,[]).append(values)
            with np.load(output/'documents'/r['id']/'additional.npz',allow_pickle=False) as z:
                for text,values in zip(z['texts'].tolist(),z['scores']):
                    error=min(float(np.max(np.abs(values-e))) for e in expected[text]);max_difference=max(max_difference,error)
            if max_difference>1e-4:raise RuntimeError('Live dev raw-score drift exceeds the declared 1e-4 diagnostic tolerance')
        save(output/'SMOKE_PASS.json',dict(status='EXECUTION_DEV_SMOKE_PASS',execution_lock_sha256_lf=lock,
            document_ids=ids,documents=2,prediction_checks=checks,max_raw_score_difference=max_difference,
            candidate_drift=False,selection_drift=False,prediction_drift=False,test_read=False,gold_evaluated=False))
        save(output/'COMPLETE.json',dict(status='EXECUTION_DEV_SMOKE_COMPLETE',output_sha256_raw=file_manifest(output)))
        print('EXECUTION DEV SMOKE PASS; test data unopened',flush=True)


def authorize(smoke_path,output,instruction):
    # Only a later explicit user instruction permits invoking this command.
    lock=verify()['execution_lock_sha256_lf'];s=read(smoke_path)
    if s.get('status')!='EXECUTION_DEV_SMOKE_PASS' or s.get('execution_lock_sha256_lf')!=lock or s.get('test_read') is not False:
        raise PermissionError('A passing smoke for this exact package is required')
    if not instruction.strip() or 'REPLACE WITH' in instruction.upper():raise PermissionError('Record the actual later user instruction, not a placeholder')
    if output.exists():raise FileExistsError('Preserve the existing authorization record')
    save(output,dict(status='USER_AUTHORIZED_TEST_EXECUTION',execution_lock_sha256_lf=lock,
        scope='one_official_test_prediction_and_evaluation',user_instruction=instruction,
        run_directory=str((ROOT/'results/execution/official_test').resolve()),
        dev_smoke_path=str(smoke_path.resolve()),dev_smoke_sha256_raw=sha(smoke_path),created_utc=now()))
    print('Authorization recorded; no test data opened by this command')


def predict(archive,authorization,dev_root,output):
    checked=verify(dev_root,runtime=True);lock=checked['execution_lock_sha256_lf']
    approval=check_authorization(authorization,lock);protect_output(output,dev_root,archive)
    if str(output.resolve())!=approval.get('run_directory'):raise PermissionError('Authorization is bound to one run directory')
    with exclusive(output):
        fp=initialize(output,identity(lock,'authorized_test',authorization))
        if (output/'PREDICTIONS_SEALED.json').exists():
            verify_outputs(output,read(output/'PREDICTIONS_SEALED.json'));print('TEST PREDICTIONS ALREADY SEALED');return
        if (output/'EVALUATION_STARTED.json').exists():raise RuntimeError('Never regenerate predictions after evaluation starts')
        if not (output/'ACCESS.json').exists():
            save(output/'ACCESS.json',dict(authorization_sha256_raw=sha(authorization),execution_lock_sha256_lf=lock,
                opened_at_utc=now(),scope='Authorized prediction; mixed JSON labels discarded, not used for inference'))
        expected=read(ROOT/'execution/manifest.json')['dataset_archive_sha256_raw']
        if sha(archive)!=expected:raise RuntimeError('Dataset archive differs from frozen source')
        data=resources();all_docs=read_test(archive,authorization,lock,data['source']);docs=[d for d in all_docs if d['eligible']['E4']]
        population={'archive_sha256_raw':expected,'official_split':'test','split_documents':len(all_docs),
            'eligibility':[dict(id=d['id'],content_tokens=d['content_tokens'],text_sha256=d['text_sha256'],**d['eligible']) for d in all_docs],
            'eligible_ids':[d['id'] for d in docs],'gold_used':False}
        if (output/'population.json').exists() and read(output/'population.json')!=population:raise RuntimeError('Population changed')
        save(output/'population.json',population)
        records=infer(docs,output,fp,data)
        if [r['id'] for r in records]!=population['eligible_ids']:raise RuntimeError('Missing prediction documents')
        save(output/'PREDICTIONS_SEALED.json',dict(status='ALL_TEST_PREDICTIONS_SEALED_BEFORE_EVALUATION',
            execution_lock_sha256_lf=lock,fingerprint=fp,eligible_documents=len(docs),sealed_utc=now(),
            output_sha256_raw=file_manifest(output),gold_evaluated=False))
        print('ALL TEST PREDICTIONS SEALED; evaluation remains separate',flush=True)


def evaluate(archive,authorization,dev_root,output):
    lock=verify(dev_root,runtime=True)['execution_lock_sha256_lf'];approval=check_authorization(authorization,lock)
    protect_output(output,dev_root,archive)
    if str(output.resolve())!=approval.get('run_directory'):raise PermissionError('Authorization is bound to one run directory')
    with exclusive(output):
        complete=read(output/'PREDICTIONS_SEALED.json');verify_outputs(output,complete)
        ident=read(output/'identity.json')
        if ident!=identity(lock,'authorized_test',authorization) or complete['fingerprint']!=canonical_hash(ident):raise RuntimeError('Prediction identity mismatch')
        if (output/'EVALUATION_COMPLETE.json').exists():verify_outputs(output,read(output/'EVALUATION_COMPLETE.json'));print('FROZEN EVALUATION ALREADY COMPLETE');return
        started={'prediction_seal_sha256_raw':sha(output/'PREDICTIONS_SEALED.json'),'execution_lock_sha256_lf':lock}
        if (output/'EVALUATION_STARTED.json').exists() and read(output/'EVALUATION_STARTED.json')!=started:raise RuntimeError('Evaluation source changed')
        save(output/'EVALUATION_STARTED.json',started)
        population=read(output/'population.json')
        if sha(archive)!=population['archive_sha256_raw']:raise RuntimeError('Evaluation archive changed')
        data=resources();all_docs=read_test(archive,authorization,lock,data['source'],with_gold=True)
        live=[dict(id=d['id'],content_tokens=d['content_tokens'],text_sha256=d['text_sha256'],**d['eligible']) for d in all_docs]
        if live!=population['eligibility']:raise RuntimeError('Evaluation population differs from prediction seal')
        docs=[d for d in all_docs if d['eligible']['E4']]
        if any(set(d['gold'])-set(data['freq']) for d in docs):raise RuntimeError('Unknown gold label; do not silently drop it')
        records=[checkpoint(output,d['id'],complete['fingerprint']) for d in docs]
        if any(r is None for r in records):raise RuntimeError('Incomplete predictions')
        from execution.analysis import report
        report(docs,records,data,output/'summary',cache=output)
        save(output/'EVALUATION_COMPLETE.json',dict(status='FROZEN_TEST_EVALUATION_COMPLETE',
            execution_lock_sha256_lf=lock,prediction_seal_sha256_raw=started['prediction_seal_sha256_raw'],
            output_sha256_raw={**{'summary/'+n:h for n,h in file_manifest(output/'summary').items()},
                'EVALUATION_STARTED.json':sha(output/'EVALUATION_STARTED.json')}))
        print('FROZEN TEST EVALUATION COMPLETE; no retuning permitted',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('verify','smoke','predict','evaluate'):
        q=sub.add_parser(command);q.add_argument('--dev-root',type=Path,default=ROOT/'results/confirmatory_dev')
        if command=='verify':q.add_argument('--runtime',action='store_true')
        else:q.add_argument('--output',type=Path,default=ROOT/'results/execution'/('dev_smoke' if command=='smoke' else 'official_test'))
        if command in ('predict','evaluate'):
            q.add_argument('--archive',type=Path,required=True);q.add_argument('--authorization',type=Path,required=True)
    q=sub.add_parser('authorize');q.add_argument('--smoke',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q.add_argument('--user-instruction',required=True)
    a=p.parse_args()
    if a.command=='verify':print(json.dumps(verify(a.dev_root,a.runtime),indent=2))
    elif a.command=='smoke':smoke(a.dev_root,a.output)
    elif a.command=='authorize':authorize(a.smoke,a.output,a.user_instruction)
    elif a.command=='predict':predict(a.archive,a.authorization,a.dev_root,a.output)
    elif a.command=='evaluate':evaluate(a.archive,a.authorization,a.dev_root,a.output)


if __name__=='__main__':main()
