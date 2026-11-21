"""Frozen P3 cached-score selector comparison. No model training or test access."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from p1lib import ROOT, load_inputs, read, save, sha
from p2.verify_freeze import verify, digest
from p3_core import (grids, random_order, mmr, fit_clusters, representatives,
                     candidate_select, predict, token_coverage, duplication, LiteralMatcher)

LOCK_SHA256 = '1d700833aeb4aefe4b0cdf6ec573729846f3f9955fc74c98768513f121eed3ae'
CODE_FILES = ('run_p3.py','p3_core.py','p3_stats.py','p3_report.py','profile_p3.py',
              'run_p3_a100.sh','run_p3_smoke_a100.sh')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def identity(stage):
    versions = {name:importlib.metadata.version(name) for name in ('numpy','scikit-learn','scipy','tokenizers')}
    freeze = read(ROOT/'p2/freeze.json')
    for name, version in freeze['models']['selector_dependencies'].items():
        if versions[name] != version:
            raise RuntimeError(f'{name} must be {version}, found {versions[name]}; use the existing P1 environment')
    if versions['tokenizers'] != freeze['models']['p1_packages']['tokenizers']:
        raise RuntimeError('Tokenizer package differs from P1')
    specification = {'p2_lock_sha256':digest(ROOT/'p2/LOCK.json',True),
                     'code_sha256_lf':{name:digest(ROOT/name,True) for name in CODE_FILES},
                     'packages':versions,'purpose':'smoke' if stage=='smoke' else 'P3'}
    if specification['p2_lock_sha256'] != LOCK_SHA256:
        raise RuntimeError('This runner requires the original locked P2; do not regenerate its lock')
    return {'fingerprint':canonical_hash(specification),'specification':specification}


@contextlib.contextmanager
def exclusive(folder):
    """Kernel lock releases on timeout/kill; the persistent marker is not a stale lock."""
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'RUN.lock').open('a+b') as handle:
        handle.seek(0,2)
        if handle.tell()==0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('Another P3 process is using this output directory') from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def protect_output(folder, results):
    target = folder.resolve()
    protected = [ROOT/'p2',ROOT/'inputs',ROOT/'models'] + [results/name for name in ('e5','bge','mpnet','summary')]
    if target == results.resolve() or target == ROOT.resolve():
        raise ValueError('P3 output must be a separate subdirectory')
    for p in protected:
        if target == p.resolve() or p.resolve() in target.parents:
            raise ValueError('P3 must not write into frozen inputs or P1 results')


def seal(record):
    record['payload_sha256'] = canonical_hash(record)
    return record


def check_record(record, doc_id, fingerprint):
    content = {k:v for k,v in record.items() if k!='payload_sha256'}
    if record.get('id')!=doc_id or record.get('fingerprint')!=fingerprint or record.get('payload_sha256')!=canonical_hash(content):
        raise RuntimeError('Changed or incompatible P3 checkpoint: '+doc_id)


def process_document(doc, vectors, scores, ids, candidate_sim, candidate_lengths,
                     window_lengths, special_tokens, freeze, matcher, historical):
    """This function takes no gold or frequency fields. Tests pass gold-free documents."""
    windows = doc['windows']['64']
    n = len(windows)
    if n < 16 or scores.shape!=(n,len(ids)) or not np.isfinite(scores).all():
        raise ValueError('Invalid frozen document score matrix or eligibility')
    if len(set(ids))!=len(ids) or list(ids)!=sorted(ids):
        raise ValueError('Invalid candidate ordering')
    result = {'id':doc['id'],'methods':{},'clusters':{},'window_native_tokens':list(map(int,window_lengths)),
              'candidate_native_tokens_sum':int(np.sum(candidate_lengths)),
              'pair_special_tokens':special_tokens, 'candidate_ids':list(ids)}
    if max(window_lengths)+max(candidate_lengths)+special_tokens > freeze['models']['scorer']['max_length']:
        raise ValueError('Unexpected pair overflow; frozen u64 inputs must not be shortened')
    def add(name,k,indices,elapsed=0.0,fallback=0):
        if len(indices)!=len(set(indices)) or (k and len(indices)!=k):
            raise ValueError('Selector did not return exactly k distinct windows')
        record = {'predictions':predict(scores,ids,indices),'selected':indices,
                  'selector_seconds_cached_cpu':elapsed,'cluster_fallback':fallback,
                  'duplication_share':duplication(vectors,indices), **token_coverage(windows,indices),
                  'reranker_pairs':len(indices)*len(ids),
                  'native_pair_tokens':int(len(ids)*sum(window_lengths[i] for i in indices)
                      + len(indices)*sum(candidate_lengths)+special_tokens*len(indices)*len(ids))}
        result['methods'][name+(f'/k{k}' if k else '')]=record
    order = {seed:random_order(doc['id'],n,seed) for seed in freeze['selectors']['random']['seeds']}
    grid = grids(freeze)
    for k in (2,4,8):
        add('lead',k,list(range(k)))
        for seed, permutation in order.items():
            add(f'random:{seed}',k,sorted(map(int,permutation[:k])))
        start = time.perf_counter()
        labels, centers = fit_clusters(vectors,k,freeze)
        clustering_time = time.perf_counter()-start
        result['clusters'][str(k)] = labels.tolist()
        for name, config in grid['cluster']:
            start = time.perf_counter()
            indices, fallback = representatives(vectors,labels,centers,k,config['variant'])
            add(name,k,indices,time.perf_counter()-start+clustering_time,fallback)
            real_reps,_=representatives(vectors,labels,centers,len(np.unique(labels)),config['variant'])
            result['methods'][name+f'/k{k}']['representative_by_cluster']={str(int(labels[j])):j for j in real_reps}
        for name, config in grid['mmr']:
            start = time.perf_counter(); indices = mmr(vectors,k,config['weight'])
            add(name,k,indices,time.perf_counter()-start)
        for name, config in grid['candidate']:
            start = time.perf_counter()
            indices = candidate_select(candidate_sim,k,config['q'],config['weight'])
            add(name,k,indices,time.perf_counter()-start)
    add('full',0,list(range(n)))
    result['methods']['historical']={'predictions':predict(historical,ids)}
    result['literal']=matcher.predictions(windows)
    return result


def inputs_for_document(doc, base, results, concept_vectors, concept_index, concept_lengths):
    folder=results/'e5'
    with np.load(folder/'embeddings'/f'u64_{doc["id"]}.npz',allow_pickle=False) as f:
        vectors=f['vectors']
    with np.load(folder/'u64_s2'/f'{doc["id"]}.npz',allow_pickle=False) as f:
        scores=f['scores']; historical=f['historical']; ids=f['concept_ids'].tolist()
    candidates=base['candidate_orders']['max'][:200]
    if ids!=sorted(candidates):
        raise ValueError('Cached score candidates do not match frozen R1')
    top=[concept_index[c] for c in candidates[:50]]
    sims=vectors @ concept_vectors[top].T
    lengths=[concept_lengths[concept_index[c]] for c in ids]
    return vectors,scores,ids,sims,lengths,historical


def run(results, output, stage):
    protect_output(output,results)
    print('Verifying the P2 lock, inputs and P1 cache...',flush=True)
    validation=verify(results)
    ident=identity(stage)
    freeze=read(ROOT/'p2/freeze.json')
    with exclusive(output):
        if (output/'identity.json').exists():
            if read(output/'identity.json')!=ident:
                raise RuntimeError('P3 code/environment changed; preserve the previous output and use a NEW output directory')
        else:
            if any(p.name!='RUN.lock' for p in output.iterdir()):
                raise RuntimeError('Nonempty output without a matching P3 identity')
            save(output/'identity.json',ident)
        if not (output/'environment.json').exists():
            save(output/'environment.json',{'platform':platform.platform(),'python':sys.version,
                 'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'hostname':platform.node(),
                 'packages':ident.get('specification',{}).get('packages',{}),
                 'threads':{name:os.environ.get(name) for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                 'note':'First process environment; job logs and timing startup segments identify resumes'})
        save(output/'p2_verification.json',validation)
        if (output/'COMPLETE.json').exists():
            complete=read(output/'COMPLETE.json')
            if complete['fingerprint']!=ident['fingerprint']:
                raise RuntimeError('Completion identity mismatch')
            for name,expected in complete['output_sha256_raw'].items():
                if sha(output/name)!=expected: raise RuntimeError('Changed completed output: '+name)
            print('P3 ALREADY COMPLETE; verified saved outputs',flush=True)
            return
        docs,concepts,metadata,freq,manifest=load_inputs()
        if [d['id'] for d in docs]!=sorted(d['id'] for d in docs):
            raise ValueError('Development documents must be sorted')
        populations=read(ROOT/'p2/populations.json')
        if {d['id'] for d in docs}!=set(populations['E4']):
            raise ValueError('Development population differs from P2')
        all_docs=docs
        if stage=='smoke': docs=docs[:2]
        print(f'Preparing {len(docs)} documents; vocabulary {len(concepts)}',flush=True)
        index={c['concept_id']:i for i,c in enumerate(concepts)}
        base={r['id']:r for r in read(results/'e5/u64_base.json')}
        with np.load(results/'e5/embeddings/concepts.npz',allow_pickle=False) as f:cv=f['vectors']
        tokenizer_path=ROOT/'model_metadata/reranker/tokenizer.json'
        if sha(tokenizer_path)!=freeze['models']['scorer']['metadata_hashes']['tokenizer.json']:
            raise RuntimeError('Reranker tokenizer metadata changed')
        tokenizer=Tokenizer.from_file(str(tokenizer_path))
        concept_lengths=[len(e.ids) for e in tokenizer.encode_batch([c['text'] for c in concepts],add_special_tokens=False)]
        special=tokenizer.num_special_tokens_to_add(is_pair=True)
        matcher=LiteralMatcher(metadata)
        cache=output/'documents'; cache.mkdir(exist_ok=True)
        for i,d in enumerate(docs):
            target=cache/(d['id']+'.json')
            if target.exists():
                check_record(read(target),d['id'],ident['fingerprint'])
            else:
                if stage=='summarize': raise RuntimeError('Missing document checkpoint: '+d['id'])
                v,scores,ids,sims,cl,history=inputs_for_document(d,base[d['id']],results,cv,index,concept_lengths)
                wl=[len(e.ids) for e in tokenizer.encode_batch([w['text'] for w in d['windows']['64']],add_special_tokens=False)]
                # No labels or label counts are passed to any selector.
                record=process_document({'id':d['id'],'windows':d['windows']},v,scores,ids,sims,cl,wl,special,freeze,matcher,history)
                original=read(results/'e5/u64_s2'/f'{d["id"]}.json')['predictions']
                for reference in ('full','lead2','lead4','lead8'):
                    key='full' if reference=='full' else 'lead/k'+reference[4:]
                    if record['methods'][key]['predictions']!=original[reference+'_max']:
                        raise RuntimeError('Saved P1 reference ranking mismatch: '+d['id'])
                if record['methods']['historical']['predictions']!=original['historical']:
                    raise RuntimeError('Historical reference mismatch')
                record['fingerprint']=ident['fingerprint']
                save(target,seal(record))
            if i%25==0 or i==len(docs)-1:
                print(f'P3 checkpoints {i+1}/{len(docs)}',flush=True)
        if stage=='smoke':
            save(output/'SMOKE_PASS.json',{'status':'PASS','documents':len(docs),'gold_evaluated':False,
                  'P3_tuning_performed':False,'fingerprint':ident['fingerprint']})
            print('P3 SMOKE PASSED; no gold evaluation or tuning',flush=True)
            return
        if stage=='select':
            print('P3 selection checkpoints complete; summary pending',flush=True); return
        from p3_report import summarize
        records=[read(cache/(d['id']+'.json')) for d in all_docs]
        for d,r in zip(all_docs,records):check_record(r,d['id'],ident['fingerprint'])
        summarize(all_docs,records,freq,freeze,output,results,cv,index)
        files=list(cache.glob('*.json'))+list((output/'summary').glob('*'))
        save(output/'COMPLETE.json',{'status':'P3_PREDICTION_ANALYSIS_COMPLETE','fingerprint':ident['fingerprint'],
             'documents':len(docs),'test_read':False,'timing_profile_complete':False,
             'output_sha256_raw':{str(p.relative_to(output)).replace('\\','/'):sha(p) for p in files if p.is_file()}})
        print('P3 ANALYSIS COMPLETE; GPU timing is a separate step',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,default=ROOT/'results')
    p.add_argument('--output',type=Path)
    p.add_argument('--stage',choices=['all','select','summarize','smoke'],default='all')
    a=p.parse_args()
    folder=a.output or ROOT/'results'/('p3_smoke' if a.stage=='smoke' else 'p3')
    run(a.results_root.resolve(),folder.resolve(),a.stage)


if __name__=='__main__':main()
