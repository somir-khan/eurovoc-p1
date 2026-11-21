"""Live A100 timing on a fixed 32-document sample; never tune using timings."""
import argparse
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from p1lib import ROOT, load_inputs, read, save, sha, csvout
from p3_core import mmr, random_order, fit_clusters, representatives, candidate_select
from p3_report import method_specs
from run_p3 import identity, exclusive, canonical_hash, seal, check_record


def select_one(key,k,document_id,vectors,candidate_sim,freeze):
    if key=='full':return list(range(len(vectors)))
    name=key.split('/')[0]
    if name=='lead':return list(range(k))
    if name.startswith('random:'):return sorted(map(int,random_order(document_id,len(vectors),int(name.split(':')[1]))[:k]))
    if name.startswith('mmr:'):return mmr(vectors,k,float(name.split(':')[1]))
    if name.startswith('cluster:'):
        labels,centers=fit_clusters(vectors,k,freeze)
        return representatives(vectors,labels,centers,k,name.split(':')[1])[0]
    _,q,weight=name.split(':')
    return candidate_select(candidate_sim,k,int(q),weight)


def profile_document(doc,record,base,concepts,cv,encoder,reranker,specs,freeze,sync,reset_peak,peak):
    """Time shared preparation once, charge it once to each separate hypothetical method."""
    texts=[w['text'] for w in doc['windows']['64']]
    ids=[c['concept_id'] for c in concepts]; lookup={c:i for i,c in enumerate(ids)}
    reset_peak(); sync(); start=time.perf_counter()
    vectors=encoder.encode(texts)
    sync(); embedding_seconds=time.perf_counter()-start; embedding_peak=peak()
    sync(); start=time.perf_counter()
    all_sim=vectors @ cv.T
    rank=np.argsort(-all_sim.max(axis=0),kind='stable')[:200]
    live_ids=[ids[i] for i in rank]
    frozen=base['candidate_orders']['max'][:200]
    candidate_sim=all_sim[:,[lookup[c] for c in frozen[:50]]]
    sync(); retrieval_seconds=time.perf_counter()-start
    concept_text=[concepts[lookup[c]]['text'] for c in record['candidate_ids']]
    rows=[]
    for family,keys,k in specs:
        for key in (keys if isinstance(keys,list) else [keys]):
            reset_peak(); sync(); start=time.perf_counter()
            selected=select_one(key,k,doc['id'],vectors,candidate_sim,freeze)
            sync(); selection_seconds=time.perf_counter()-start
            stored=record['methods'][key]['selected']
            # Score exactly the frozen windows; flag hardware-related selection drift explicitly.
            sync(); start=time.perf_counter()
            scores=reranker.score_pairs([texts[i] for i in stored],concept_text)
            sync(); scoring_seconds=time.perf_counter()-start
            if scores.shape!=(len(stored),200) or not np.isfinite(scores).all():raise RuntimeError('Bad live timing scores')
            start=time.perf_counter()
            np.argsort(-scores.max(axis=0),kind='stable')[:5]
            aggregation_seconds=time.perf_counter()-start
            rows.append({'document':doc['id'],'family':family,'configuration':key,'k':k,
                         'shared_embedding_seconds':embedding_seconds,'shared_candidate_seconds':retrieval_seconds,
                         'selection_seconds':selection_seconds,'reranking_seconds':scoring_seconds,
                         'aggregation_seconds':aggregation_seconds,
                         'end_to_end_warm_seconds':embedding_seconds+retrieval_seconds+selection_seconds+scoring_seconds+aggregation_seconds,
                         'peak_gpu_allocated_bytes':max(embedding_peak,peak()),
                         'reranker_pairs':len(stored)*200,
                         'native_pair_tokens':record['methods'][key]['native_pair_tokens'],
                         'live_selection_matches_frozen':selected==stored,
                         'live_top200_matches_frozen':live_ids==frozen})
    return rows


def profile(results,output,sample_size=32,batch=32,smoke=False):
    from p2.verify_freeze import verify
    verify(results)
    ident=identity('smoke' if smoke else 'all')
    if read(output/'identity.json')!=ident:raise RuntimeError('P3 identity mismatch; code/environment changed')
    if not smoke:
        complete=read(output/'COMPLETE.json')
        if complete['fingerprint']!=ident['fingerprint']:raise RuntimeError('Incomplete or changed P3 analysis')
        for name,expected in complete['output_sha256_raw'].items():
            if sha(output/name)!=expected:raise RuntimeError('Changed P3 result: '+name)
    import torch
    import psutil
    from model_runtime import Reader
    if not torch.cuda.is_available():raise RuntimeError('Timing requires an allocated GPU; cached prediction stage does not')
    freeze=read(ROOT/'p2/freeze.json')
    for package in ('torch','transformers'):
        if importlib.metadata.version(package)!=freeze['models']['p1_packages'][package]:
            raise RuntimeError(package+' differs from frozen P1 GPU environment')
    docs,concepts,metadata,freq,manifest=load_inputs()
    docs=docs[:1] if smoke else docs[:sample_size]
    chosen={} if smoke else read(output/'summary/chosen_configurations.json')['chosen']
    base={r['id']:r for r in read(results/'e5/u64_base.json')}
    specs=[('lead','lead/k4',4)] if smoke else method_specs(chosen,freeze)+[('full','full',0)]
    folder=output/('timing_smoke' if smoke else 'timing')
    timing_identity={'p3_fingerprint':ident['fingerprint'],'documents':[d['id'] for d in docs],
                     'chosen':chosen,'batch_size':batch,'repetitions':1,'selection':'First sorted IDs; descriptive timing sample, not a random population estimate',
                     'gpu':torch.cuda.get_device_name(0),'packages':{p:importlib.metadata.version(p) for p in ('torch','transformers','numpy','scikit-learn')}}
    fingerprint=canonical_hash(timing_identity)
    with exclusive(output):
        folder.mkdir(exist_ok=True)
        if (folder/'identity.json').exists() and read(folder/'identity.json')!=timing_identity:
            raise RuntimeError('Timing sample, hardware or configuration changed; preserve prior timing output')
        save(folder/'identity.json',timing_identity)
        checkpoints=folder/'documents';checkpoints.mkdir(exist_ok=True)
        pending=[d for d in docs if not (checkpoints/(d['id']+'.json')).exists()]
        if pending:
            print('Loading frozen E5 and reranker for live timing',flush=True)
            start=time.perf_counter();encoder=Reader('e5','cuda',batch);reranker=Reader('reranker','cuda',batch)
            torch.cuda.synchronize(); loading=time.perf_counter()-start
            start=time.perf_counter();cv=encoder.encode([c['text'] for c in concepts],allow_shorten=True)
            torch.cuda.synchronize();concept_seconds=time.perf_counter()-start
            # Warm-up is separate and excluded from per-document measurements.
            encoder.encode([pending[0]['windows']['64'][0]['text']])
            reranker.score_pairs([pending[0]['windows']['64'][0]['text']],[concepts[0]['text']])
            segment={'model_loading_seconds':loading,'once_per_process_concept_embedding_seconds':concept_seconds,
                     'concept_count':len(concepts),'gpu':torch.cuda.get_device_name(0),'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                     'note':'Startup costs reported separately, not hidden in warm per-document latency'}
            save(folder/(f'startup_{time.time_ns()}.json'),segment)
            for number,d in enumerate(pending):
                record=read(output/'documents'/f'{d["id"]}.json');check_record(record,d['id'],ident['fingerprint'])
                rows=profile_document({'id':d['id'],'windows':d['windows']},record,base[d['id']],concepts,cv,
                       encoder,reranker,specs,freeze,torch.cuda.synchronize,torch.cuda.reset_peak_memory_stats,torch.cuda.max_memory_allocated)
                save(checkpoints/(d['id']+'.json'),seal({'id':d['id'],'fingerprint':fingerprint,'rows':rows,
                        'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                        'rss_bytes_after_document':psutil.Process().memory_info().rss}))
                print(f'P3 live timing {number+1}/{len(pending)} pending documents',flush=True)
        rows=[]
        for d in docs:
            record=read(checkpoints/(d['id']+'.json'));check_record(record,d['id'],fingerprint);rows.extend(record['rows'])
        csvout(folder/'live_timing.csv',rows)
        groups={}
        for row in rows:groups.setdefault((row['family'],row['k']),[]).append(row)
        summary=[]
        for (family,k),group in groups.items():
            # Random has all five seeds per document; arithmetic mean preserves equal document weight.
            summary.append({'family':family,'k':k,'documents':len(docs),'measurements':len(group),
                            'mean_end_to_end_warm_seconds':float(np.mean([r['end_to_end_warm_seconds'] for r in group])),
                            'mean_shared_embedding_seconds':float(np.mean([r['shared_embedding_seconds'] for r in group])),
                            'mean_shared_candidate_seconds':float(np.mean([r['shared_candidate_seconds'] for r in group])),
                            'mean_selection_seconds':float(np.mean([r['selection_seconds'] for r in group])),
                            'mean_reranking_seconds':float(np.mean([r['reranking_seconds'] for r in group])),
                            'max_peak_gpu_allocated_bytes':max(r['peak_gpu_allocated_bytes'] for r in group),
                            'selection_mismatch_measurements':sum(not r['live_selection_matches_frozen'] for r in group),
                            'candidate_mismatch_measurements':sum(not r['live_top200_matches_frozen'] for r in group)})
        csvout(folder/'timing_summary.csv',summary)
        save(folder/'COMPLETE.json',{'status':'TIMING_SMOKE_PASS' if smoke else 'TIMING_PROFILE_COMPLETE',
             'fingerprint':fingerprint,'documents':len(docs),'measurement_rows':len(rows),
             'numerical_drift_flag':any(not r['live_selection_matches_frozen'] or not r['live_top200_matches_frozen'] for r in rows),
             'interpretation':'Warm inference plus selection on fixed sample; startup costs separate; not a representative full-population speed claim. Review any numerical-drift flags.',
             'test_read':False})
        print('P3 GPU TIMING SMOKE PASSED' if smoke else 'P3 TIMING PROFILE COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=ROOT/'results')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    profile(args.results_root.resolve(),(args.output or ROOT/'results'/('p3_smoke' if args.smoke else 'p3')).resolve(),smoke=args.smoke)
