"""Live cost profile on the P4 hash-selected development sample; CUDA only."""
import argparse
import hashlib
import importlib.metadata
import time
from pathlib import Path
import numpy as np

from p1lib import ROOT,read,save,sha,csvout
from p3_core import predict,random_order
from profile_p3 import select_one
from run_p3 import exclusive,canonical_hash,seal,check_record
from run_confirmatory import cached,merge_records
from confirmatory.io import identity,verified_sources,verify_outputs,output_hashes
from confirmatory.core import k_center,largest_cluster,rcd,graphcluster,pagerank,pgr_select,centrality_order
from confirmatory.report import specs
from confirmatory.packing import companion_stream,joint_pack,prefix_exact
from confirmatory.reader import strict_score


def sample_ids(docs,limit=64):
    return sorted([d['id'] for d in docs],key=lambda x:hashlib.sha256(('20261117|'+x).encode()).hexdigest())[:limit]


def timing_specs(chosen,seeds,smoke=False):
    if smoke:return [('lead','lead/k4',4),('pgr_sentence','pgr:0.4/k4',4),('matched_pgr','matched_pgr/k4',4)]
    result=[]
    for family,keys,k in specs(chosen,seeds):
        for key in keys if isinstance(keys,list) else [keys]:result.append((family,key,k))
    for k in (2,4,8):
        result.extend((f'matched_{name}',f'matched_{name}/k{k}',k) for name in ('pgr','centrality','cluster','pgr_cluster'))
    result.append(('full','full',0))
    return result


def live_sentence_units(text,nlp,source,native,vectorizer,capacity,k,weight):
    texts=[s.text.strip() for s in nlp(text).sents if s.text.strip()]
    lengths=[len(e.ids) for e in source.encode_batch(texts,add_special_tokens=False)]
    native_lengths=[len(e.ids) for e in native.encode_batch(texts,add_special_tokens=False)]
    rank,sim,_=pagerank(vectorizer.transform(texts))
    selected=pgr_select(rank,sim,lengths,native_lengths,64*k,capacity,weight)
    return [texts[i] for i in selected['selected']],selected


def select_units(key,k,doc,vectors,candidate_sim,data,nlp,pgr_name):
    windows=doc['windows']['64'];name=key.split('/')[0]
    if name.startswith('pgr:') or name.startswith('matched_'):
        weight=float(name.split(':')[1]) if name.startswith('pgr:') else float(pgr_name.split(':')[1])
        sentence_texts,row=live_sentence_units(data['sentences'][doc['id']]['text'],nlp,data['source'],data['native'],
            data['tfidf'],data['manifest']['universal_sentence_capacity'],k,weight)
        if name.startswith('pgr:'):return sentence_texts,row['selected']
        cluster=select_one(f'cluster:centroid_euclidean/k{k}',k,doc['id'],vectors,candidate_sim,data['freeze'])
        count=row['source_tokens']
        source=data['source'];pgr_text='\n'.join(sentence_texts)
        if name in ('matched_cluster','matched_pgr_cluster'):
            available=sum(len(source.encode(windows[i]['text'],add_special_tokens=False).ids) for i in cluster)
            count=min(count,available)
            streams={'pgr_cluster':prefix_exact(source,pgr_text,count),
                     'cluster':companion_stream(source,windows,cluster,count)}
        else:
            streams={'pgr':pgr_text,'centrality':companion_stream(source,windows,centrality_order(vectors),count)}
        packed,_=joint_pack(source,streams,count)
        return packed[name.removeprefix('matched_')],None
    if name=='k_center':indices=k_center(vectors,k)
    elif name=='largest_cluster':indices=largest_cluster(vectors,k,data['freeze'])
    elif name.startswith('rcd:'):indices=rcd(vectors,k,tuple(map(int,name.split(':')[1])))
    elif name.startswith('graphcluster:'):indices=graphcluster(vectors,k,float(name.split(':')[1]))
    else:indices=select_one(key,k,doc['id'],vectors,candidate_sim,data['freeze'])
    return [windows[i]['text'] for i in indices],indices


def profile(p1,p3,output,smoke=False):
    from model_runtime import Reader
    from prepare_confirmatory import segmenter,model_hashes
    import torch,psutil
    if not torch.cuda.is_available():raise RuntimeError('Live timing requires allocated CUDA hardware')
    data=verified_sources(p1,p3);ident=identity('smoke' if smoke else 'all','cuda')
    if read(output/'identity.json')!=ident:raise RuntimeError('Prediction and timing identities differ')
    if smoke:
        passed=read(output/'SMOKE_PASS.json')
        if passed['fingerprint']!=ident['fingerprint']:raise RuntimeError('Wrong smoke identity')
        chosen={'pgr_sentence':'pgr:0.4'};ids=[data['docs'][0]['id']]
    else:
        complete=read(output/'COMPLETE.json');verify_outputs(output,complete)
        chosen=read(output/'DEV_SELECTION.json')['chosen'];ids=sample_ids(data['docs'])
    selected_docs={d['id']:d for d in data['docs']}
    systems=timing_specs(chosen,data['freeze']['selectors']['random']['seeds'],smoke)
    repetitions=1 if smoke else 3
    spec={'prediction_fingerprint':ident['fingerprint'],'document_ids':ids,'repetitions':repetitions,
        'sample_rule':'SHA256(20261117|document_id), first 64 dev E4 IDs',
        'method_order_seed':20261117,'systems':[list(row) for row in systems],'gpu':torch.cuda.get_device_name(0),
        'batch_size':32,'test_read':False,'scope':'smoke' if smoke else 'P4 dev timing'}
    fingerprint=canonical_hash(spec);folder=output/'timing'
    with exclusive(output):
        folder.mkdir(exist_ok=True);(folder/'documents').mkdir(exist_ok=True)
        if (folder/'identity.json').exists():
            if read(folder/'identity.json')!=spec:raise RuntimeError('Timing hardware, sample or settings changed')
        else:save(folder/'identity.json',spec)
        if (folder/'COMPLETE.json').exists():
            complete=read(folder/'COMPLETE.json')
            if complete['fingerprint']!=fingerprint:raise RuntimeError('Timing completion identity mismatch')
            verify_outputs(folder,complete)
            print('CONFIRMATORY DEV TIMING ALREADY COMPLETE',flush=True);return
        pending=[i for i in ids if not (folder/'documents'/f'{i}.json').exists()]
        if pending:
            start=time.perf_counter();encoder=Reader('e5','cuda',32);reader=Reader('reranker','cuda',32);nlp=segmenter()
            if model_hashes()!=data['manifest']['language_model_sha256_raw']:
                raise RuntimeError('Sentence segmenter model differs from prepared bundle')
            torch.cuda.synchronize();loading=time.perf_counter()-start
            start=time.perf_counter();cv=encoder.encode([c['text'] for c in data['concepts']],allow_shorten=True)
            torch.cuda.synchronize();concept_seconds=time.perf_counter()-start
            lookup={c['concept_id']:j for j,c in enumerate(data['concepts'])}
            all_ids=[c['concept_id'] for c in data['concepts']]
            base={r['id']:r for r in read(p1/'e5/u64_base.json')}
            example=selected_docs[pending[0]]['windows']['64'][0]['text']
            encoder.encode([example]);strict_score(reader,[example],[data['concepts'][0]['text']]);nlp(example)
            save(folder/f'startup_{time.time_ns()}.json',{'model_loading_seconds':loading,
                'once_per_process_concept_embedding_seconds':concept_seconds,'warmup_repetitions':1,'test_read':False})
            for number,identifier in enumerate(pending):
                doc=selected_docs[identifier]
                fixed=cached(output/'fixed',identifier,ident['fingerprint'])
                sent=cached(output/'sentences',identifier,ident['fingerprint'])
                comp=cached(output/'companions',identifier,ident['fingerprint'])
                record=merge_records(fixed,sent,comp)
                saved_units={}
                for phase,phase_record in (('sentences',sent),('companions',comp)):
                    with np.load(output/'scores'/f'{phase}_{identifier}.npz',allow_pickle=False) as cache:
                        texts=cache['texts'].tolist()
                    for key,item in phase_record['methods'].items():
                        saved_units[key]=[texts[j] for j in item['score_rows']]
                candidate_ids=fixed['candidate_ids'];concept_text=[data['concepts'][lookup[c]]['text'] for c in candidate_ids]
                native_concepts=[len(e.ids) for e in data['native'].encode_batch(concept_text,add_special_tokens=False)]
                special=data['native'].num_special_tokens_to_add(is_pair=True);rows=[]
                for repetition in range(repetitions):
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                    vectors=encoder.encode([w['text'] for w in doc['windows']['64']])
                    torch.cuda.synchronize();embedding_seconds=time.perf_counter()-start;embedding_peak=torch.cuda.max_memory_allocated()
                    start=time.perf_counter();similarities=vectors@cv.T
                    live_order=np.argsort(-similarities.max(axis=0),kind='stable')[:200]
                    frozen_order=base[identifier]['candidate_orders']['max'][:200]
                    candidate_sim=similarities[:,[lookup[c] for c in frozen_order[:50]]]
                    retrieval_seconds=time.perf_counter()-start
                    live_candidates=[all_ids[j] for j in live_order]
                    for position in random_order(identifier,len(systems),20261117+repetition):
                        family,key,k=systems[int(position)]
                        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                        units,indices=select_units(key,k,{'id':identifier,'windows':doc['windows']},vectors,candidate_sim,data,nlp,chosen['pgr_sentence'])
                        torch.cuda.synchronize();selection_seconds=time.perf_counter()-start
                        start=time.perf_counter();scores=strict_score(reader,units,concept_text)
                        torch.cuda.synchronize();score_seconds=time.perf_counter()-start
                        start=time.perf_counter();pred=predict(scores,candidate_ids,list(range(len(units)))) if units else []
                        aggregate_seconds=time.perf_counter()-start
                        expected=record['methods'][key]
                        expected_units=saved_units[key] if key in saved_units else [doc['windows']['64'][j]['text'] for j in expected['selected']]
                        source_count=sum(len(e.ids) for e in data['source'].encode_batch(units,add_special_tokens=False)) if units else 0
                        native_count=sum(len(e.ids) for e in data['native'].encode_batch(units,add_special_tokens=False)) if units else 0
                        rows.append({'document':identifier,'family':family,'configuration':key,'k':k,'repeat':repetition,
                            'shared_embedding_seconds':embedding_seconds,'shared_candidate_seconds':retrieval_seconds,
                            'selection_seconds':selection_seconds,'reranking_seconds':score_seconds,'aggregation_seconds':aggregate_seconds,
                            'end_to_end_warm_seconds':embedding_seconds+retrieval_seconds+selection_seconds+score_seconds+aggregate_seconds,
                            'peak_gpu_allocated_bytes':max(embedding_peak,torch.cuda.max_memory_allocated()),
                            'rss_bytes':psutil.Process().memory_info().rss,'reranker_pairs':len(units)*200,
                            'actual_retokenized_source_tokens':source_count,
                            'native_pair_tokens':200*native_count+len(units)*sum(native_concepts)+special*len(units)*200,
                            'live_selection_matches_saved':units==expected_units,
                            'live_top200_matches_frozen':live_candidates==frozen_order,
                            'live_predictions_match_saved':pred==expected['predictions']})
                save(folder/'documents'/f'{identifier}.json',seal({'id':identifier,'fingerprint':fingerprint,'rows':rows}))
                print(f'Live dev timing checkpoints {number+1}/{len(pending)} pending documents',flush=True)
        rows=[]
        for identifier in ids:
            item=read(folder/'documents'/f'{identifier}.json');check_record(item,identifier,fingerprint);rows.extend(item['rows'])
        csvout(folder/'measurements.csv',rows)
        groups={}
        for row in rows:groups.setdefault((row['family'],row['k']),[]).append(row)
        summary=[]
        for (family,k),group in groups.items():
            values=np.asarray([r['end_to_end_warm_seconds'] for r in group])
            summary.append({'family':family,'k':k,'documents':len(ids),'measurements':len(group),
                'mean_seconds':float(values.mean()),'median_seconds':float(np.median(values)),
                'p10_seconds':float(np.quantile(values,.1)),'p90_seconds':float(np.quantile(values,.9)),
                'max_gpu_bytes':max(r['peak_gpu_allocated_bytes'] for r in group),
                'selection_drift':sum(not r['live_selection_matches_saved'] for r in group),
                'candidate_drift':sum(not r['live_top200_matches_frozen'] for r in group),
                'prediction_drift':sum(not r['live_predictions_match_saved'] for r in group)})
        csvout(folder/'summary.csv',summary)
        files=output_hashes(folder,['documents'])
        files.update({p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='COMPLETE.json'})
        save(folder/'COMPLETE.json',{'status':'TIMING_SMOKE_PASS' if smoke else 'CONFIRMATORY_DEV_TIMING_COMPLETE',
            'fingerprint':fingerprint,'documents':len(ids),'measurements':len(rows),'test_read':False,
            'numerical_drift_flag':any(r['selection_drift'] or r['candidate_drift'] or r['prediction_drift'] for r in summary),
            'output_sha256_raw':files,'test_access_authorized':False})
        print('CONFIRMATORY TIMING SMOKE PASSED' if smoke else 'CONFIRMATORY DEV TIMING COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,default=ROOT/'results')
    p.add_argument('--p3-root',type=Path,default=ROOT/'results/p3')
    p.add_argument('--output',type=Path,default=ROOT/'results/confirmatory_dev')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args();profile(a.results_root.resolve(),a.p3_root.resolve(),a.output.resolve(),a.smoke)
