"""Resumable P1 candidate/full/lead check. No selectors or test split access."""
import argparse,gc,json,os,platform,re,time
from pathlib import Path
import numpy as np
from p1lib import ROOT,read,save,csvout,load_inputs,rank,aggregate,metric,contributions,bootstrap,check_run,run_fingerprint,BANDS

def arraysave(path,**arrays):
    tmp=path.with_suffix('.partial.npz');np.savez_compressed(tmp,**arrays);tmp.replace(path)

def embedding_stage(key,folder,docs,concepts,device,batch):
    from model_runtime import Reader
    cache=folder/'embeddings';cache.mkdir(exist_ok=True)
    required=[cache/'concepts.npz',cache/'historical.npz']+[cache/f'u{u}_{d["id"]}.npz' for u in (64,128,256) for d in docs]
    if all(p.exists() for p in required):return
    reader=Reader(key,device,batch)
    p=cache/'concepts.npz'
    if not p.exists():arraysave(p,vectors=reader.encode([c['text'] for c in concepts],allow_shorten=True))
    p=cache/'historical.npz'
    if not p.exists():
        pairs=[reader.historical_text(d['lead512_text']) for d in docs]
        arraysave(p,vectors=reader.encode([x[0] for x in pairs],allow_shorten=True))
        save(folder/'historical_token_counts.json',{d['id']:x[1] for d,x in zip(docs,pairs)})
    for u in (64,128,256):
        invalid=folder/f'invalid_u{u}_S1.json'
        if invalid.exists():continue
        for i,d in enumerate(docs):
            p=cache/f'u{u}_{d["id"]}.npz'
            if p.exists():continue
            try:v=reader.encode([w['text'] for w in d['windows'][str(u)]])
            except ValueError as e:
                save(invalid,{'reason':str(e),'document':d['id']});break
            arraysave(p,vectors=v)
            if i%25==0:print(key,'embedding',u,i+1,'/',len(docs),flush=True)
    segments=folder/'embedding_cost_segments';segments.mkdir(exist_ok=True)
    save(segments/f'{time.time_ns()}.json',reader.audit)
    del reader;gc.collect()
    import torch
    if torch.cuda.is_available():torch.cuda.empty_cache()

def base_predictions(sim,candidate_order,ids):
    cols=np.sort(candidate_order)  # restore ID order before score tie-breaking
    out={}
    for name,scores in [('full',sim),('lead2',sim[:2]),('lead4',sim[:4]),('lead8',sim[:8])]:
        for agg in ('max','top2'):
            ix=cols[rank(aggregate(scores[:,cols],agg))[:5]]
            out[name+'_'+agg]=[ids[i] for i in ix]
    return out

def candidate_stage(key,folder,docs,concepts,freq,manifest):
    if (folder/'candidate_recall.csv').exists() and all((folder/f'u{u}_candidate_choice.json').exists() or (folder/f'invalid_u{u}_S1.json').exists() for u in (64,128,256)):return
    ids=[c['concept_id'] for c in concepts];cv=np.load(folder/'embeddings/concepts.npz')['vectors']
    historical=np.load(folder/'embeddings/historical.npz')['vectors']
    common=set(manifest['common226']);rows=[]
    for u in (64,128,256):
        if (folder/f'invalid_u{u}_S1.json').exists():continue
        target=folder/f'u{u}_base.json'
        if not target.exists():
            data=[]
            for i,d in enumerate(docs):
                v=np.load(folder/'embeddings'/f'u{u}_{d["id"]}.npz')['vectors'];sim=v@cv.T
                entry={'id':d['id'],'candidate_orders':{},'predictions':{}}
                for variant,scores in [('max',sim.max(0)),('mean',sim.mean(0))]:
                    order=rank(scores)[:200];entry['candidate_orders'][variant]=[ids[c] for c in order]
                    for m in (50,100,200):
                        pred=base_predictions(sim,order[:m],ids)
                        cols=np.sort(order[:m]);hist=historical[i]@cv[cols].T
                        pred['historical']=[ids[c] for c in cols[rank(hist)[:5]]]
                        entry['predictions'][f'{variant}_{m}']=pred
                data.append(entry)
            save(target,data)
        data=read(target);selected=[i for i,d in enumerate(docs) if d['id'] in common]
        scores={}
        for population,ix in [('common226',selected),('E4',[i for i,d in enumerate(docs) if d['eligible'][f'u{u}_k4']])]:
            subdocs=[docs[i] for i in ix]
            for variant in ('max','mean'):
                for m in (50,100,200):
                    preds=[data[i]['candidate_orders'][variant][:m] for i in ix]
                    for band in BANDS:
                        protocol=read(ROOT/'protocol.json')
                        result=metric(subdocs,preds,band,freq,protocol['bootstrap_replicates'],protocol['seed'])
                        rows.append({'encoder':key,'unit':u,'population':population,'R1':variant,'m':m,'band':band,**result})
                        if population=='common226' and band=='all':scores[(variant,m)]=result['recall_micro']
        variant=max(('max','mean'),key=lambda x:scores[(x,200)])
        m=next(m for m in (50,100,200) if scores[(variant,m)]>=scores[(variant,200)]-.02-1e-12)
        save(folder/f'u{u}_candidate_choice.json',{'R1':variant,'m':m,'candidate_recall_at200':scores[(variant,200)],'population':'common226'})
    csvout(folder/'candidate_recall.csv',rows)

def s2_stage(key,folder,docs,concepts,device,batch):
    from model_runtime import Reader
    byid={c['concept_id']:c['text'] for c in concepts};reader=None
    for u in (64,128,256):
        if (folder/f'invalid_u{u}_S1.json').exists():continue
        choice=read(folder/f'u{u}_candidate_choice.json');base=read(folder/f'u{u}_base.json')
        sub=folder/f'u{u}_s2';sub.mkdir(exist_ok=True)
        invalid=folder/f'invalid_u{u}_S2.json'
        if invalid.exists():continue
        for i,(d,b) in enumerate(zip(docs,base)):
            p=sub/(d['id']+'.json')
            if p.exists():continue
            if reader is None:reader=Reader('reranker',device,batch)
            ids=sorted(b['candidate_orders'][choice['R1']][:choice['m']]);texts=[byid[c] for c in ids]
            try:
                start=time.perf_counter();old=reader.audit.copy()
                scores=reader.score_pairs([w['text'] for w in d['windows'][str(u)]],texts)
                h,counts=reader.score_historical(d['lead512_text'],texts)
                pred=base_predictions(scores,np.arange(len(ids)),ids);pred['historical']=[ids[c] for c in rank(h)[:5]]
                arraysave(sub/(d['id']+'.npz'),scores=scores,historical=h,concept_ids=np.array(ids))
                save(p,{'id':d['id'],'predictions':pred,'historical_token_counts':counts,
                        'cost':{k:reader.audit[k]-old[k] for k in reader.audit},'elapsed_seconds':time.perf_counter()-start})
            except ValueError as e:
                save(invalid,{'reason':str(e),'document':d['id']});break
            if i%10==0:print(key,'S2',u,i+1,'/',len(docs),flush=True)
    if reader is not None:del reader

def gate1(key,folder,docs,concepts,metadata,freq):
    if (folder/'gate1_instances.json').exists():return
    from sklearn.cluster import KMeans
    ids=[c['concept_id'] for c in concepts];lookup={c:i for i,c in enumerate(ids)}
    cv=np.load(folder/'embeddings/concepts.npz')['vectors'];output=[];chunkcounts=[]
    def norm(s):return ' '.join(s.casefold().split())
    for u in (64,128,256):
        if (folder/f'invalid_u{u}_S1.json').exists():continue
        for d in docs:
            if not d['eligible'][f'u{u}_k4']:continue
            ws=d['windows'][str(u)];v=np.load(folder/'embeddings'/f'u{u}_{d["id"]}.npz')['vectors']
            cluster=KMeans(n_clusters=4,n_init=10,random_state=20261117,algorithm='lloyd').fit(v)
            sizes=np.bincount(cluster.labels_,minlength=4);median=float(np.median(sizes))
            representatives={}
            for c in np.unique(cluster.labels_):
                members=np.where(cluster.labels_==c)[0]
                representatives[int(c)]=int(members[np.argmin(np.linalg.norm(v[members]-cluster.cluster_centers_[c],axis=1))])
            normtexts=[norm(w['text']) for w in ws]
            matched_chunks={'embedding':set(),'lexical':set()}
            for gold in d['gold']:
                sims=v@cv[lookup[gold]];best=int(np.argmax(sims));aliases=[norm(x) for x in metadata[gold]['prefLabel']+metadata[gold]['altLabel'] if x.strip()]
                lex=np.zeros(len(ws),dtype=int)
                for alias in aliases:
                    pattern=re.compile(r'(?<!\w)'+re.escape(alias)+r'(?!\w)')
                    for j,text in enumerate(normtexts):
                        if pattern.search(text):lex[j]=max(lex[j],len(alias))
                lexical=int(np.argmax(lex)) if lex.max()>0 else None
                for proxy,index in [('embedding',best),('lexical',lexical)]:
                    if index is None:
                        output.append({'encoder':key,'unit':u,'document':d['id'],'concept':gold,'proxy':proxy,'matched':False});continue
                    c=int(cluster.labels_[index]);rep=representatives[c];members=np.where(cluster.labels_==c)[0]
                    matched_chunks[proxy].add(index)
                    ranked=members[np.argsort(-sims[members],kind='stable')]
                    output.append({'encoder':key,'unit':u,'document':d['id'],'concept':gold,'proxy':proxy,'matched':True,
                                   'window':index,'start':ws[index]['start'],'end':ws[index]['end'],'beyond512':ws[index]['start']>=512,
                                   'crosses512':ws[index]['start']<512<ws[index]['end'],'minority_cluster':bool(sizes[c]<median),
                                   'representative_hit':rep==index,'representative_rank_by_gold_similarity':int(np.where(ranked==rep)[0][0])+1,
                                   'gold_similarity_gap':float(sims[index]-sims[rep]),'cluster_size':int(sizes[c]),'actual_clusters':len(representatives)})
            minority={j for j,c in enumerate(cluster.labels_) if sizes[c]<median}
            chunkcounts.append({'encoder':key,'unit':u,'document':d['id'],'minority_chunks':len(minority),
                                'minority_chunks_not_best_for_any_gold_by_either_proxy':len(minority-(matched_chunks['embedding']|matched_chunks['lexical'])),
                                'all_chunks':len(ws),'actual_clusters':len(representatives)})
    save(folder/'gate1_instances.json',output)
    save(folder/'gate1_chunk_counts.json',chunkcounts)

def summarize(key,folder,docs,freq,manifest,only_s1=False):
    protocol=read(ROOT/'protocol.json');common=set(manifest['common226']);ix=[i for i,d in enumerate(docs) if d['id'] in common]
    common_docs=[docs[i] for i in ix];rows=[];choices=[];differences=[]
    for u in (64,128,256):
        if (folder/f'invalid_u{u}_S1.json').exists():continue
        candidate=read(folder/f'u{u}_candidate_choice.json');base=read(folder/f'u{u}_base.json')
        for scorer in (('S1',) if only_s1 else ('S1','S2')):
            if (folder/f'invalid_u{u}_{scorer}.json').exists():continue
            if scorer=='S1':preds=[b['predictions'][f'{candidate["R1"]}_{candidate["m"]}'] for b in base]
            else:preds=[read(folder/f'u{u}_s2'/f'{d["id"]}.json')['predictions'] for d in docs]
            switches=[]
            for reference in ('full','lead4'):
                a,b=contributions(common_docs,[preds[i][reference+'_top2'] for i in ix],'pooled_tail',freq)
                old,_=contributions(common_docs,[preds[i][reference+'_max'] for i in ix],'pooled_tail',freq)
                ci=bootstrap(a,b,protocol['bootstrap_replicates'],protocol['seed'],other=old)
                switches.append(ci[0] is not None and ci[0]>0)
                differences.append({'encoder':key,'unit':u,'scorer':scorer,'reference':reference,'population':'common226',
                                    'difference':float((a-old).sum()/b.sum()),'ci_low':ci[0],'ci_high':ci[1]})
            agg='top2' if all(switches) else 'max';scores={}
            for population,indices in [('common226',ix),('E4',[i for i,d in enumerate(docs) if d['eligible'][f'u{u}_k4']])]:
                ds=[docs[i] for i in indices]
                for reference in ('full','lead4','historical'):
                    ps=[preds[i][reference if reference=='historical' else reference+'_'+agg] for i in indices]
                    for band in BANDS:
                        result=metric(ds,ps,band,freq,protocol['bootstrap_replicates'],protocol['seed'])
                        rows.append({'encoder':key,'unit':u,'scorer':scorer,'R1':candidate['R1'],'m':candidate['m'],'aggregator':agg,'population':population,'reference':reference,'band':band,**result})
                        if population=='common226' and band=='pooled_tail':scores[reference]=result['recall_micro']
                # Gate 2 uses paired document differences, not overlap of marginal intervals.
                for band in BANDS:
                    new,den=contributions(ds,[preds[i]['full_'+agg] for i in indices],band,freq)
                    old,_=contributions(ds,[preds[i]['historical'] for i in indices],band,freq)
                    ci=bootstrap(new,den,protocol['bootstrap_replicates'],protocol['seed'],other=old)
                    differences.append({'encoder':key,'unit':u,'scorer':scorer,'reference':'full_minus_historical_'+band,'population':population,
                                        'difference':float((new-old).sum()/den.sum()) if den.sum() else None,'ci_low':ci[0],'ci_high':ci[1]})
            choices.append({'encoder':key,'unit':u,'scorer':scorer,'aggregator':agg,**candidate,'full_tail':scores['full'],'lead4_tail':scores['lead4'],
                            'selection_score':(scores['full']+scores['lead4'])/2})
    csvout(folder/'reader_scores.csv',rows);csvout(folder/'paired_differences.csv',differences);save(folder/'choices.json',choices)

def smoke(key,device,batch):
    from model_runtime import Reader
    docs,concepts,metadata,freq,manifest=load_inputs();reader=Reader(key,device,batch)
    texts=[w['text'] for w in docs[0]['windows']['128'][:2]]
    start=time.perf_counter()
    if key=='reranker':
        result=reader.score_pairs(texts,[c['text'] for c in concepts[:8]])
        historical,historical_counts=reader.score_historical(docs[0]['lead512_text'],[c['text'] for c in concepts[:8]])
        assert historical.shape==(8,) and np.isfinite(historical).all()
    else:
        a=reader.encode(texts);b=reader.encode([c['text'] for c in concepts[:8]],allow_shorten=True);result=a@b.T
        assert np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
    assert result.shape==(2,8) and np.isfinite(result).all()
    # No gold-label evaluation: this is a technical timing/inference smoke test only.
    save(ROOT/'results'/f'smoke_{key}_{device}.json',{'shape':list(result.shape),'finite':True,'seconds':time.perf_counter()-start,'audit':reader.audit,
                                                  'run_fingerprint':run_fingerprint(),
                                                  'historical_counts':historical_counts if key=='reranker' else None,
                                                  'device':device,'model_revision':reader.spec['revision'],'not_a_p1_result':True})
    print('SMOKE PASSED',key,device,reader.audit,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--encoder',choices=['bge','e5','mpnet','reranker'],default='bge')
    p.add_argument('--stage',choices=['all','s1','s2','summarize','smoke'],default='all');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--batch-size',type=int,default=32)
    a=p.parse_args()
    if a.stage=='smoke':smoke(a.encoder,a.device,a.batch_size);return
    if a.device!='cuda':raise RuntimeError('Full P1 requires explicit GPU allocation; CPU supported only for smoke')
    assert a.encoder!='reranker'
    docs,concepts,metadata,freq,manifest=load_inputs();folder=ROOT/'results'/a.encoder;check_run(folder)
    import torch,psutil,importlib.metadata
    save(folder/'environment.json',{'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                  'packages':{n:importlib.metadata.version(n) for n in ['torch','transformers','numpy','tokenizers','scikit-learn','huggingface-hub']},
                                  'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'protocol':read(ROOT/'protocol.json')})
    if a.stage in ('all','s1'):
        embedding_stage(a.encoder,folder,docs,concepts,a.device,a.batch_size)
        candidate_stage(a.encoder,folder,docs,concepts,freq,manifest)
        gate1(a.encoder,folder,docs,concepts,metadata,freq)
        summarize(a.encoder,folder,docs,freq,manifest,only_s1=True)
    if a.stage in ('all','s2'):s2_stage(a.encoder,folder,docs,concepts,a.device,a.batch_size)
    if a.stage in ('all','s2','summarize'):
        summarize(a.encoder,folder,docs,freq,manifest)
        cost={'embedding_segments':[], 'S2_documents':0,'S2_pairs':0,'S2_concept_shortened_pairs':0,'S2_measured_seconds':0.0}
        if (folder/'embedding_cost_segments').exists():cost['embedding_segments']=[read(p) for p in (folder/'embedding_cost_segments').glob('*.json')]
        for u in (64,128,256):
            for path in (folder/f'u{u}_s2').glob('*.json'):
                rec=read(path);cost['S2_documents']+=1;cost['S2_pairs']+=rec['cost']['pairs']
                cost['S2_concept_shortened_pairs']+=rec['cost']['shortened_concept_pairs'];cost['S2_measured_seconds']+=rec['elapsed_seconds']
        cost['note']='P1 screening cost only, with shared encoding counted separately. Not a selector efficiency comparison. Model loading and interrupted unsaved work are not included.'
        save(folder/'cost_summary.json',cost)
        save(folder/'COMPLETE.json',{'P1_encoder_complete':True,'rss_bytes':psutil.Process().memory_info().rss,
                                     'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})
    print('DONE',a.encoder,a.stage,flush=True)
if __name__=='__main__':main()
