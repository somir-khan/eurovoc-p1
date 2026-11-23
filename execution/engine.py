"""Frozen choices only. No tuning, labels, frequencies or test source access."""
import time
import numpy as np
from p1lib import rank
from p3_core import predict,token_coverage,duplication,fit_clusters,representatives
from profile_p3 import select_one
from confirmatory.core import k_center,largest_cluster,rcd,graphcluster,centrality_order,pagerank,pgr_select
from confirmatory.pipeline import companion_inputs
from confirmatory.reader import strict_score,TextScores

CHOICES={'rcd':'rcd:110','graphcluster':'graphcluster:0.9','pgr_sentence':'pgr:0.8'}


def fixed_selections(doc,vectors,candidate_sim,data):
    f=data['freeze'];rows={};clusters={}
    for k in (2,4,8):
        keys=['lead','mmr:1','mmr:0.8','cluster:centroid_euclidean','candidate:10:uniform']
        keys += [f'random:{s}' for s in f['selectors']['random']['seeds']]
        for key in keys:rows[f'{key}/k{k}']={'selected':select_one(f'{key}/k{k}',k,doc['id'],vectors,candidate_sim,f)}
        for key,indices in [('k_center',k_center(vectors,k)),('largest_cluster',largest_cluster(vectors,k,f)),
                            ('rcd:110',rcd(vectors,k,(1,1,0))),('graphcluster:0.9',graphcluster(vectors,k,.9))]:
            rows[f'{key}/k{k}']={'selected':indices}
        labels,centers=fit_clusters(vectors,k,f);clusters[str(k)]=labels.tolist()
        reps,_=representatives(vectors,labels,centers,len(np.unique(labels)),'centroid_euclidean')
        selected,fallback=representatives(vectors,labels,centers,k,'centroid_euclidean')
        if selected!=rows[f'cluster:centroid_euclidean/k{k}']['selected']:raise RuntimeError('Clustering replay changed within a document')
        rows[f'cluster:centroid_euclidean/k{k}']['cluster_fallback']=fallback
        rows[f'cluster:centroid_euclidean/k{k}']['representative_by_cluster']={str(int(labels[j])):j for j in reps}
    rows['full']={'selected':list(range(len(vectors)))}
    return dict(id=doc['id'],methods=rows,clusters=clusters,centrality_order=centrality_order(vectors),
        geometry={'zero_vectors':int(np.count_nonzero(np.linalg.norm(vectors,axis=1)==0)),
                  'zero_document_mean':bool(np.linalg.norm(vectors.mean(axis=0))==0),
                  'actual_clusters':{k:len(set(labels)) for k,labels in clusters.items()}})


def fixed_predictions(record,doc,vectors,scores,ids,native,concept_text):
    lengths=[len(e.ids) for e in native.encode_batch([w['text'] for w in doc['windows']['64']],add_special_tokens=False)]
    cl=[len(e.ids) for e in native.encode_batch(concept_text,add_special_tokens=False)]
    special=native.num_special_tokens_to_add(is_pair=True)
    for row in record['methods'].values():
        sel=row['selected']
        row.update(predictions=predict(scores,ids,sel),reranker_pairs=len(sel)*len(ids),
            native_pair_tokens=len(ids)*sum(lengths[i] for i in sel)+len(sel)*sum(cl)+len(sel)*len(ids)*special,
            duplication_share=duplication(vectors,sel),**token_coverage(doc['windows']['64'],sel))
    record['candidate_ids']=ids
    return record


def chosen_sentences(sentence_doc,data):
    s=sentence_doc['sentences'];rank_,sim,iterations=pagerank(data['tfidf'].transform([x['text'] for x in s]))
    return {'id':sentence_doc['id'],'pagerank_iterations':iterations,'methods':{
        f'pgr:0.8/k{k}':pgr_select(rank_,sim,[x['source_tokens'] for x in s],[x['native_tokens'] for x in s],64*k,data['capacity'],.8)
        for k in (2,4,8)}}


def predict_document(doc,sentence_doc,data,encoder,reader,cv,matcher,folder):
    start=time.perf_counter();concepts=data['concepts'];all_ids=[c['concept_id'] for c in concepts]
    v=encoder.encode([w['text'] for w in doc['windows']['64']]);sim=v@cv.T
    order=rank(sim.max(axis=0))[:200];columns=np.sort(order);ids=[all_ids[i] for i in columns]
    concept_text=[concepts[i]['text'] for i in columns]
    shared=time.perf_counter()-start
    fixed=fixed_selections(doc,v,sim[:,order[:50]],data)
    scores=strict_score(reader,[w['text'] for w in doc['windows']['64']],concept_text)
    fixed_predictions(fixed,doc,v,scores,ids,data['native'],concept_text)
    historical,counts=reader.score_historical(doc['lead512_text'],concept_text)
    fixed['methods']['historical']={'predictions':predict(historical,ids),'reranker_pairs':len(ids),'historical_counts':counts}
    fixed['literal']=matcher.predictions(doc['windows']['64'])
    fixed['literal_windows']=[matcher.match(w['text']) for w in doc['windows']['64']]
    fixed['candidate_order']=[all_ids[i] for i in order]
    sent=chosen_sentences(sentence_doc,data);units={};packing={}
    for key,row in sent['methods'].items():units[key]=[sentence_doc['sentences'][i]['text'] for i in row['selected']]
    for k in (2,4,8):
        packed,audit=companion_inputs(doc,sentence_doc,fixed,sent,'pgr:0.8',data['source'],k)
        packing[str(k)]=audit
        for name,texts in packed.items():units[f'matched_{name}/k{k}']=texts
    scorer=TextScores(reader,[t for texts in units.values() for t in texts],concept_text,ids,data['native'])
    for key,texts in units.items():
        meta=sent['methods'].get(key,{})
        fixed['methods'][key]={**meta,**scorer.record(texts),
            'source_tokens':sum(len(e.ids) for e in data['source'].encode_batch(texts,add_special_tokens=False)) if texts else 0}
    fixed['packing']=packing;fixed['pagerank_iterations']=sent['pagerank_iterations']
    fixed['content_tokens']=doc['content_tokens'];fixed['text_sha256']=doc['text_sha256']
    fixed['measured_shared_encoding_retrieval_seconds']=shared
    fixed['measured_combined_execution_seconds']=time.perf_counter()-start
    fixed['cost_scope']='Shared execution of all frozen arms; use sealed dev timing for per-method latency'
    # Save neural outputs before sealing this document. No gold is in these files.
    from run_p1 import arraysave
    arraysave(folder/'fixed.npz',vectors=v,scores=scores,historical=historical,concept_ids=np.asarray(ids))
    scorer.save(folder/'additional.npz')
    return fixed
