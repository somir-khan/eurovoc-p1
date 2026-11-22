"""Per-document computation separated from labels, reporting and checkpoint I/O."""
import time
import numpy as np

from p3_core import predict,token_coverage,duplication
from confirmatory.core import (grid_names,k_center,largest_cluster,rcd,graphcluster,
                              pagerank,pgr_select,centrality_order)
from confirmatory.packing import companion_stream,joint_pack,prefix_exact
from confirmatory.reader import TextScores


def fixed_document(document,vectors,scores,ids,old,native,concept_text,freeze):
    windows=document['windows']['64']
    keep=['full','historical']
    for k in (2,4,8):
        keep += [f'{name}/k{k}' for name in ['lead','mmr:1','mmr:0.8','cluster:centroid_euclidean','candidate:10:uniform']]
        keep += [f'random:{s}/k{k}' for s in freeze['selectors']['random']['seeds']]
    methods={key:old['methods'][key] for key in keep}
    lengths=[len(e.ids) for e in native.encode_batch([w['text'] for w in windows],add_special_tokens=False)]
    cl=[len(e.ids) for e in native.encode_batch(concept_text,add_special_tokens=False)]
    special=native.num_special_tokens_to_add(is_pair=True)
    for k in (2,4,8):
        specs=[('k_center',lambda:k_center(vectors,k)),
               ('largest_cluster',lambda:largest_cluster(vectors,k,freeze))]
        specs += [(name,lambda w=w:rcd(vectors,k,w)) for name,w in grid_names()['rcd']]
        specs += [(name,lambda t=t:graphcluster(vectors,k,t)) for name,t in grid_names()['graphcluster']]
        for name,selector in specs:
            start=time.perf_counter()
            try:selected=selector()
            except Exception as error:
                raise RuntimeError(f'Dev {document["id"]}: registered selector {name}/k{k} failed; no replacement trial') from error
            elapsed=time.perf_counter()-start
            if len(selected)!=k or len(set(selected))!=k or selected!=sorted(selected):
                raise ValueError('Invalid fixed-window selection')
            methods[f'{name}/k{k}']={'predictions':predict(scores,ids,selected),'selected':selected,
                'selector_seconds_cached_cpu':elapsed,'reranker_pairs':k*len(ids),
                'native_pair_tokens':len(ids)*sum(lengths[i] for i in selected)+k*sum(cl)+special*k*len(ids),
                'duplication_share':duplication(vectors,selected),**token_coverage(windows,selected)}
    return {'id':document['id'],'methods':methods,'candidate_ids':ids,'literal':old['literal'],
            'centrality_order':centrality_order(vectors),'test_read':False}


def sentence_selections(sentence_doc,vectorizer,capacity):
    sentences=sentence_doc['sentences']
    start=time.perf_counter()
    matrix=vectorizer.transform([s['text'] for s in sentences])
    rank,similarity,iterations=pagerank(matrix)
    shared=time.perf_counter()-start
    rows={}
    for name,weight in grid_names()['pgr_sentence']:
        for k in (2,4,8):
            start=time.perf_counter()
            row=pgr_select(rank,similarity,[s['source_tokens'] for s in sentences],
                [s['native_tokens'] for s in sentences],64*k,capacity,weight)
            row['selector_seconds_cached_cpu']=shared+time.perf_counter()-start
            rows[f'{name}/k{k}']=row
    return rows,iterations


def sentence_document(sentence_doc,vectorizer,capacity,reader,concept_text,ids,native,score_path):
    selections,iterations=sentence_selections(sentence_doc,vectorizer,capacity)
    sentences=sentence_doc['sentences']
    needed=sorted({i for row in selections.values() for i in row['selected']})
    scorer=TextScores(reader,[sentences[i]['text'] for i in needed],concept_text,ids,native)
    methods={}
    for key,row in selections.items():
        texts=[sentences[i]['text'] for i in row['selected']]
        methods[key]={**row,**scorer.record(texts),
            'selected_character_spans':[[sentences[i]['char_start'],sentences[i]['char_end']] for i in row['selected']],
            'selected_source_spans':[[sentences[i]['source_start'],sentences[i]['source_end']] for i in row['selected']]}
    scorer.save(score_path)
    return {'id':sentence_doc['id'],'methods':methods,'pagerank_iterations':iterations,
            'candidate_ids':ids,'test_read':False}


def companion_inputs(document,sentence_doc,fixed,sentence_record,pgr_name,source,k):
    row=sentence_record['methods'][f'{pgr_name}/k{k}'];count=row['source_tokens']
    text='\n'.join(sentence_doc['sentences'][i]['text'] for i in row['selected'])
    windows=document['windows']['64']
    streams={'pgr':text,'centrality':companion_stream(source,windows,fixed['centrality_order'],count)}
    packed,audit=joint_pack(source,streams,count)
    # Frozen source spans can re-tokenize to fewer tokens in isolation. The H3
    # companion uses a separate, exactly matched pair; never add non-cluster evidence.
    selected=fixed['methods'][f'cluster:centroid_euclidean/k{k}']['selected']
    available=sum(len(source.encode(windows[i]['text'],add_special_tokens=False).ids) for i in selected)
    cluster_count=min(count,available)
    cluster_streams={'pgr_cluster':prefix_exact(source,text,cluster_count),
                     'cluster':companion_stream(source,windows,selected,cluster_count)}
    cluster_packed,cluster_audit=joint_pack(source,cluster_streams,cluster_count)
    cluster_audit['budget_reduction']=count-cluster_count
    packed.update(cluster_packed);audit['cluster_pair']=cluster_audit
    return packed,audit


def companion_document(document,sentence_doc,fixed,sentences,pgr_name,source,native,reader,concept_text,ids,score_path):
    units={};audits={}
    for k in (2,4,8):
        packed,audit=companion_inputs(document,sentence_doc,fixed,sentences,pgr_name,source,k)
        audits[str(k)]=audit
        for name,texts in packed.items():units[f'matched_{name}/k{k}']=texts
    scorer=TextScores(reader,[t for texts in units.values() for t in texts],concept_text,ids,native)
    methods={}
    for key,texts in units.items():
        audit=audits[key.split('/k')[1]]
        tokens=audit['cluster_pair']['tokens'] if key.startswith(('matched_cluster/','matched_pgr_cluster/')) else audit['tokens']
        methods[key]={**scorer.record(texts),'source_tokens':tokens}
    scorer.save(score_path)
    return {'id':document['id'],'methods':methods,'packing':audits,'candidate_ids':ids,'test_read':False}
