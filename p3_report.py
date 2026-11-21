"""Frozen P3 tuning, band metrics, paired comparisons and diagnostics."""
import hashlib
from collections import defaultdict

import numpy as np

from p1lib import BANDS, read, save, csvout, belongs
from p3_core import grids
from p3_stats import GoldTable, doc_ratio, ols_effects, detectable_difference


def prediction_hits(table,records):
    output={key:table.hits([r['methods'][key]['predictions'] for r in records]) for key in records[0]['methods']}
    for label in ('full','lead2','lead4','lead8'):
        key='literal:'+label
        output[key]=table.hits([r['literal'][label]['predictions'] for r in records])
        output[key+':coverage']=table.hits([r['literal'][label]['matched_concepts'] for r in records])
    return output


def choose_winners(table,hits,freeze,records):
    grid=grids(freeze); mask=table.bands['pooled_tail'].mask
    chosen={}; rows=[]
    for family,configs in grid.items():
        # max keeps the first listed configuration on exact ties.
        chosen[family]=max(configs,key=lambda row:int(hits[row[0]+'/k4'][mask].sum()))[0]
        seen={}
        for name,_ in configs:
            selections=[r['methods'][name+'/k4']['selected'] for r in records]
            signature=hashlib.sha256(repr(selections).encode()).hexdigest()
            count=int(hits[name+'/k4'][mask].sum())
            rows.append({'family':family,'configuration':name,'k':4,'tail_hits':count,
                         'tail_positives':int(mask.sum()),'tail_recall':count/mask.sum(),
                         'chosen':name==chosen[family],'equivalent_selections_to':seen.get(signature,''),
                         'selection_signature_sha256':signature})
            seen.setdefault(signature,name)
    return chosen,rows


def method_specs(chosen,freeze):
    result=[]
    for k in (2,4,8):
        result.append(('lead',f'lead/k{k}',k))
        result.append(('random_mean',[f'random:{s}/k{k}' for s in freeze['selectors']['random']['seeds']],k))
        for family in ('mmr','cluster','candidate'): result.append((family,chosen[family]+f'/k{k}',k))
        if chosen['cluster']!='cluster:centroid_euclidean':
            result.append(('cluster_default',f'cluster:centroid_euclidean/k{k}',k))
    return result


def averaged_field(records,key,field):
    keys=key if isinstance(key,list) else [key]
    return np.asarray([np.mean([r['methods'][name][field] for name in keys]) for r in records])


def diagnostics(docs,records,table,specs,results,cv,index):
    proxy_by_doc=defaultdict(list)
    for row in read(results/'e5/gate1_instances.json'):
        if row['unit']==64:proxy_by_doc[row['document']].append(row)
    arrays={}; costs=[]
    for name,key,k in specs:
        for metric in ('duplication_share','unique_source_tokens','overlapping_pair','processed_source_tokens',
                       'reranker_pairs','native_pair_tokens','selector_seconds_cached_cpu','cluster_fallback'):
            values=averaged_field(records,key,metric)
            stats=doc_ratio(values,np.ones(len(docs)),table.weights)
            costs.append({'method':name,'configuration':';'.join(key) if isinstance(key,list) else key,
                          'k':k,'metric':metric,'mean':stats['fraction'],'ci_low':stats['ci_low'],'ci_high':stats['ci_high'],
                          'status':'Cached CPU selection only, not end-to-end inference timing' if metric=='selector_seconds_cached_cpu' else 'Measured from saved windows/selections'})
    for i,(d,record) in enumerate(zip(docs,records)):
        with np.load(results/'e5/embeddings'/f'u64_{d["id"]}.npz',allow_pickle=False) as f:v=f['vectors']
        for proxy in proxy_by_doc[d['id']]:
            bands=[b for b in BANDS if belongs(proxy['concept'],b,table.freq)]
            sim=None
            for name,key,k in specs:
                # Full input has no fitted k-clustering; only retention is defined there.
                keys=key if isinstance(key,list) else [key]
                fields={'matched':(float(proxy['matched']),1)}
                if proxy['matched']:
                    best=proxy['window']
                    retained=np.mean([best in record['methods'][j]['selected'] for j in keys])
                    fields['best_window_retained']=(float(retained),1)
                    if proxy['proxy']=='embedding':fields['R1_argmax_retained']=(float(retained),1)
                    if len(keys)==1 and keys[0].startswith('cluster:'):
                        item=record['methods'][keys[0]]
                        labels=np.asarray(record['clusters'][str(k)])
                        cluster=int(labels[best]); members=np.flatnonzero(labels==cluster)
                        sizes=np.bincount(labels,minlength=k)
                        rep=item['representative_by_cluster'][str(cluster)]
                        if sim is None:sim=v @ cv[index[proxy['concept']]]
                        ranked=members[np.argsort(-sim[members],kind='stable')]
                        fields.update({'minority_cluster':(float(len(members)<np.median(sizes)),1),
                                       'representative_hit':(float(best==rep),1),
                                       'representative_rank_1based':(int(np.flatnonzero(ranked==rep)[0])+1,1),
                                       'embedding_similarity_gap':(float(sim[best]-sim[rep]),1)})
                for band in bands:
                    for metric,(numer,denom) in fields.items():
                        id_=(name,k,proxy['proxy'],band,metric)
                        if id_ not in arrays:arrays[id_]=(np.zeros(len(docs)),np.zeros(len(docs)))
                        arrays[id_][0][i]+=numer; arrays[id_][1][i]+=denom
    rows=[]
    for (name,k,proxy,band,metric),(num,den) in arrays.items():
        rows.append({'method':name,'k':k,'proxy':proxy,'band':band,'metric':metric,
                     **doc_ratio(num,den,table.weights),'low_support':bool(den.sum()<50)})
    return rows,costs


def summarize(docs,records,freq,freeze,output,results,cv,index):
    folder=output/'summary'; folder.mkdir(exist_ok=True)
    print('P3 summary: selecting configurations using k4 pooled tail only',flush=True)
    table=GoldTable(docs,freq,freeze['uncertainty']['replicates'],freeze['uncertainty']['seed'])
    hits=prediction_hits(table,records)
    candidate_hits=table.hits([r['candidate_ids'] for r in records])
    csvout(folder/'candidate_recall.csv',[{'population':'E4=C=E2=E8','m':200,'band':band,
             **table.bands[band].metric(candidate_hits)} for band in BANDS])
    chosen,tuning=choose_winners(table,hits,freeze,records)
    save(folder/'chosen_configurations.json',{'chosen':chosen,'selection_budget':4,'selection_population':'E4',
         'metric':'pooled_tail_micro_recall_at5','tie_rule':'first frozen grid entry','test_read':False})
    csvout(folder/'tuning.csv',tuning)
    for k in (2,4,8):
        hits[f'random_mean/k{k}']=np.mean([hits[f'random:{seed}/k{k}'] for seed in freeze['selectors']['random']['seeds']],axis=0)
    specs=method_specs(chosen,freeze)
    # All attempted primary configurations are reported; only fixed winners get secondary comparisons.
    score_specs=[(family,config+'/k4',4,'tuning') for family,configs in grids(freeze).items() for config,_ in configs]
    for family,key,k in specs:
        score_specs.append((family,f'random_mean/k{k}' if isinstance(key,list) else key,k,'selected'))
    for k in (2,4,8):
        for seed in freeze['selectors']['random']['seeds']:
            score_specs.append((f'random_seed_{seed}',f'random:{seed}/k{k}',k,'seed'))
        score_specs.append(('literal',f'literal:lead{k}',k,'diagnostic'))
    score_specs += [('full','full',0,'reference'),('historical','historical',0,'reference'),('literal','literal:full',0,'diagnostic')]
    metrics=[]; cached={}
    for number,(family,key,k,role) in enumerate(score_specs):
        for band in BANDS:
            if (key,band) not in cached:cached[key,band]=table.bands[band].metric(hits[key])
            metrics.append({'family':family,'configuration':key,'k':k,'role':role,
                            'population':'E4' if k in (0,4) else f'C=E{k}','band':band,**cached[key,band]})
        if number%10==0:print(f'P3 band metrics {number+1}/{len(score_specs)}',flush=True)
    csvout(folder/'scores.csv',metrics)
    literal_coverage=[]
    for name in ('full','lead2','lead4','lead8'):
        for band in BANDS:
            literal_coverage.append({'input':name,'band':band,**table.bands[band].metric(hits['literal:'+name+':coverage'])})
    csvout(folder/'literal_match_coverage.csv',literal_coverage)
    paired=[]; power=[]; regressions=[]
    for k in (2,4,8):
        for family,config in chosen.items():
            key=config+f'/k{k}'
            for baseline in ('lead','random_mean'):
                other=baseline+f'/k{k}'
                for band in BANDS:
                    paired.append({'family':family,'configuration':config,'k':k,'baseline':baseline,'band':band,
                                   **table.bands[band].paired(hits[key],hits[other])})
                for secondary in (False,True):
                    for row in ols_effects(table,hits[key]-hits[other],secondary):
                        regressions.append({'family':family,'k':k,'baseline':baseline,
                                            'model':'exclusive_bands' if secondary else 'pooled_tail',**row})
                if k==4:
                    band=table.bands['pooled_tail']
                    num=table.document_totals(hits[key]-hits[other],band.mask)
                    power.append({'family':family,'baseline':baseline,**detectable_difference(num,band.den,len(docs))})
        families=list(chosen)
        for i,first in enumerate(families):
            for second in families[i+1:]:
                for band in BANDS:
                    paired.append({'family':first,'configuration':chosen[first],'k':k,'baseline':second,
                                   'band':band,**table.bands[band].paired(hits[chosen[first]+f'/k{k}'],hits[chosen[second]+f'/k{k}'])})
        print(f'P3 paired comparisons and adjusted diagnostics complete for k={k}',flush=True)
    csvout(folder/'paired_differences.csv',paired)
    csvout(folder/'frequency_effects.csv',regressions)
    save(folder/'detectability_assumptions.json',power)
    # Include every reported tuning setting in duplication and cost diagnostics at its tuning budget.
    diag_specs=list(specs)
    present={str(key) for _,key,_ in specs}
    for family,configs in grids(freeze).items():
        for config,_ in configs:
            key=config+'/k4'
            if key not in present:diag_specs.append((config,key,4))
    diag_specs.append(('full','full',0))
    print('P3 proxy retention, representatives, duplication and token accounting',flush=True)
    proxy,cost=diagnostics(docs,records,table,diag_specs,results,cv,index)
    csvout(folder/'proxy_diagnostics.csv',proxy)
    csvout(folder/'cost_and_duplication.csv',cost)
    seed_ranges=[]
    for k in (2,4,8):
        for band in BANDS:
            values=[cached[f'random:{seed}/k{k}',band]['recall_micro'] for seed in freeze['selectors']['random']['seeds']]
            values=[v for v in values if v is not None]
            seed_ranges.append({'k':k,'band':band,'minimum':min(values) if values else None,
                                'maximum':max(values) if values else None,'seeds':len(values)})
    csvout(folder/'random_seed_ranges.csv',seed_ranges)
    qualifying=[]
    for family in chosen:
        comparisons=[r for r in paired if r['family']==family and r['k']==4 and r['band']=='pooled_tail' and r['baseline'] in ('lead','random_mean')]
        if len(comparisons)==2 and all(r['ci_low'] is not None and r['ci_low']>0 for r in comparisons):qualifying.append(family)
    trigger=[{'method':r['method'],'k':r['k'],'duplication_share':r['mean']} for r in cost
             if r['metric']=='duplication_share' and r['k']>0 and r['mean']>.10]
    save(folder/'P4_review_inputs.json',{'outcome_A_numeric_criterion_met_by':qualifying,
         'decision':'A numerical criterion met; review evidence before test authorization' if qualifying else 'No A criterion; P4 must judge B versus C from diagnostics',
         'redundancy_followup_flags':trigger,'no_automatic_extra_experiments':True,'test_read':False,
         'interval_scope':'Exploratory dev; no correction for tuning or selection',
         'timing':'Cached replay is not end-to-end timing; see separate timing/ profile'})
    lines=['# P3 development selector comparison','',
           'All 7,201 concepts remain eligible. E5/S2, u=64, m=200 and max aggregation are unchanged. '
           f'All budgets share {len(docs)} eligible dev documents. Missing candidates remain misses. '
           'No test records were used. Intervals are exploratory and do not correct for selecting configurations.','',
           '| Method | k | Tail R@5 | 95% interval |','|---|---:|---:|---:|']
    for family,key,k in specs:
        metric=cached[f'random_mean/k{k}' if isinstance(key,list) else key,'pooled_tail']
        value=metric['recall_micro']; low=metric['micro_ci_low']; high=metric['micro_ci_high']
        lines.append(f'| {family} | {k} | {100*value:.2f}% | {100*low:.2f} to {100*high:.2f}% |' if value is not None else f'| {family} | {k} | NA | NA |')
    lines += ['','Chosen family settings: '+', '.join(f'{key} = {value}' for key,value in chosen.items())+'.','',
              'Outcome A numeric criterion: '+(', '.join(qualifying) if qualifying else 'none')+'. '
              'A P4 review still determines continuation; B/C is not decided mechanically from a proxy threshold.','',
              'See scores.csv for all bands and primary tuning settings; paired_differences.csv for matched-budget paired comparisons; '
              'frequency_effects.csv for adjusted descriptive effects; proxy_diagnostics.csv for retention and representative diagnostics; '
              'cost_and_duplication.csv for source/native tokens and cached selector costs; and the separate timing profile for live inference costs.','',
              'Literal matching is a separate diagnostic over the full vocabulary, not a selector competitor or exact-set accuracy. '
              'Full input is a reference, not an oracle. The historical prefix is capacity-limited and not exactly 512 content tokens.','']
    (folder/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
