"""Development-only calibration and descriptive reporting; no test claim is made."""
import hashlib
import numpy as np
from p1lib import BANDS,belongs,metric,contributions,csvout,save,sha
from p3_stats import bootstrap_weights
from confirmatory.core import grid_names


def predictions(records,key):
    return [r['methods'][key]['predictions'] for r in records]


def tail_hits(docs,records,key,freq):
    return sum(len(set(p)&{c for c in d['gold'] if belongs(c,'pooled_tail',freq)})
               for d,p in zip(docs,predictions(records,key)))


def choose(docs,records,freq,include_pgr=True):
    chosen={};trials=[]
    denominator=sum(sum(belongs(c,'pooled_tail',freq) for c in d['gold']) for d in docs)
    for family,grid in grid_names().items():
        if family=='pgr_sentence' and not include_pgr:continue
        hits=[tail_hits(docs,records,name+'/k4',freq) for name,_ in grid]
        selected=int(np.argmax(hits));chosen[family]=grid[selected][0]
        seen={}
        for (name,_),hit in zip(grid,hits):
            choices=[r['methods'][name+'/k4']['selected'] for r in records]
            sig=hashlib.sha256(repr(choices).encode()).hexdigest()
            trials.append({'family':family,'configuration':name,'tail_hits':hit,
                'tail_positives':denominator,'recall':hit/denominator if denominator else None,
                'selected':name==chosen[family],'equivalent_selection_to':seen.get(sig,''),
                'selection_sha256':sig,'scope':'dev E4, k4 only'})
            seen.setdefault(sig,name)
    return chosen,trials


def specs(chosen,seeds):
    names={'centrality':'mmr:1','mmr_diversity':'mmr:0.8','cluster':'cluster:centroid_euclidean',
           'candidate_informed':'candidate:10:uniform','lead':'lead',
           'k_center':'k_center','largest_cluster':'largest_cluster',**chosen}
    result=[]
    for k in (2,4,8):
        result.extend((name,f'{key}/k{k}',k) for name,key in names.items())
        result.append(('random_mean',[f'random:{seed}/k{k}' for seed in seeds],k))
    return result


def key_predictions(records,key):
    return [predictions(records,k) for k in key] if isinstance(key,list) else [predictions(records,key)]


def averaged_metric(docs,records,key,band,freq):
    values=[metric(docs,p,band,freq) for p in key_predictions(records,key)]
    result=dict(values[0])
    for name in ('hits','recall_micro','recall_macro'):
        result[name]=float(np.mean([v[name] for v in values])) if values[0][name] is not None else None
    return result


def h3_choice(docs,records,chosen,seeds,freq):
    permitted={'centrality','mmr_diversity','lead','random_mean','k_center','rcd',
               'graphcluster','largest_cluster','pgr_sentence'}
    candidates=[]
    for name,key,k in specs(chosen,seeds):
        if k==4 and name in permitted:
            candidates.append((name,averaged_metric(docs,records,key,'pooled_tail',freq)['recall_micro']))
    candidates.sort(key=lambda row:row[0])
    if any(score is None for _,score in candidates):raise ValueError('Undefined dev calibration score')
    return max(candidates,key=lambda row:row[1])[0]


def paired_interval(docs,records,new,old,freq,weights,alpha=.05):
    def totals(key):
        values=[contributions(docs,p,'pooled_tail',freq) for p in key_predictions(records,key)]
        return np.mean([v[0] for v in values],axis=0),values[0][1]
    a,den=totals(new);b,other_den=totals(old)
    if not np.array_equal(den,other_den):raise ValueError('Unpaired population')
    boot_den=weights@den;num=weights@(a-b)
    samples=np.divide(num,boot_den,out=np.full(len(weights),np.nan),where=boot_den!=0)
    valid=samples[np.isfinite(samples)]
    bounds=list(map(float,np.quantile(valid,[alpha/2,1-alpha/2],method='linear'))) if len(valid) else [None,None]
    return {'difference':float((a-b).sum()/den.sum()) if den.sum() else None,
            'ci_low':bounds[0],'ci_high':bounds[1],'confidence':1-alpha,'valid_replicates':len(valid),
            'scope':'Exploratory dev after calibration, not a confirmatory test result'}


def summarize(docs,records,freq,freeze,output,complete=True,reps=20000):
    folder=output/'summary';folder.mkdir(exist_ok=True)
    chosen,trials=choose(docs,records,freq,include_pgr=complete)
    csvout(folder/'dev_trials.csv',trials)
    seeds=freeze['selectors']['random']['seeds']
    systems=specs(chosen,seeds)
    systems += [('full','full',0),('historical','historical',0)]
    if complete:
        for k in (2,4,8):
            systems += [(f'matched_{name}',f'matched_{name}/k{k}',k) for name in ('pgr','centrality','cluster','pgr_cluster')]
    rows=[];cost=[]
    for family,key,k in systems:
        for band in BANDS:
            rows.append({'family':family,'configuration':';'.join(key) if isinstance(key,list) else key,
                         'k':k,'band':band,**averaged_metric(docs,records,key,band,freq)})
        keys=key if isinstance(key,list) else [key]
        for field in ('processed_source_tokens','unique_source_tokens','source_tokens','reranker_pairs',
                      'native_pair_tokens','duplication_share','selector_seconds_cached_cpu','unfilled_tokens',
                      'native_capacity_skipped','empty_selection'):
            if all(field in r['methods'][j] for r in records for j in keys):
                perdoc=[np.mean([r['methods'][j][field] for j in keys]) for r in records]
                cost.append({'family':family,'k':k,'field':field,'mean':float(np.mean(perdoc)),
                             'minimum':float(np.min(perdoc)),'maximum':float(np.max(perdoc)),
                             'timing_scope':'Cached CPU selection only; live timing separate'})
    csvout(folder/'scores.csv',rows);csvout(folder/'costs.csv',cost)
    choice={'chosen':chosen,'centrality_fixed':'mmr:1','primary_budget':4,'dev_documents':len(docs),
            'best_label_blind_control':h3_choice(docs,records,chosen,seeds,freq) if complete else None,
            'pgr_calibration_complete':complete,'test_read':False,'test_access_authorized':False}
    save(folder/'dev_selection.json',choice)
    comparisons=[]
    if complete:
        weights=bootstrap_weights(len(docs),reps,20261117)
        primary=[('lead','lead/k4'),('random_mean',[f'random:{s}/k4' for s in seeds])]
        for name,old in primary:
            comparisons.append({'comparison':'centrality-'+name,'family':'primary',
                                **paired_interval(docs,records,'mmr:1/k4',old,freq,weights)})
        keymap={name:key for name,key,k in systems if k==4}
        for name in ('cluster','candidate_informed','mmr_diversity','k_center','rcd','graphcluster','largest_cluster'):
            comparisons.append({'comparison':'centrality-'+name,'family':'secondary',
                **paired_interval(docs,records,'mmr:1/k4',keymap[name],freq,weights,.05/9)})
        comparisons.append({'comparison':'centrality-pgr_matched_payload','family':'secondary',
            **paired_interval(docs,records,'matched_centrality/k4','matched_pgr/k4',freq,weights,.05/9)})
        best=choice['best_label_blind_control']
        a,b=('matched_cluster/k4','matched_pgr_cluster/k4') if best=='pgr_sentence' else ('cluster:centroid_euclidean/k4',keymap[best])
        comparisons.append({'comparison':'cluster-'+best,'family':'secondary',
                            **paired_interval(docs,records,a,b,freq,weights,.05/9)})
        csvout(folder/'paired_tail_differences.csv',comparisons)
    save(folder/'analysis_scope.json',{'split':'dev','confirmatory_claims_allowed':False,
        'bootstrap_replicates':reps if complete else 0,'test_read':False,
        'macro_intervals':'Not calculated in dev calibration; macro point estimates supplied',
        'future_execution_lock_complete':False,'timing_complete':False})
    lines=['# Development comparator calibration','',
           'Development data only. Centrality remains fixed; new controls cannot replace it.',
           'These results do not constitute the held-out confirmatory experiment.','',
           '| System | k=4 pooled-tail recall@5 |','| --- | ---: |']
    for row in rows:
        if row['k']==4 and row['band']=='pooled_tail':
            value=row['recall_micro'];lines.append(f"| {row['family']} | {100*value:.3f}% |" if value is not None else f"| {row['family']} | undefined |")
    lines += ['',f"PGR calibration complete: {complete}.",
              'See dev_trials.csv for every fixed-grid trial and dev_selection.json for choices.',
              'Original clustering hypothesis remains in the study; no test-driven replacement is permitted.',
              'Live cost profiling and an explicit execution lock remain separate steps.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return choice
