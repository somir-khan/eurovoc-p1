"""Fixed P4 analysis. Called only after prediction sealing; no winner selection."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from p1lib import BANDS,belongs,csvout,save,read
from p3_stats import GoldTable,doc_ratio,ols_effects
from confirmatory.report import specs,paired_interval
from execution.engine import CHOICES


def system_specs(seeds):
    result=specs(CHOICES,seeds)+[('full','full',0),('historical','historical',0)]
    for k in (2,4,8):
        result += [(f'matched_{n}',f'matched_{n}/k{k}',k) for n in ('pgr','centrality','cluster','pgr_cluster')]
        result += [(f'random_seed_{s}',f'random:{s}/k{k}',k) for s in seeds]
        result += [('literal',f'literal:lead{k}',k)]
    return result+[('literal','literal:full',0)]


def claim_decisions(comparisons,other_h3):
    primary=[r for r in comparisons if r['family']=='primary']
    joint=len(primary)==2 and all(r['ci_low'] is not None and r['ci_low']>0 for r in primary)
    central=[r for r in comparisons if r['family']=='secondary' and r['comparison'].startswith('centrality-')]
    h3=next(r for r in comparisons if r['comparison']=='cluster-rcd')
    return dict(primary_joint_pass=joint,
        centrality_exceeds_entire_control_suite=joint and len(central)==8 and all(r['ci_low'] is not None and r['ci_low']>0 for r in central),
        original_H3_pass=joint and h3['ci_low'] is not None and h3['ci_low']>0 and any(x is not None and x>0 for x in other_h3),
        original_H3_control='rcd:110',original_H3_other_budget_differences=other_h3,
        secondary_formal_claims_allowed=joint,gate5='Unresolved; E5 only',new_method_claim=False,
        equivalence_or_noninferiority_claim=False,no_test_driven_reselection=True)


def paired(docs,records,freq,weights,seeds):
    keymap={f:k for f,k,n in specs(CHOICES,seeds) if n==4};rows=[]
    for family,names,alpha in [('primary',['lead','random_mean'],.05),
             ('secondary',['cluster','candidate_informed','mmr_diversity','k_center','rcd','graphcluster','largest_cluster'],.05/9)]:
        for name in names:
            rows.append(dict(comparison='centrality-'+name,family=family,
                **paired_interval(docs,records,'mmr:1/k4',keymap[name],freq,weights,alpha)))
    for name,new,old in [('centrality-pgr_matched_payload','matched_centrality/k4','matched_pgr/k4'),
                        ('cluster-rcd','cluster:centroid_euclidean/k4','rcd:110/k4')]:
        rows.append(dict(comparison=name,family='secondary',**paired_interval(docs,records,new,old,freq,weights,.05/9)))
    for row in rows:row['scope']='P4 prespecified estimand; interpretation gated by primary joint result'
    return rows


def report(docs,records,data,folder,cache=None,reps=20000,scope='authorized_test'):
    folder.mkdir(parents=True,exist_ok=True)
    if not docs:
        result={'status':'NO_ELIGIBLE_DOCUMENTS','primary_joint_pass':False,'scope':scope}
        save(folder/'decision.json',result);return result
    if [d['id'] for d in docs]!=sorted(d['id'] for d in docs) or [r['id'] for r in records]!=[d['id'] for d in docs]:
        raise ValueError('Analysis must use the complete sorted sealed population')
    if any(not all(d['eligible'].values()) for d in docs):raise ValueError('Population mismatch')
    freq=data['freq'];seeds=data['freeze']['selectors']['random']['seeds'];table=GoldTable(docs,freq,reps,20261117)
    def hits_for(key):
        if isinstance(key,list):return np.mean([hits_for(k) for k in key],axis=0)
        if key.startswith('literal:'):
            name=key.split(':')[1];return table.hits([r['literal'][name]['predictions'] for r in records])
        return table.hits([r['methods'][key]['predictions'] for r in records])
    systems=system_specs(seeds);hit_cache={};scores=[];costs=[]
    for index,(family,key,k) in enumerate(systems):
        name=';'.join(key) if isinstance(key,list) else key
        h=hits_for(key);hit_cache[name]=h
        for band in BANDS:
            scores.append(dict(family=family,configuration=name,k=k,population='E4=C=E2=E8',band=band,**table.bands[band].metric(h)))
        if not name.startswith('literal:'):
            keys=key if isinstance(key,list) else [key]
            for field in ('processed_source_tokens','unique_source_tokens','source_tokens','reranker_pairs','native_pair_tokens',
                          'duplication_share','unfilled_tokens','native_capacity_skipped','over_budget_sentence_count','empty_selection','cluster_fallback'):
                if all(field in r['methods'][j] for r in records for j in keys):
                    vals=np.array([np.mean([r['methods'][j][field] for j in keys]) for r in records])
                    costs.append(dict(family=family,k=k,field=field,mean=float(vals.mean()),minimum=float(vals.min()),maximum=float(vals.max())))
        if index%10==0:print(f'Frozen band analysis {index+1}/{len(systems)}',flush=True)
    csvout(folder/'scores.csv',scores);csvout(folder/'costs.csv',costs)
    save(folder/'geometry_and_packing.json',{'scope':'descriptive; no failed document excluded',
        'documents':[{'id':r['id'],'geometry':r.get('geometry'),
                      'packing':r.get('packing'),'pagerank_iterations':r.get('pagerank_iterations')} for r in records]})
    candidate=table.hits([r['candidate_ids'] for r in records])
    csvout(folder/'candidate_recall.csv',[dict(band=b,**table.bands[b].metric(candidate)) for b in BANDS])
    literal=[]
    for name in ('full','lead2','lead4','lead8'):
        h=table.hits([r['literal'][name]['matched_concepts'] for r in records])
        literal += [dict(input=name,band=b,**table.bands[b].metric(h)) for b in BANDS]
    csvout(folder/'literal_coverage.csv',literal)
    comparisons=paired(docs,records,freq,table.weights,seeds)
    csvout(folder/'paired_tail_differences.csv',comparisons)
    other=[paired_interval(docs,records,f'cluster:centroid_euclidean/k{k}',f'rcd:110/k{k}',freq,table.weights)['difference'] for k in (2,8)]
    decision=claim_decisions(comparisons,other)
    decision.update(status='ANALYSIS_COMPLETE',scope=scope,documents=len(docs),bootstrap_replicates=reps,
        bootstrap_seed=20261117,test_claims_allowed=scope=='authorized_test',
        feasibility_document_flag=len(docs)<1000,feasibility_tail_positive_flag=int(table.bands['pooled_tail'].den.sum())<50)
    save(folder/'decision.json',decision)
    ranges=[]
    for k in (2,4,8):
        for b in BANDS:
            vals=[r['recall_micro'] for r in scores if r['k']==k and r['band']==b and r['family'].startswith('random_seed_')]
            vals=[v for v in vals if v is not None]
            ranges.append(dict(k=k,band=b,minimum=min(vals) if vals else None,maximum=max(vals) if vals else None))
    csvout(folder/'random_seed_ranges.csv',ranges)
    regressions=[];differential=[]
    for k in (2,4,8):
        for family,new in [('centrality',f'mmr:1/k{k}'),('cluster',f'cluster:centroid_euclidean/k{k}')]:
            for baseline,old in [('lead',f'lead/k{k}'),('random',[f'random:{s}/k{k}' for s in seeds])]:
                delta=hits_for(new)-hits_for(old)
                if len(table.document):
                    for secondary in (False,True):
                        regressions += [dict(family=family,k=k,baseline=baseline,model='exclusive_bands' if secondary else 'pooled_tail',**r)
                                        for r in ols_effects(table,delta,secondary)]
                t=table.bands['pooled_tail'].estimates(delta);f=table.bands['frequent'].estimates(delta)
                samples=t[2]-f[2];valid=samples[np.isfinite(samples)]
                bounds=np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None]
                differential.append(dict(family=family,k=k,baseline=baseline,
                    tail_minus_frequent=t[0]-f[0] if t[0] is not None and f[0] is not None else None,
                    ci_low=bounds[0],ci_high=bounds[1],valid_replicates=len(valid),scope='descriptive'))
    csvout(folder/'adjusted_frequency_effects.csv',regressions);csvout(folder/'tail_minus_frequent.csv',differential)
    # Prespecified descriptive strata; no threshold learned from test outcomes.
    strata=[]
    groups={'tokens_1024_2047':[d['content_tokens']<2048 for d in docs],
            'tokens_2048_4095':[2048<=d['content_tokens']<4096 for d in docs],
            'tokens_4096_plus':[d['content_tokens']>=4096 for d in docs],
            'labels_0_5':[len(d['gold'])<=5 for d in docs],
            'labels_6_10':[6<=len(d['gold'])<=10 for d in docs],
            'labels_11_plus':[len(d['gold'])>10 for d in docs]}
    for group,mask in groups.items():
        for family,key,k in systems:
            if k!=4 or family.startswith('random_seed') or family=='literal':continue
            h=hits_for(key)
            for band in ('all','frequent','pooled_tail'):
                bt=table.bands[band];num=table.document_totals(h,bt.mask)*mask;den=bt.den*mask
                strata.append(dict(stratum=group,family=family,band=band,documents=int(sum(mask)),**doc_ratio(num,den,table.weights)))
    csvout(folder/'strata.csv',strata)
    overlap=[]
    for family,key,k in systems:
        if not k or isinstance(key,list) or not all('selected' in r['methods'].get(key,{}) for r in records) or key.startswith('pgr:'):continue
        for baseline in ('lead','mmr:1'):
            vals=[]
            for r in records:
                a=set(r['methods'][key]['selected']);b=set(r['methods'][f'{baseline}/k{k}']['selected'])
                vals.append(len(a&b)/len(a|b) if a|b else 1.)
            overlap.append(dict(family=family,k=k,baseline=baseline,**doc_ratio(vals,np.ones(len(docs)),table.weights)))
    csvout(folder/'selected_window_overlap.csv',overlap)
    if cache is not None:proxy_diagnostics(docs,records,data,table,cache,folder)
    save(folder/'analysis_scope.json',dict(scope=scope,full_vocabulary=7201,primary_k=4,chosen=CHOICES,
        no_tuning=True,diagnostics='descriptive; proxies are not adjudicated evidence',
        timing='Use sealed dev 64-document randomized three-repeat profile; combined prediction runtime is not per-method latency',
        zero_denominator_policy='undefined; valid replicates reported',macro='mean over positive labels present in each resampled population'))
    lines=['# Frozen P4 execution analysis','',f'Scope: {scope}; eligible documents: {len(docs)}.',
        'No tuning or winner replacement was performed. Candidate misses remain misses.','',
        f'Primary joint result: {decision["primary_joint_pass"]}.',
        f'Centrality exceeds all strong controls: {decision["centrality_exceeds_entire_control_suite"]}.',
        f'Original clustering H3: {decision["original_H3_pass"]}.','',
        'A failed interval criterion is inconclusive, not evidence of equivalence. No new-method, cross-reader or rare-specific mechanism claim follows automatically.',
        'See scores.csv, paired_tail_differences.csv, candidate_recall.csv, diagnostic files and the sealed execution limitations.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return decision


def proxy_diagnostics(docs,records,data,table,cache,folder):
    cv=np.load(cache/'concepts.npz',allow_pickle=False)['vectors'];index={c['concept_id']:i for i,c in enumerate(data['concepts'])}
    arrays={};instances=[]
    def add(key,i,num,den=1):
        if key not in arrays:arrays[key]=(np.zeros(len(docs)),np.zeros(len(docs)))
        arrays[key][0][i]+=num;arrays[key][1][i]+=den
    for i,(d,r) in enumerate(zip(docs,records)):
        with np.load(cache/'documents'/d['id']/'fixed.npz',allow_pickle=False) as z:v=z['vectors']
        for c in d['gold']:
            sims=v@cv[index[c]];emb=int(np.argmax(sims));lex=np.array([m.get(c,0) for m in r['literal_windows']])
            for proxy,best in [('embedding',emb),('lexical',int(np.argmax(lex)) if lex.max()>0 else None)]:
                instance=dict(document=d['id'],concept=c,proxy=proxy,matched=best is not None,window=best)
                if best is not None:instance.update(start=d['windows']['64'][best]['start'],beyond512=d['windows']['64'][best]['start']>=512)
                instances.append(instance)
                for band in BANDS:
                    if not belongs(c,band,data['freq']):continue
                    add(('all',0,proxy,band,'matched'),i,best is not None)
                    if best is None:continue
                    add(('all',0,proxy,band,'beyond512'),i,instance['beyond512'])
                    for k in (2,4,8):
                        for family,key,n in specs(CHOICES,data['freeze']['selectors']['random']['seeds']):
                            if n!=k or family=='pgr_sentence':continue
                            keys=key if isinstance(key,list) else [key]
                            add((family,k,proxy,band,'best_window_retained'),i,np.mean([best in r['methods'][j]['selected'] for j in keys]))
                        labels=np.asarray(r['clusters'][str(k)]);group=int(labels[best]);members=np.flatnonzero(labels==group)
                        sizes=np.bincount(labels,minlength=k);rep=r['methods'][f'cluster:centroid_euclidean/k{k}']['representative_by_cluster'][str(group)]
                        ranked=members[np.argsort(-sims[members],kind='stable')]
                        for metric,value in [('minority_cluster',len(members)<np.median(sizes)),('representative_hit',rep==best),
                            ('representative_rank_1based',int(np.flatnonzero(ranked==rep)[0])+1),('embedding_similarity_gap',float(sims[best]-sims[rep]))]:
                            add(('cluster',k,proxy,band,metric),i,value)
    csvout(folder/'proxy_instances.csv',instances)
    csvout(folder/'proxy_diagnostics.csv',[dict(method=m,k=k,proxy=p,band=b,metric=s,**doc_ratio(n,d,table.weights))
        for (m,k,p,b,s),(n,d) in arrays.items()])
