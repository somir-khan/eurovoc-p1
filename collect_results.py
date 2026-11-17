"""Collect completed P1 jobs; produce choices for P2 review, never a P2 lock."""
import csv,json
from collections import defaultdict
import numpy as np
from p1lib import ROOT,read,save,csvout,load_inputs,belongs,BANDS,bootstrap,sha
def main():
    docs,concepts,metadata,freq,manifest=load_inputs();protocol=read(ROOT/'protocol.json')
    choices=[];all_scores=[];candidate=[];paired=[];gate=[];identities=set()
    for key in ('bge','e5','mpnet'):
        folder=ROOT/'results'/key
        if not (folder/'COMPLETE.json').exists():raise RuntimeError('P1 not complete for '+key+'; do not select a winner from partial jobs.')
        identities.add(read(folder/'run_identity.json')['fingerprint']);choices.extend(read(folder/'choices.json'))
        for name,out in [('reader_scores.csv',all_scores),('candidate_recall.csv',candidate),('paired_differences.csv',paired)]:
            with (folder/name).open(encoding='utf-8') as f:out.extend(csv.DictReader(f))
        instances=read(folder/'gate1_instances.json')
        chunkcounts=read(folder/'gate1_chunk_counts.json')
        for u in (64,128,256):
            ds=[d for d in docs if d['eligible'][f'u{u}_k4']];index={d['id']:i for i,d in enumerate(ds)}
            numerator=np.zeros(len(ds),dtype=int);denominator=np.zeros(len(ds),dtype=int)
            for r in chunkcounts:
                if r['unit']==u:
                    i=index[r['document']];numerator[i]=r['minority_chunks_not_best_for_any_gold_by_either_proxy'];denominator[i]=r['minority_chunks']
            ci=bootstrap(numerator,denominator,protocol['bootstrap_replicates'],protocol['seed'])
            gate.append({'encoder':key,'unit':u,'population':'E4','proxy':'both','band':'all','metric':'minority_chunks_not_best_for_any_gold',
                         'numerator':int(numerator.sum()),'denominator':int(denominator.sum()),
                         'fraction':float(numerator.sum()/denominator.sum()) if denominator.sum() else None,'ci_low':ci[0],'ci_high':ci[1],
                         'low_support':int(denominator.sum())<50})
            for proxy in ('lexical','embedding'):
                for band in BANDS:
                    selected=[r for r in instances if r['unit']==u and r['proxy']==proxy and belongs(r['concept'],band,freq)]
                    if not selected:continue
                    for field in ('matched','beyond512','crosses512','minority_cluster','representative_hit'):
                        numerator=np.zeros(len(ds),dtype=int);denominator=np.zeros(len(ds),dtype=int)
                        for r in selected:
                            # No lexical match is unknown, not evidence at the beginning.
                            if field!='matched' and not r['matched']:continue
                            i=index[r['document']];denominator[i]+=1;numerator[i]+=bool(r[field])
                        ci=bootstrap(numerator,denominator,protocol['bootstrap_replicates'],protocol['seed'])
                        gate.append({'encoder':key,'unit':u,'population':'E4','proxy':proxy,'band':band,'metric':field,
                                     'numerator':int(numerator.sum()),'denominator':int(denominator.sum()),
                                     'fraction':float(numerator.sum()/denominator.sum()) if denominator.sum() else None,
                                     'ci_low':ci[0],'ci_high':ci[1],'low_support':int(denominator.sum())<50})
    assert len(identities)==1,'Different code/input fingerprints across array jobs'
    for key in ('bge','e5','mpnet'):
        for scorer in ('S1','S2'):
            group=[r for r in choices if r['encoder']==key and r['scorer']==scorer]
            if not group:continue
            best=max(r['full_tail'] for r in group)
            for r in group:r['unit_valid_by_score']=r['full_tail']>=best-protocol['unit_score_tolerance']-1e-12
    allowed=[r for r in choices if r['unit_valid_by_score']]
    if not allowed:raise RuntimeError('No valid reader/unit remains; report invalid-reader diagnostics, do not freeze.')
    def order(r):return (-r['selection_score'],-r['candidate_recall_at200'],('bge','e5','mpnet').index(r['encoder']),('S1','S2').index(r['scorer']),(128,64,256).index(r['unit']))
    chosen=sorted(allowed,key=order)[0]
    summary=ROOT/'results/summary';summary.mkdir(exist_ok=True)
    for name,rows in [('reader_scores.csv',all_scores),('candidate_recall.csv',candidate),('paired_differences.csv',paired),('gate1_summary.csv',gate),('reader_unit_choices.csv',choices)]:csvout(summary/name,rows)
    save(summary/'P1_choice_for_P2_review.json',{'status':'P1 complete; proposed P2 inputs, NOT a locked P2 record','choice':chosen,
                                               'protocol_sha256':sha(ROOT/'protocol.json'),'model_lock_sha256':sha(ROOT/'models.lock.json'),
                                               'test_read':False,'selectors_compared':False,'interpretation':'Exploratory dev choices; all comparisons on common226. Bands describe corpus frequency, not supervision received.'})
    report=['# P1 reader and candidate check','',f"Proposed reader: {chosen['encoder']} / {chosen['scorer']}, unit {chosen['unit']}, R1-{chosen['R1']}, m={chosen['m']}, aggregator {chosen['aggregator']}.",'',
            'P1 is complete. This file proposes settings for P2 review; it does not lock P2 or start P3. Selection uses the same 226 development documents for all unit sizes. E4 results are reported separately. No test annotations or selector comparisons were used.','',
            '| Encoder | Scorer | Unit | Full tail R@5 | Lead4 tail R@5 | Within unit tolerance |','| --- | --- | ---: | ---: | ---: | --- |']
    for r in choices:report.append(f"| {r['encoder']} | {r['scorer']} | {r['unit']} | {100*r['full_tail']:.2f}% | {100*r['lead4_tail']:.2f}% | {r['unit_valid_by_score']} |")
    report+=['','Reader scores include micro and macro recall with document-bootstrap intervals. Paired differences include the aggregation-switch checks and full-versus-historical Gate 2 comparisons. Candidate misses remain in the denominator.','',
             'The historical reference starts from the first 512 frozen source tokens but may be shortened to each model’s actual capacity; see the historical token-count records. It must not be described as exactly 512 content tokens for every reader.','',
             'Gate 1 localization and representative diagnostics are proxies, not verified supporting passages. Unmatched lexical cases remain unknown and are excluded from lexical position denominators; matching coverage is reported separately. Selector differential effects and selected-set duplication belong to P3.','',
             'The inference vocabulary contains 7,201 descriptors; it is not a reproduction of a 4,271-label benchmark restriction. Concept resources are shared across all configurations. All intervals and configuration choices are exploratory.','']
    (summary/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(chosen,indent=2))
if __name__=='__main__':main()
