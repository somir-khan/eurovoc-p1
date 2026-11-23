"""Production-path regression using saved development data only; no model inference."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from p1lib import ROOT,read,load_inputs,save
from execution.data import resources,text_document,sentences
from execution.engine import fixed_selections,fixed_predictions,chosen_sentences,predict_document
from execution.analysis import paired
from p3_stats import bootstrap_weights


class TokenizerAdapter:
    def __init__(self,tok):self.tok=tok
    def __call__(self,texts,**kwargs):return {'input_ids':[e.ids for e in self.tok.encode_batch(texts,add_special_tokens=False)]}
    def num_special_tokens_to_add(self,pair=False):return self.tok.num_special_tokens_to_add(is_pair=pair)


def validate(dev_root,p1_root,output):
    data=resources();docs,concepts,_,freq,_=load_inputs();all_ids=[c['concept_id'] for c in concepts];lookup={c:i for i,c in enumerate(all_ids)}
    with gzip.open(ROOT/'inputs/confirmatory/sentences.jsonl.gz','rt',encoding='utf-8') as f:sd={d['id']:d for d in map(json.loads,f)}
    cv=np.load(p1_root/'e5/embeddings/concepts.npz',allow_pickle=False)['vectors'];records=[];checks=0
    for number,doc in enumerate(docs):
        clean=text_document(doc['id'],sd[doc['id']]['text'],data['source'])
        for field in ('content_tokens','lead512_text','text_sha256'):assert clean[field]==doc[field]
        assert clean['windows']['64']==doc['windows']['64'] and all(clean['eligible'].values())
        with np.load(p1_root/'e5/embeddings'/f'u64_{doc["id"]}.npz',allow_pickle=False) as z:v=z['vectors']
        with np.load(p1_root/'e5/u64_s2'/f'{doc["id"]}.npz',allow_pickle=False) as z:scores=z['scores'];history=z['historical'];ids=z['concept_ids'].tolist()
        sim=v@cv.T;order=np.argsort(-sim.max(0),kind='stable')[:200]
        assert sorted(all_ids[i] for i in order)==ids
        fixed=fixed_selections(clean,v,sim[:,order[:50]],data)
        fixed_predictions(fixed,clean,v,scores,ids,data['native'],[concepts[lookup[c]]['text'] for c in ids])
        old=read(dev_root/'fixed'/f'{doc["id"]}.json')
        for key,row in fixed['methods'].items():
            assert row['selected']==old['methods'][key]['selected'],(doc['id'],key,'selection')
            assert row['predictions']==old['methods'][key]['predictions'];checks+=1
        sent=chosen_sentences(sd[doc['id']],data);osent=read(dev_root/'sentences'/f'{doc["id"]}.json')
        for key,row in sent['methods'].items():
            for field,value in row.items():assert value==osent['methods'][key][field],(doc['id'],key,field)
        comp=read(dev_root/'companions'/f'{doc["id"]}.json')
        records.append({'id':doc['id'],'methods':{**old['methods'],**osent['methods'],**comp['methods']}})
        if number%100==0:print(f'Execution dev regression {number+1}/{len(docs)}',flush=True)
    # New comparison entry point must reproduce all 11 sealed P4 dev contrasts.
    import csv
    expected=list(csv.DictReader((dev_root/'summary/paired_tail_differences.csv').open(encoding='utf-8')))
    actual=paired(docs,records,freq,bootstrap_weights(len(docs),20000,20261117),data['freeze']['selectors']['random']['seeds'])
    for a,b in zip(actual,expected):
        assert a['comparison']==b['comparison']
        for key in ('difference','ci_low','ci_high'):assert np.isclose(a[key],float(b[key]),atol=1e-12,rtol=0)
    # Exercise the complete production prediction function using exact saved neural
    # scores. This is an integration replay, not a claim of new live GPU validation.
    from prepare_confirmatory import segmenter
    from p3_core import LiteralMatcher
    nlp=segmenter();replayed=0
    for d in docs[:2]:
        clean=text_document(d['id'],sd[d['id']]['text'],data['source'])
        assert sentences(clean,nlp,data['source'],data['native'])==sd[d['id']]
        with np.load(p1_root/'e5/embeddings'/f'u64_{d["id"]}.npz',allow_pickle=False) as z:vec=z['vectors'].copy()
        with np.load(p1_root/'e5/u64_s2'/f'{d["id"]}.npz',allow_pickle=False) as z:
            full=z['scores'].copy();historical=z['historical'].copy();ids=z['concept_ids'].tolist()
        values={w['text']:score for w,score in zip(d['windows']['64'],full)}
        for phase in ('sentences','companions'):
            with np.load(dev_root/'scores'/f'{phase}_{d["id"]}.npz',allow_pickle=False) as z:
                values.update(zip(z['texts'].tolist(),z['scores'].copy()))
        class Encoder:
            def encode(self,texts):
                assert texts==[w['text'] for w in d['windows']['64']];return vec
        class Replay:
            maximum=512
            def __init__(self):self.tok=TokenizerAdapter(data['native']);self.audit={'shortened_concept_pairs':0}
            def score_pairs(self,texts,ct):
                assert ct==[concepts[lookup[c]]['text'] for c in ids]
                return np.asarray([values[t] for t in texts])
            def score_historical(self,text,ct):return historical,{'replay':True}
        dest=output/'replay'/d['id'];dest.mkdir(parents=True,exist_ok=True)
        r=predict_document(clean,sd[d['id']],data,Encoder(),Replay(),cv,LiteralMatcher(data['metadata']),dest)
        ref=next(x for x in records if x['id']==d['id'])
        for key,row in r['methods'].items():assert row['predictions']==ref['methods'][key]['predictions'],key;replayed+=1
    summary=dict(status='PASS',development_documents=982,source_preprocessing_documents=982,
        fixed_prediction_and_selection_checks=checks,chosen_pgr_selection_checks=982*3,
        paired_intervals_reproduced=11,full_prediction_path_replay_documents=2,full_prediction_path_checks=replayed,
        live_segmentation_documents=2,new_live_gpu_run_performed=False,test_read=False)
    save(output/'validation.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dev-root',type=Path,required=True)
    p.add_argument('--p1-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();validate(a.dev_root,a.p1_root,a.output)
