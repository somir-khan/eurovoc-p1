"""Check every dev PGR grid/budget and matched adapter without neural scoring or gold evaluation."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer
from p1lib import ROOT,read,save,load_inputs,sha
from confirmatory.pipeline import sentence_selections,companion_inputs
from confirmatory.core import centrality_order


def audit(p1,p3,output):
    docs,_,_,_,_=load_inputs()
    bundle=ROOT/'inputs/confirmatory';manifest=read(bundle/'manifest.json')
    with gzip.open(bundle/'sentences.jsonl.gz','rt',encoding='utf-8') as f:
        sentences={r['id']:r for r in map(json.loads,f)}
    tf=read(bundle/'tfidf.json');vectorizer=TfidfVectorizer(vocabulary=tf['vocabulary']);vectorizer.idf_=np.asarray(tf['idf'])
    source=Tokenizer.from_file(str(ROOT/'inputs/source_tokenizer.json'))
    native=Tokenizer.from_file(str(ROOT/'model_metadata/reranker/tokenizer.json'))
    source.no_padding();source.no_truncation();native.no_padding();native.no_truncation()
    errors=[];extra=0;cases=0;empty=0;maximum_units=0;cluster_reductions=0
    for i,doc in enumerate(docs):
        with np.load(p1/'e5/embeddings'/f'u64_{doc["id"]}.npz',allow_pickle=False) as f:v=f['vectors']
        old=read(p3/'documents'/f'{doc["id"]}.json')
        fixed={'centrality_order':centrality_order(v),'methods':old['methods']}
        selection,_=sentence_selections(sentences[doc['id']],vectorizer,manifest['universal_sentence_capacity'])
        for key,row in selection.items():
            name,ks=key.split('/k');k=int(ks);cases+=1
            if row['empty_selection']:empty+=1
            try:
                packed,info=companion_inputs({'id':doc['id'],'windows':doc['windows']},sentences[doc['id']],fixed,
                    {'methods':selection},name,source,k)
                extra+=info['extra_units']>0;maximum_units=max(maximum_units,info['units'])
                cluster_reductions+=info['cluster_pair']['budget_reduction']>0
                for values in packed.values():
                    for text in values:
                        if len(native.encode(text,add_special_tokens=False).ids)>manifest['universal_sentence_capacity']:
                            raise ValueError('Matched unit exceeds universal native capacity')
            except (ValueError,AssertionError) as error:
                errors.append({'document':doc['id'],'configuration':key,'error':str(error)})
        if i%100==0:print(f'Dev adapter audit {i+1}/{len(docs)}; errors {len(errors)}',flush=True)
    result={'status':'PASS' if not errors else 'FAIL','documents':len(docs),'grid_budget_cases':cases,
            'joint_pack_cases_with_extra_unit':extra,'maximum_companion_units':maximum_units,
            'cluster_companion_reduced_budget_cases':cluster_reductions,
            'empty_sentence_selections':empty,'errors':errors,'gold_evaluated':False,'test_read':False,
            'prepared_manifest_sha256_raw':sha(bundle/'manifest.json')}
    save(output,result);print(json.dumps({k:v for k,v in result.items() if k!='errors'},indent=2))
    if errors:raise SystemExit('Adapter audit failed; review failures before GPU submission')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root',type=Path,default=ROOT/'results')
    p.add_argument('--p3-root',type=Path,default=ROOT/'results/p3')
    p.add_argument('--output',type=Path,default=ROOT/'results/confirmatory_input_audit.json')
    a=p.parse_args();audit(a.results_root,a.p3_root,a.output)
