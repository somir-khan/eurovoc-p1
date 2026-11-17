"""Pure data/metric utilities shared by P1 inference and reporting."""
import csv,gzip,hashlib,json,os
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
BANDS=('all','frequent','few_shot','zero_shot','extreme_tail_1_5','one_shot','pooled_tail')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def csvout(path,rows):
    rows=list(rows)
    if not rows:return
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_inputs():
    m=read(ROOT/'inputs/manifest.json')
    for name,h in m['input_hashes'].items():
        assert sha(ROOT/'inputs'/name)==h, 'Input changed: '+name
    with gzip.open(ROOT/'inputs/dev_windows.jsonl.gz','rt',encoding='utf-8') as f:docs=[json.loads(x) for x in f]
    concepts=sorted([json.loads(x) for x in (ROOT/'inputs/concept_reader_text_en.jsonl').read_text(encoding='utf-8').splitlines()],key=lambda x:x['concept_id'])
    metadata={x['concept_id']:x for x in map(json.loads,(ROOT/'inputs/concepts_en.jsonl').read_text(encoding='utf-8').splitlines())}
    with (ROOT/'inputs/label_frequencies.csv').open(encoding='utf-8') as f:
        freq={r['concept_id']:int(r['train_documents']) for r in csv.DictReader(f)}
    assert len(docs)==982 and len(concepts)==7201 and len({d['id'] for d in docs})==982
    assert set(freq)=={c['concept_id'] for c in concepts}==set(metadata)
    return docs,concepts,metadata,freq,m
def belongs(c,band,freq):
    n=freq[c]
    return {'all':True,'frequent':n>50,'few_shot':1<=n<=50,'zero_shot':n==0,'extreme_tail_1_5':1<=n<=5,'one_shot':n==1,'pooled_tail':n<=50}[band]
def rank(scores):
    """Input columns must be lexicographically ordered concept identifiers."""
    return np.argsort(-np.asarray(scores),kind='stable')
def aggregate(scores,method):
    scores=np.asarray(scores)
    if method=='max':return scores.max(axis=0)
    assert method=='top2'
    n=min(2,len(scores))
    return np.partition(scores,len(scores)-n,axis=0)[-n:].mean(axis=0)
def contributions(docs,predictions,band,freq):
    numer=[];denom=[]
    for d,p in zip(docs,predictions):
        g={c for c in d['gold'] if belongs(c,band,freq)}
        numer.append(len(g&set(p)));denom.append(len(g))
    return np.asarray(numer),np.asarray(denom)
def ratio(a,b):return float(np.sum(a)/np.sum(b)) if np.sum(b) else None
def bootstrap(a,b,reps,seed,other=None):
    a=np.asarray(a);b=np.asarray(b)
    if not b.sum():return [None,None]
    rng=np.random.default_rng(seed);values=[]
    for _ in range(reps):
        ix=rng.integers(0,len(a),len(a));den=b[ix].sum()
        if den:values.append(float((a[ix].sum()-(np.asarray(other)[ix].sum() if other is not None else 0))/den))
    return list(map(float,np.quantile(values,[.025,.975]))) if values else [None,None]
def metric(docs,preds,band,freq,reps=0,seed=20261117):
    a,b=contributions(docs,preds,band,freq);lh=Counter();lp=Counter()
    for d,p in zip(docs,preds):
        g={c for c in d['gold'] if belongs(c,band,freq)};lp.update(g);lh.update(g&set(p))
    macro=float(np.mean([lh[c]/n for c,n in lp.items()])) if lp else None
    low,high=bootstrap(a,b,reps,seed) if reps else (None,None)
    macro_low=macro_high=None
    if reps and lp:
        label_index={c:i for i,c in enumerate(sorted(lp))};positions=[];labels=[];hits=[]
        for i,(d,p) in enumerate(zip(docs,preds)):
            for c in d['gold']:
                if c in label_index:
                    positions.append(i);labels.append(label_index[c]);hits.append(c in p)
        positions=np.asarray(positions);labels=np.asarray(labels);hits=np.asarray(hits,dtype=float)
        rng=np.random.default_rng(seed);vals=[]
        for _ in range(reps):
            weights=np.bincount(rng.integers(0,len(docs),len(docs)),minlength=len(docs))[positions]
            den=np.bincount(labels,weights=weights,minlength=len(lp));num=np.bincount(labels,weights=weights*hits,minlength=len(lp))
            present=den>0
            if present.any():vals.append(float(np.mean(num[present]/den[present])))
        if vals:macro_low,macro_high=map(float,np.quantile(vals,[.025,.975]))
    return {'documents':len(docs),'documents_with_band':int(np.count_nonzero(b)),'positives':int(b.sum()),'labels':len(lp),
            'hits':int(a.sum()),'recall_micro':ratio(a,b),'recall_macro':macro,'micro_ci_low':low,'micro_ci_high':high,
            'macro_ci_low':macro_low,'macro_ci_high':macro_high,'low_support':int(b.sum())<50}
def run_fingerprint():
    paths=[ROOT/'protocol.json',ROOT/'models.lock.json',ROOT/'inputs/manifest.json',ROOT/'p1lib.py',ROOT/'run_p1.py',ROOT/'model_runtime.py',ROOT/'collect_results.py',ROOT/'preflight.py']
    return hashlib.sha256(''.join(sha(p) for p in paths).encode()).hexdigest()
def check_run(folder):
    folder.mkdir(parents=True,exist_ok=True);p=folder/'run_identity.json';fingerprint=run_fingerprint()
    if p.exists():assert read(p)['fingerprint']==fingerprint,'Inputs/protocol/code changed. Use a new result directory; do not mix cached runs.'
    else:save(p,{'fingerprint':fingerprint,'protocol_sha256':sha(ROOT/'protocol.json'),'input_manifest_sha256':sha(ROOT/'inputs/manifest.json')})
