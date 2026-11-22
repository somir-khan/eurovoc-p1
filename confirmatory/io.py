"""Locked development inputs, immutable checkpoints and runtime identities."""
import gzip
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

from p1lib import ROOT,read,sha,load_inputs
from p2.verify_freeze import verify as verify_p2, digest
from p4.verify_lock import verify as verify_p4
from run_p3 import canonical_hash,check_record

PACKAGES={'numpy':'2.2.6','scipy':'1.17.1','scikit-learn':'1.7.2',
          'tokenizers':'0.22.1','spacy':'3.8.7','thinc':'8.3.11',
          'en-core-web-sm':'3.8.0','transformers':'4.57.6'}


def code_hashes():
    files=[*sorted((ROOT/'confirmatory').glob('*.py')),
           ROOT/'prepare_confirmatory.py',ROOT/'audit_confirmatory_inputs.py',ROOT/'run_confirmatory.py',
           ROOT/'profile_confirmatory.py',ROOT/'requirements_confirmatory.txt',
           ROOT/'setup_confirmatory_loni.sh',ROOT/'run_confirmatory_smoke_a100.sh',
           ROOT/'run_confirmatory_a100.sh',ROOT/'run_confirmatory_timing_a100.sh',
           ROOT/'confirmatory/IMPLEMENTATION.md',ROOT/'confirmatory/input_lock.json',
           ROOT/'tests/test_confirmatory.py']
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p,True) for p in files}


def identity(mode,device):
    actual={p:importlib.metadata.version(p) for p in PACKAGES}
    for p,version in PACKAGES.items():
        if actual[p]!=version:raise RuntimeError(f'{p} must be {version}; found {actual[p]}')
    actual['torch']=importlib.metadata.version('torch')
    if device=='cuda' and actual['torch']!='2.9.1+cu126':
        raise RuntimeError('GPU runs require the frozen torch 2.9.1+cu126 environment')
    spec={'purpose':'smoke' if mode=='smoke' else 'dev_calibration',
          'device':device,'packages':actual,'code_sha256_lf':code_hashes(),
          'p4_lock_sha256_lf':digest(ROOT/'p4/LOCK.json',True),
          'prepared_manifest_sha256_raw':sha(ROOT/'inputs/confirmatory/manifest.json')}
    return {'fingerprint':canonical_hash(spec),'specification':spec}


def protect_output(output,p1,p3):
    target=output.resolve()
    protected=[ROOT/'inputs',ROOT/'models',ROOT/'p2',ROOT/'p4',ROOT/'confirmatory',p3]
    protected += [p1/n for n in ('e5','bge','mpnet','summary')]
    if target in (ROOT.resolve(),p1.resolve()):raise ValueError('Output must be a separate directory')
    for path in protected:
        p=path.resolve()
        if target==p or p in target.parents or target in p.parents:
            raise ValueError('Output overlaps protected inputs/results: '+str(p))


def verified_sources(p1,p3):
    verify_p4();verification=verify_p2(p1)
    evidence=read(ROOT/'p4/evidence.json')
    complete=read(p3/'COMPLETE.json')
    if sha(p3/'COMPLETE.json')!=evidence['source_complete_sha256_raw']:
        raise RuntimeError('P3 completion file differs from P4 evidence')
    if complete['fingerprint']!=evidence['source_p3_fingerprint']:
        raise RuntimeError('Wrong P3 experiment')
    for name,h in complete['output_sha256_raw'].items():
        path=(p3/name).resolve()
        if not path.is_relative_to(p3.resolve()) or sha(path)!=h:
            raise RuntimeError('Changed P3 artifact: '+name)
    folder=ROOT/'inputs/confirmatory'
    lock=read(ROOT/'confirmatory/input_lock.json')
    if sha(folder/'manifest.json')!=lock['manifest_sha256_raw']:
        raise RuntimeError('Prepared dev input manifest changed')
    manifest=read(folder/'manifest.json')
    if manifest['test_read'] or manifest['opened_archive_members']!=['dev.jsonl']:
        raise RuntimeError('Only prepared development data is allowed')
    for name,h in manifest['sha256_raw'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path)!=h:
            raise RuntimeError('Changed sentence bundle: '+name)
    docs,concepts,metadata,freq,_=load_inputs()
    with gzip.open(folder/'sentences.jsonl.gz','rt',encoding='utf-8') as f:
        sentences=[json.loads(line) for line in f]
    ids=[d['id'] for d in docs]
    if [d['id'] for d in sentences]!=ids or manifest['document_ids']!=ids:
        raise RuntimeError('Sentence and P2 populations differ')
    for d,s in zip(docs,sentences):
        import hashlib
        if hashlib.sha256(s['text'].encode()).hexdigest()!=d['text_sha256']:
            raise RuntimeError('Prepared dev text mismatch')
    tf=read(folder/'tfidf.json')
    vectorizer=TfidfVectorizer(vocabulary=tf['vocabulary'])
    vectorizer.idf_=np.asarray(tf['idf'],dtype=np.float64)
    source=Tokenizer.from_file(str(ROOT/'inputs/source_tokenizer.json'))
    native=Tokenizer.from_file(str(ROOT/'model_metadata/reranker/tokenizer.json'))
    for tok in (source,native):tok.no_padding();tok.no_truncation()
    return {'docs':docs,'concepts':concepts,'metadata':metadata,'freq':freq,
            'sentences':{s['id']:s for s in sentences},'tfidf':vectorizer,
            'source':source,'native':native,'manifest':manifest,
            'freeze':read(ROOT/'p2/freeze.json'),'p1_verification':verification,
            'p3_fingerprint':complete['fingerprint']}


def load_p3(p3,identifier,fingerprint):
    record=read(p3/'documents'/f'{identifier}.json')
    check_record(record,identifier,fingerprint)
    return record


def verify_outputs(folder,complete):
    for name,wanted in complete['output_sha256_raw'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path)!=wanted:
            raise RuntimeError('Changed completed output: '+name)


def output_hashes(folder,subdirs):
    result={}
    for name in subdirs:
        for p in sorted((folder/name).rglob('*')):
            if p.is_file():result[str(p.relative_to(folder)).replace('\\','/')]=sha(p)
    return result
