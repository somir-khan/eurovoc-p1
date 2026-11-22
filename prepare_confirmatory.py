"""Create the additional dev-only sentence bundle; never read a test archive member."""
import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

from p1lib import ROOT,load_inputs,save,read,sha
from p4.verify_lock import verify


def model_hashes():
    import en_core_web_sm
    folder=Path(en_core_web_sm.__file__).parent/'en_core_web_sm-3.8.0'
    return {str(p.relative_to(folder)).replace('\\','/'):sha(p)
            for p in sorted(folder.rglob('*')) if p.is_file()}


def segmenter():
    import spacy
    if importlib.metadata.version('spacy')!='3.8.7' or importlib.metadata.version('en-core-web-sm')!='3.8.0':
        raise RuntimeError('Use spaCy 3.8.7 and en_core_web_sm 3.8.0')
    spacy.require_cpu()
    return spacy.load('en_core_web_sm',exclude=['ner','lemmatizer','attribute_ruler','tagger'])


def prepare(archive,output):
    verify()
    docs,concepts,_,_,_=load_inputs()
    expected={d['id']:d for d in docs}
    if output.resolve()!= (ROOT/'inputs/confirmatory').resolve():
        raise ValueError('Preparation writes only the dedicated inputs/confirmatory folder')
    if (output/'manifest.json').exists():
        manifest=read(output/'manifest.json')
        for name,h in manifest['sha256_raw'].items():
            if sha(output/name)!=h:raise RuntimeError('Changed prepared input: '+name)
        print('CONFIRMATORY DEV INPUTS ALREADY PREPARED',flush=True);return
    source=Tokenizer.from_file(str(ROOT/'inputs/source_tokenizer.json'))
    native=Tokenizer.from_file(str(ROOT/'model_metadata/reranker/tokenizer.json'))
    source.no_padding();source.no_truncation();native.no_padding();native.no_truncation()
    nlp=segmenter();raw={}
    # Open only the known development member; do not enumerate dataset record IDs in other splits.
    with zipfile.ZipFile(archive) as zipped:
        with zipped.open('dev.jsonl') as member:
            for line in io.TextIOWrapper(member,encoding='utf-8'):
                record=json.loads(line);identifier=str(record['celex_id'])
                if identifier not in expected:continue
                if identifier in raw:raise ValueError('Duplicate development identifier')
                text='\n'.join([record['header'],record['recitals']]+record['main_body'])
                if hashlib.sha256(text.encode()).hexdigest()!=expected[identifier]['text_sha256']:
                    raise ValueError('Development text differs from P2: '+identifier)
                raw[identifier]=text
    if set(raw)!=set(expected):raise ValueError('Missing eligible development texts')
    rows=[];all_sentences=[]
    for i,(d,parsed) in enumerate(zip(docs,nlp.pipe((raw[d['id']] for d in docs),batch_size=8))):
        text=raw[d['id']];encoded=source.encode(text,add_special_tokens=False)
        if len(encoded.ids)!=d['content_tokens']:raise ValueError('Source tokenizer mismatch')
        starts=np.array([o[0] for o in encoded.offsets]);ends=np.array([o[1] for o in encoded.offsets])
        sentences=[]
        for sent in parsed.sents:
            a,b=sent.start_char,sent.end_char
            while a<b and text[a].isspace():a+=1
            while b>a and text[b-1].isspace():b-=1
            if a==b:continue
            value=text[a:b]
            count=len(source.encode(value,add_special_tokens=False).ids)
            if not count:raise ValueError('Nonempty sentence has no source tokens')
            sentences.append({'text':value,'char_start':a,'char_end':b,
                'source_start':int(np.searchsorted(ends,a,side='right')),
                'source_end':int(np.searchsorted(starts,b,side='left')),
                'source_tokens':count,'native_tokens':len(native.encode(value,add_special_tokens=False).ids)})
        if not sentences:raise ValueError('No sentences: '+d['id'])
        all_sentences.extend(s['text'] for s in sentences)
        rows.append({'id':d['id'],'text':text,'text_sha256':d['text_sha256'],'sentences':sentences})
        if i%100==0:print(f'Dev sentence preparation {i+1}/{len(docs)}',flush=True)
    vectorizer=TfidfVectorizer()
    vectorizer.fit(all_sentences)
    output.mkdir(parents=True,exist_ok=True)
    target=output/'sentences.jsonl.gz'
    # Fixed gzip timestamp makes this bundle reproducible on the same pinned environment.
    with target.open('wb') as rawfile:
        with gzip.GzipFile(filename='',mode='wb',fileobj=rawfile,mtime=0) as compressed:
            for row in rows:compressed.write((json.dumps(row,ensure_ascii=False)+'\n').encode())
    save(output/'tfidf.json',{'vocabulary':{k:int(v) for k,v in vectorizer.vocabulary_.items()},
        'idf':vectorizer.idf_.tolist(),'fit_split':'dev E4 only','fit_documents':len(rows),
        'fit_sentences':len(all_sentences),'labels_used':False,'settings':'scikit-learn TfidfVectorizer defaults'})
    concept_lengths=[len(e.ids) for e in native.encode_batch([c['text'] for c in concepts],add_special_tokens=False)]
    capacity=512-native.num_special_tokens_to_add(is_pair=True)-max(concept_lengths)
    if capacity<=0:raise ValueError('No universal sentence capacity')
    save(output/'manifest.json',{'status':'DEV_ONLY_INPUTS_PREPARED','documents':len(rows),
        'document_ids':[d['id'] for d in docs],'sentences':len(all_sentences),
        'opened_archive_members':['dev.jsonl'],'test_read':False,'labels_used_for_tfidf':False,
        'spacy':'3.8.7','language_model':'en_core_web_sm-3.8.0',
        'segmentation_components':nlp.pipe_names,'language_model_sha256_raw':model_hashes(),
        'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn','spacy','thinc','tokenizers']},
        'source_tokenizer_sha256_raw':sha(ROOT/'inputs/source_tokenizer.json'),
        'concept_text_sha256_raw':sha(ROOT/'inputs/concept_reader_text_en.jsonl'),
        'max_concept_native_tokens':max(concept_lengths),'universal_sentence_capacity':capacity,
        'sha256_raw':{n:sha(output/n) for n in ['sentences.jsonl.gz','tfidf.json']}})
    print(f'CONFIRMATORY DEV INPUTS PREPARED: {len(rows)} documents, {len(all_sentences)} sentences',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dev-archive',type=Path,required=True,help='Existing archive; only dev.jsonl will be opened')
    a=p.parse_args()
    prepare(a.dev_archive,ROOT/'inputs/confirmatory')
