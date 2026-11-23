"""Label-independent preprocessing and explicit, guarded archive access."""
import csv
import hashlib
import io
import json
import re
import zipfile
import numpy as np
from tokenizers import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from p1lib import ROOT,read


def resources():
    concepts=sorted(map(json.loads,(ROOT/'inputs/concept_reader_text_en.jsonl').read_text(encoding='utf-8').splitlines()),key=lambda c:c['concept_id'])
    metadata={c['concept_id']:c for c in map(json.loads,(ROOT/'inputs/concepts_en.jsonl').read_text(encoding='utf-8').splitlines())}
    with (ROOT/'inputs/label_frequencies.csv').open(encoding='utf-8') as f:
        freq={r['concept_id']:int(r['train_documents']) for r in csv.DictReader(f)}
    tf=read(ROOT/'inputs/confirmatory/tfidf.json')
    vectorizer=TfidfVectorizer(vocabulary=tf['vocabulary']);vectorizer.idf_=np.asarray(tf['idf'])
    source=Tokenizer.from_file(str(ROOT/'inputs/source_tokenizer.json'))
    native=Tokenizer.from_file(str(ROOT/'model_metadata/reranker/tokenizer.json'))
    for t in (source,native):t.no_padding();t.no_truncation()
    return dict(concepts=concepts,metadata=metadata,freq=freq,source=source,native=native,
                tfidf=vectorizer,freeze=read(ROOT/'p2/freeze.json'),
                capacity=read(ROOT/'inputs/confirmatory/manifest.json')['universal_sentence_capacity'])


def text_document(identifier,text,source):
    if not re.fullmatch(r'[A-Za-z0-9_.()-]+',identifier) or identifier in ('.','..'):
        raise ValueError('Unsafe or invalid document identifier')
    enc=source.encode(text,add_special_tokens=False);n=len(enc.ids);windows=[]
    if n>=64:
        starts=list(range(0,n-63,64))
        if starts[-1]!=n-64:starts.append(n-64)
        for a in starts:
            b=a+64;cs=enc.offsets[a][0];ce=enc.offsets[b-1][1]
            windows.append(dict(start=a,end=b,char_start=cs,char_end=ce,text=text[cs:ce],
                partial_word_boundary=enc.tokens[a].startswith('##') or (b<n and enc.tokens[b].startswith('##'))))
    eligible={f'E{k}':len(windows)>=2*k and n>=max(128*k,1024) for k in (2,4,8)}
    if len(set(eligible.values()))!=1:raise RuntimeError('Unexpected differing budget populations; stop without dropping cases')
    return dict(id=identifier,text=text,text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                content_tokens=n,windows={'64':windows},eligible=eligible,
                lead512_text=text[:enc.offsets[min(n,512)-1][1]] if n else '')


def sentences(doc,nlp,source,native):
    text=doc['text'];enc=source.encode(text,add_special_tokens=False)
    starts=np.array([o[0] for o in enc.offsets]);ends=np.array([o[1] for o in enc.offsets]);rows=[]
    for sent in nlp(text).sents:
        a,b=sent.start_char,sent.end_char
        while a<b and text[a].isspace():a+=1
        while b>a and text[b-1].isspace():b-=1
        if a==b:continue
        value=text[a:b];count=len(source.encode(value,add_special_tokens=False).ids)
        if not count:raise ValueError('Nonempty sentence without source tokens')
        rows.append(dict(text=value,char_start=a,char_end=b,
            source_start=int(np.searchsorted(ends,a,side='right')),
            source_end=int(np.searchsorted(starts,b,side='left')),
            source_tokens=count,native_tokens=len(native.encode(value,add_special_tokens=False).ids)))
    if not rows:raise ValueError('No sentences in eligible document')
    return dict(id=doc['id'],text=text,text_sha256=doc['text_sha256'],sentences=rows)


def read_test(archive,authorization,lock_hash,source,with_gold=False):
    # This check precedes opening or stat-ing the archive. Never call on this task.
    from execution.verify import check_authorization
    check_authorization(authorization,lock_hash)
    rows=[];seen=set()
    with zipfile.ZipFile(archive) as z:
        with z.open('test.jsonl') as raw:
            for line in io.TextIOWrapper(raw,encoding='utf-8'):
                obj=json.loads(line);identifier=str(obj['celex_id'])
                if identifier in seen:raise ValueError('Duplicate test identifier')
                seen.add(identifier)
                text='\n'.join([obj['header'],obj['recitals']]+obj['main_body'])
                doc=text_document(identifier,text,source)
                # The official JSON mixes text/labels. Parsing is acknowledged;
                # prediction discards label fields and never receives/counts them.
                if with_gold:
                    doc['gold']=sorted(set(map(str,obj['eurovoc_concepts'])))
                    doc['label_count']=len(doc['gold'])
                rows.append(doc)
    return sorted(rows,key=lambda d:d['id'])
