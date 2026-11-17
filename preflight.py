"""Model-free validation of packaged data and every shortlisted tokenizer."""
import json
import numpy as np
from tokenizers import Tokenizer
from p1lib import ROOT,load_inputs,read,save,sha
def main():
    docs,concepts,metadata,freq,manifest=load_inputs();lock=read(ROOT/'models.lock.json');rows=[]
    assert len(manifest['common226'])==226
    for d in docs:
        for unit,ws in d['windows'].items():
            u=int(unit);assert len({w['start'] for w in ws})==len(ws)
            assert ws[0]['start']==0 and ws[-1]['end']==d['content_tokens']
            assert all(w['end']-w['start']==u and w['text'] for w in ws)
            for k in (2,4,8):assert d['eligible'][f'u{u}_k{k}']==(len(ws)>=2*k and d['content_tokens']>=max(2*k*u,1024))
    for key,spec in lock.items():
        for name,expected in spec['metadata_hashes'].items():
            assert sha(ROOT/'model_metadata'/key/name)==expected, 'Pinned model metadata changed'
        tok=Tokenizer.from_file(str(ROOT/'model_metadata'/key/'tokenizer.json'));tok.no_truncation();tok.no_padding()
        ct=[len(x.ids) for x in tok.encode_batch([spec['prefix']+c['text'] for c in concepts])]
        # Pair token lengths use two independently tokenized source sequences and the tokenizer's pair template.
        rawconcept=[len(x.ids) for x in tok.encode_batch([c['text'] for c in concepts],add_special_tokens=False)]
        pair_special=len(tok.encode('','',add_special_tokens=True).ids)
        for u in (64,128,256):
            texts=[w['text'] for d in docs for w in d['windows'][str(u)]]
            lengths=[len(x.ids) for x in tok.encode_batch([spec['prefix']+t for t in texts])]
            row={'model':key,'unit':u,'windows':len(lengths),'max_reader_tokens':max(lengths),
                 'overlength_windows':sum(n>spec['max_length'] for n in lengths),'window_limit':spec['max_length'],
                 'concepts':len(ct),'max_concept_tokens':max(ct),'overlength_concepts':sum(n>spec['max_length'] for n in ct)}
            if key=='reranker':
                rawchunks=np.array([len(x.ids) for x in tok.encode_batch(texts,add_special_tokens=False)])
                sc=np.sort(rawconcept);caps=spec['max_length']-pair_special-rawchunks
                row['windows_without_room_for_concept']=int(np.sum(caps<1))
                row['all_concept_pairs']=len(texts)*len(ct)
                row['all_concept_pair_overflows']=int(np.sum(len(sc)-np.searchsorted(sc,caps,side='right')))
                row['pair_audit_scope']='All7201 concepts; actual retrieved-pair truncation recorded during S2'
            rows.append(row)
    save(ROOT/'results/preflight.json',{'passed_data_checks':True,'test_annotations_present':False,'documents':len(docs),
                                       'common_documents':len(manifest['common226']),'tokenizer_audit':rows})
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
