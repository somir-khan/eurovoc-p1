"""Pin public model commits and save small model/tokenizer metadata, not weights."""
import hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SPECS=[('bge','BAAI/bge-base-en-v1.5','cls','',512),('e5','intfloat/e5-base-v2','mean','query: ',512),
       ('mpnet','sentence-transformers/all-mpnet-base-v2','mean','',384),('reranker','BAAI/bge-reranker-base','logits','',512)]
def fetch(url):
    req=urllib.request.Request(url,headers={'User-Agent':'EuroVoc-P1-reproducible-audit'})
    with urllib.request.urlopen(req,timeout=120) as r:return r.read()
def main():
    dest=ROOT/'model_metadata';dest.mkdir(exist_ok=True)
    lock={}
    for key,repo,pooling,prefix,maximum in SPECS:
        info=json.loads(fetch('https://huggingface.co/api/models/'+repo));rev=info['sha']
        if key=='bge':
            rev='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
            info=json.loads(fetch('https://huggingface.co/api/models/'+repo+'/revision/'+rev))
        folder=dest/key;folder.mkdir(exist_ok=True);hashes={}
        available={s['rfilename'] for s in info['siblings']}
        for name in ['README.md','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentence_bert_config.json','1_Pooling/config.json']:
            if name not in available:continue
            data=fetch(f'https://huggingface.co/{repo}/resolve/{rev}/{name}')
            path=folder/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            hashes[name]=hashlib.sha256(data).hexdigest()
        lock[key]={'repo':repo,'revision':rev,'pooling':pooling,'prefix':prefix,'max_length':maximum,
                   'license':info.get('cardData',{}).get('license'),'metadata_hashes':hashes}
        print(key,rev,lock[key]['license'],flush=True)
    (ROOT/'models.lock.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
if __name__=='__main__':main()
