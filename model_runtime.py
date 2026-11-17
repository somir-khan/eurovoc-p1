"""Pinned Hugging Face inference; explicit length handling and float32 scores."""
import os,time
from pathlib import Path
import numpy as np
from p1lib import ROOT,read
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('HF_HOME',str(ROOT/'models'))
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
class Reader:
    def __init__(self,key,device='cuda',batch_size=32):
        import torch
        from transformers import AutoModel,AutoModelForSequenceClassification,AutoTokenizer
        self.torch=torch;self.key=key;self.spec=read(ROOT/'models.lock.json')[key];self.batch=batch_size
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU job has no CUDA device. Use allocated GPU; CPU is allowed only for explicit smoke tests.')
        self.device=device;torch.set_num_threads(min(8,int(os.environ.get('SLURM_CPUS_PER_TASK',8))))
        torch.manual_seed(20261117)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        self.tok=AutoTokenizer.from_pretrained(self.spec['repo'],revision=self.spec['revision'],trust_remote_code=False)
        cls=AutoModelForSequenceClassification if key=='reranker' else AutoModel
        self.model=cls.from_pretrained(self.spec['repo'],revision=self.spec['revision'],trust_remote_code=False,use_safetensors=True,
                                      attn_implementation='eager').to(device).eval()
        self.maximum=self.spec['max_length'];self.audit={'texts':0,'shortened_texts':0,'pairs':0,'shortened_concept_pairs':0,'seconds':0.0}
    def sync(self):
        if self.device=='cuda':self.torch.cuda.synchronize()
    def encode(self,texts,allow_shorten=False):
        assert self.key!='reranker'
        data=self.tok([self.spec['prefix']+t for t in texts],truncation=False,padding=False,add_special_tokens=True)
        long=[i for i,x in enumerate(data['input_ids']) if len(x)>self.maximum]
        if long and not allow_shorten:raise ValueError(f'{self.key}: {len(long)} windows exceed max length {self.maximum}; drop reader/unit, never truncate windows')
        self.audit['texts']+=len(texts);self.audit['shortened_texts']+=len(long)
        if long:
            data=self.tok([self.spec['prefix']+t for t in texts],truncation=True,max_length=self.maximum,padding=False)
        result=[];self.sync();start=time.perf_counter()
        for a in range(0,len(texts),self.batch):
            rows=[{k:v[i] for k,v in data.items()} for i in range(a,min(a+self.batch,len(texts)))]
            batch=self.tok.pad(rows,padding=True,return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                h=self.model(**batch).last_hidden_state
                if self.spec['pooling']=='cls':v=h[:,0]
                else:
                    mask=batch['attention_mask'].unsqueeze(-1);v=(h*mask).sum(1)/mask.sum(1)
                v=self.torch.nn.functional.normalize(v,p=2,dim=1)
            result.append(v.cpu().numpy().astype(np.float32))
        self.sync();self.audit['seconds']+=time.perf_counter()-start
        return np.concatenate(result)
    def score_pairs(self,chunks,concepts):
        assert self.key=='reranker'
        chunkids=self.tok(chunks,add_special_tokens=False,truncation=False)['input_ids']
        conceptids=self.tok(concepts,add_special_tokens=False,truncation=False)['input_ids']
        special=self.tok.num_special_tokens_to_add(pair=True)
        if any(len(c)+special>=self.maximum for c in chunkids):raise ValueError('Cross-encoder window leaves no concept capacity')
        rows=[];values=[];self.sync();start=time.perf_counter()
        def process():
            batch=self.tok.pad(rows,padding=True,return_tensors='pt').to(self.device)
            with self.torch.inference_mode():v=self.model(**batch).logits.reshape(-1).float().cpu().numpy()
            values.extend(v.tolist());rows.clear()
        for chunk in chunkids:
            cap=self.maximum-special-len(chunk)
            for concept in conceptids:
                self.audit['pairs']+=1;self.audit['shortened_concept_pairs']+=len(concept)>cap
                # Build from separately encoded sequences; truncate only concept suffix.
                rows.append({'input_ids':self.tok.build_inputs_with_special_tokens(chunk,concept[:cap]),
                             'attention_mask':[1]*(len(chunk)+min(cap,len(concept))+special)})
                if len(rows)==self.batch:process()
        if rows:process()
        self.sync();self.audit['seconds']+=time.perf_counter()-start
        return np.asarray(values,dtype=np.float32).reshape(len(chunks),len(concepts))
    def historical_text(self,text):
        """Explicit reader-specific shortening for historical reference, not windows."""
        ids=self.tok(text,add_special_tokens=False,truncation=False)['input_ids']
        if self.key=='reranker':
            # Leave one concept token; subsequent pair scoring shortens concept only.
            cap=self.maximum-self.tok.num_special_tokens_to_add(pair=True)-1
        else:
            cap=self.maximum-self.tok.num_special_tokens_to_add(pair=False)-len(self.tok(self.spec['prefix'],add_special_tokens=False)['input_ids'])
        used=min(len(ids),cap)
        return self.tok.decode(ids[:used],skip_special_tokens=True),{'original_reader_content_tokens':len(ids),'used_reader_content_tokens':used,'shortened':used<len(ids)}
    def score_historical(self,text,concepts):
        """Reference only: preserve each complete concept and shorten the lead text explicitly."""
        chunk=self.tok(text,add_special_tokens=False,truncation=False)['input_ids']
        ci=self.tok(concepts,add_special_tokens=False,truncation=False)['input_ids']
        special=self.tok.num_special_tokens_to_add(pair=True);rows=[];used=[];values=[]
        self.sync();start=time.perf_counter()
        for c in ci:
            cap=self.maximum-special-len(c)
            if cap<1:raise ValueError('Historical reference concept alone exceeds capacity')
            n=min(cap,len(chunk));used.append(n)
            rows.append({'input_ids':self.tok.build_inputs_with_special_tokens(chunk[:n],c),'attention_mask':[1]*(n+len(c)+special)})
        for a in range(0,len(rows),self.batch):
            batch=self.tok.pad(rows[a:a+self.batch],padding=True,return_tensors='pt').to(self.device)
            with self.torch.inference_mode():values.extend(self.model(**batch).logits.reshape(-1).float().cpu().tolist())
        self.sync();self.audit['seconds']+=time.perf_counter()-start;self.audit['pairs']+=len(ci)
        return np.asarray(values,dtype=np.float32),{'source_prefix_tokens':512,'original_reader_content_tokens':len(chunk),
                  'used_reader_tokens_min':min(used),'used_reader_tokens_max':max(used),'used_reader_tokens_mean':float(np.mean(used)),
                  'shortened_document_pairs':sum(n<len(chunk) for n in used),'pairs':len(used),'concepts_shortened':0}
