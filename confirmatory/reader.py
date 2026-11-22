"""Strict sentence scoring; never use Reader's concept-shortening branch."""
import numpy as np
from p3_core import predict


def strict_score(reader,texts,concepts):
    if not texts:return np.empty((0,len(concepts)),dtype=np.float32)
    a=reader.tok(texts,add_special_tokens=False,truncation=False)['input_ids']
    b=reader.tok(concepts,add_special_tokens=False,truncation=False)['input_ids']
    special=reader.tok.num_special_tokens_to_add(pair=True)
    if max(map(len,a))+max(map(len,b))+special>reader.maximum:
        raise ValueError('Native pair overflow; no sentence or concept may be truncated')
    before=reader.audit['shortened_concept_pairs']
    scores=reader.score_pairs(texts,concepts)
    if reader.audit['shortened_concept_pairs']!=before:
        raise RuntimeError('Unexpected concept truncation')
    if scores.shape!=(len(texts),len(concepts)) or not np.isfinite(scores).all():
        raise ValueError('Invalid live scores')
    return scores


class TextScores:
    def __init__(self,reader,texts,concept_text,concept_ids,native):
        self.texts=list(dict.fromkeys(texts))
        self.index={t:i for i,t in enumerate(self.texts)}
        self.ids=concept_ids;self.native=native
        self.concept_lengths=[len(e.ids) for e in native.encode_batch(concept_text,add_special_tokens=False)]
        self.scores=strict_score(reader,self.texts,concept_text)

    def record(self,texts):
        selected=[self.index[t] for t in texts]
        lengths=[len(e.ids) for e in self.native.encode_batch(texts,add_special_tokens=False)] if texts else []
        count=len(texts);m=len(self.ids)
        special=self.native.num_special_tokens_to_add(is_pair=True)
        return {'predictions':predict(self.scores,self.ids,selected) if selected else [],
                'score_rows':selected,'reranker_pairs':count*m,
                'native_pair_tokens':m*sum(lengths)+count*sum(self.concept_lengths)+count*m*special,
                'units':count}

    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.partial.npz')
        np.savez_compressed(temporary,scores=self.scores,texts=np.asarray(self.texts),concept_ids=np.asarray(self.ids))
        temporary.replace(path)
