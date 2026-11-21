"""Document-paired statistics for the frozen P3 estimands."""
from statistics import NormalDist

import numpy as np
from scipy.sparse import csr_matrix

from p1lib import BANDS, belongs


def interval(values):
    values=np.asarray(values,dtype=float)
    values=values[np.isfinite(values)]
    return (*map(float,np.quantile(values,[.025,.975])),len(values)) if len(values) else (None,None,0)


def bootstrap_weights(n,reps,seed):
    rng=np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(reps)])


def doc_ratio(numerator,denominator,weights):
    numerator=np.asarray(numerator,dtype=float); denominator=np.asarray(denominator,dtype=float)
    den=weights @ denominator
    samples=np.divide(weights @ numerator,den,out=np.full(len(weights),np.nan),where=den!=0)
    low,high,valid=interval(samples)
    return {'numerator':float(numerator.sum()),'denominator':float(denominator.sum()),
            'fraction':float(numerator.sum()/denominator.sum()) if denominator.sum() else None,
            'ci_low':low,'ci_high':high,'valid_bootstrap_replicates':valid}


class GoldTable:
    def __init__(self,docs,freq,reps,seed):
        self.docs=docs; self.freq=freq; self.n=len(docs)
        self.weights=bootstrap_weights(self.n,reps,seed)
        self.document=[]; self.concept=[]
        for i,d in enumerate(docs):
            if len(d['gold'])!=len(set(d['gold'])):raise ValueError('Duplicate gold concept in a document')
            self.document.extend([i]*len(d['gold'])); self.concept.extend(d['gold'])
        self.document=np.asarray(self.document,dtype=int)
        self.concept=np.asarray(self.concept,dtype=str)
        self.frequency=np.asarray([freq[c] for c in self.concept])
        self.bands={band:BandTable(self,band) for band in BANDS}

    def hits(self,predictions):
        if len(predictions)!=self.n:raise ValueError('Prediction/document count mismatch')
        sets=[set(p) for p in predictions]
        return np.asarray([float(c in sets[i]) for i,c in zip(self.document,self.concept)])

    def document_totals(self,values,mask=None):
        mask=np.ones(len(values),dtype=bool) if mask is None else mask
        return np.bincount(self.document[mask],weights=np.asarray(values)[mask],minlength=self.n)


class BandTable:
    def __init__(self,table,band):
        self.table=table
        self.mask=np.asarray([belongs(c,band,table.freq) for c in table.concept],dtype=bool)
        self.doc=table.document[self.mask]
        concepts=table.concept[self.mask]
        self.labels,self.label=np.unique(concepts,return_inverse=True)
        self.den=np.bincount(self.doc,minlength=table.n)
        self.label_den=np.bincount(self.label,minlength=len(self.labels))
        self.boot_den=table.weights @ self.den
        sparse=csr_matrix((np.ones(len(self.doc)),(self.doc,self.label)),shape=(table.n,len(self.labels)))
        self.boot_label_den=np.asarray((sparse.T @ table.weights.T).T)

    def estimates(self,all_hits):
        hits=np.asarray(all_hits)[self.mask]
        perdoc=np.bincount(self.doc,weights=hits,minlength=self.table.n)
        label_hits=np.bincount(self.label,weights=hits,minlength=len(self.labels))
        sparse=csr_matrix((hits,(self.doc,self.label)),shape=(self.table.n,len(self.labels)))
        boot_label_hits=np.asarray((sparse.T @ self.table.weights.T).T)
        micro=np.divide(self.table.weights @ perdoc,self.boot_den,
                        out=np.full(len(self.boot_den),np.nan),where=self.boot_den!=0)
        rates=np.divide(boot_label_hits,self.boot_label_den,out=np.zeros_like(boot_label_hits,dtype=float),
                        where=self.boot_label_den!=0)
        present=(self.boot_label_den>0).sum(axis=1)
        macro=np.divide(rates.sum(axis=1),present,out=np.full(len(present),np.nan),where=present!=0)
        point_micro=float(hits.sum()/self.den.sum()) if self.den.sum() else None
        point_macro=float(np.mean(label_hits/self.label_den)) if len(self.labels) else None
        return point_micro,point_macro,micro,macro

    def metric(self,hits):
        micro,macro,mb,lb=self.estimates(hits)
        ml,mh,mn=interval(mb); ll,lh,ln=interval(lb)
        return {'documents':self.table.n,'documents_with_band':int(np.count_nonzero(self.den)),
                'positives':int(self.den.sum()),'labels':len(self.labels),'hits':float(np.sum(hits[self.mask])),
                'recall_micro':micro,'recall_macro':macro,'micro_ci_low':ml,'micro_ci_high':mh,
                'macro_ci_low':ll,'macro_ci_high':lh,'valid_micro_bootstraps':mn,'valid_macro_bootstraps':ln,
                'low_support':int(self.den.sum())<50}

    def paired(self,new,old):
        micro,macro,mb,lb=self.estimates(np.asarray(new)-np.asarray(old))
        ml,mh,mn=interval(mb); ll,lh,ln=interval(lb)
        return {'difference':micro,'ci_low':ml,'ci_high':mh,'macro_difference':macro,
                'macro_ci_low':ll,'macro_ci_high':lh,'valid_bootstrap_replicates':mn,
                'valid_macro_bootstraps':ln,'positives':int(self.den.sum())}


def ols_effects(table,outcome,secondary=False):
    """Refit OLS under document bootstrap using per-document sufficient statistics."""
    n=table.n; doc=table.document
    lengths=np.log1p([d['content_tokens'] for d in table.docs])[doc]
    counts=np.asarray([len(d['gold']) for d in table.docs],dtype=float)[doc]
    columns=[np.ones(len(doc))]
    names=['intercept']
    if secondary:
        columns.extend([(table.frequency>0)&(table.frequency<=50),table.frequency==0])
        names.extend(['few_shot_vs_frequent','zero_shot_vs_frequent'])
    else:
        columns.append(table.frequency<=50); names.append('pooled_tail_vs_frequent')
    columns.extend([lengths-lengths.mean(),counts-counts.mean()])
    names.extend(['centered_log1p_tokens','centered_gold_count'])
    x=np.asarray(columns,dtype=float).T; y=np.asarray(outcome,dtype=float)
    p=x.shape[1]
    point,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
    gram=np.zeros((n,p,p)); rhs=np.zeros((n,p))
    np.add.at(gram,doc,x[:,:,None]*x[:,None,:]); np.add.at(rhs,doc,x*y[:,None])
    boot_gram=(table.weights @ gram.reshape(n,p*p)).reshape(-1,p,p)
    boot_rhs=table.weights @ rhs
    valid=np.linalg.matrix_rank(boot_gram)==p
    estimates=np.full((len(table.weights),p),np.nan)
    if valid.any():estimates[valid]=np.linalg.solve(boot_gram[valid],boot_rhs[valid,:,None])[:,:,0]
    output=[]
    for j,name in enumerate(names):
        low,high,number=interval(estimates[:,j])
        output.append({'term':name,'coefficient':float(point[j]) if rank==p else None,
                       'ci_low':low if rank==p else None,'ci_high':high if rank==p else None,
                       'valid_bootstrap_replicates':number,'rank_deficient_bootstraps':int((~valid).sum()),
                       'point_rank':int(rank),'columns':p,'status':'OK' if rank==p else 'UNSUPPORTED_RANK_DEFICIENT'})
    return output


def detectable_difference(numerator_difference,denominator,target_n):
    a=np.asarray(numerator_difference,dtype=float); b=np.asarray(denominator,dtype=float)
    if len(a)<2 or not b.sum():return {'assumed_target_documents':target_n,'mde_80pct_power':None}
    difference=float(a.sum()/b.sum())
    influence=(a-difference*b)/b.mean()
    sd=float(np.std(influence,ddof=1))
    multiplier=NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.8)
    return {'assumed_target_documents':target_n,'pilot_documents':len(a),'observed_difference':difference,
            'influence_sd':sd,'mde_80pct_power':float(multiplier*sd/np.sqrt(target_n)),
            'assumption':'Hypothetical population of this size with the same paired document variance and tail burden as dev; normal ratio approximation, two-sided alpha .05; no test records used'}
