"""Label-blind P4 selectors. Inputs contain no gold labels or frequencies."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from p3_core import cosine_matrix, fit_clusters

RCD_GRID = ((1,1,1), (1,1,0), (1,0,1), (0,1,1), (0,1,0), (0,0,1))
GRAPH_GRID = (.5,.6,.7,.8,.9,.95)
PGR_GRID = (0.,.2,.4,.6,.8,1.)


def validate_vectors(vectors, k):
    v = np.asarray(vectors)
    if v.ndim != 2 or not np.isfinite(v).all() or not 0 < k <= len(v):
        raise ValueError('Invalid vectors or selection budget')
    return v


def relevance(vectors):
    v = np.asarray(vectors)
    mean = v.mean(axis=0)
    den = np.linalg.norm(v,axis=1)*np.linalg.norm(mean)
    return np.divide(v@mean, den, out=np.zeros(len(v)), where=den!=0)


def centrality_order(vectors):
    return np.argsort(-relevance(vectors),kind='stable').tolist()


def k_center(vectors,k):
    v = validate_vectors(vectors,k)
    distance = 1-cosine_matrix(v)
    selected = [centrality_order(v)[0]]
    while len(selected)<k:
        score = distance[:,selected].min(axis=1)
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    return sorted(selected)


def largest_cluster(vectors,k,freeze):
    v = validate_vectors(vectors,k)
    labels,centers = fit_clusters(v,k,freeze)
    groups = [np.flatnonzero(labels==g) for g in np.unique(labels)]
    groups.sort(key=lambda ids:(-len(ids),int(ids[0])))
    order=[]
    for ids in groups:
        distance=np.linalg.norm(v[ids]-centers[labels[ids[0]]],axis=1)
        order.extend(ids[np.argsort(distance,kind='stable')].tolist())
    return sorted(order[:k])


def rcd(vectors,k,weights):
    v=validate_vectors(vectors,k).astype(np.float64)
    if tuple(weights) not in RCD_GRID:raise ValueError('Unregistered RCD configuration')
    kernel=(1+cosine_matrix(v))/2
    rel=(1+relevance(v))/2
    a,b,c=weights
    selected=[]; coverage=np.zeros(len(v))
    for _ in range(k):
        gain=a*rel/k+b*np.maximum(kernel-coverage[:,None],0).sum(axis=0)/len(v)
        if c:
            # Schur complements give the exact logdet marginal of I+K_S.
            if selected:
                matrix=np.eye(len(selected))+kernel[np.ix_(selected,selected)]
                cross=kernel[np.ix_(selected,np.arange(len(v)))]
                solved=np.linalg.solve(matrix,cross)
                residual=1+np.diag(kernel)-(cross*solved).sum(axis=0)
            else:residual=1+np.diag(kernel)
            if (residual<=0).any():raise ValueError('Nonpositive RCD Schur complement')
            gain=gain+c*np.log(residual)/(k*np.log(2))
        gain[selected]=-np.inf
        chosen=int(np.argmax(gain));selected.append(chosen)
        coverage=np.maximum(coverage,kernel[:,chosen])
    return sorted(selected)


def graphcluster(vectors,k,threshold):
    v=validate_vectors(vectors,k)
    if threshold not in GRAPH_GRID:raise ValueError('Unregistered GraphCluster threshold')
    adjacency=cosine_matrix(v)>=threshold
    np.fill_diagonal(adjacency,False)
    _,labels=connected_components(csr_matrix(adjacency),directed=False)
    rel=relevance(v)
    groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
    groups.sort(key=lambda ids:(-float(rel[ids].max()),int(ids[0])))
    queues=[]
    for ids in groups:
        local=relevance(v[ids])
        queues.append(ids[np.argsort(-local,kind='stable')].tolist())
    chosen=[];depth=0
    while len(chosen)<k:
        for group in queues:
            if depth<len(group):chosen.append(group[depth])
            if len(chosen)==k:break
        depth+=1
    return sorted(chosen)


def pagerank(tfidf,tolerance=1e-6,max_iterations=10000):
    """Document-local graph with the P4-normalized positional and centroid priors."""
    n=tfidf.shape[0]
    if not n:return np.empty(0),np.empty((0,0)),0
    similarity=np.clip((tfidf@tfidf.T).toarray(),0,1)
    center=np.asarray(tfidf.mean(axis=0)).ravel()
    norms=np.sqrt(np.asarray(tfidf.multiply(tfidf).sum(axis=1)).ravel())
    den=norms*np.linalg.norm(center)
    cent=np.divide(np.asarray(tfidf@center).ravel(),den,out=np.zeros(n),where=den!=0)
    def normalized(x):return x/x.sum() if x.sum()>0 else np.full(n,1/n)
    prior=.4*normalized(np.exp(-.015*np.arange(n)))+.6*normalized(cent)
    prior=normalized(prior)
    graph=np.where(similarity>=.10,similarity,0.)
    np.fill_diagonal(graph,0)
    rows=graph.sum(axis=1)
    transition=np.divide(graph,rows[:,None],out=np.zeros_like(graph),where=rows[:,None]!=0)
    dangling=rows==0;rank=prior.copy()
    for iteration in range(1,max_iterations+1):
        new=.15*prior+.85*(transition.T@rank+rank[dangling].sum()*prior)
        if np.abs(new-rank).sum()<tolerance:
            return new,similarity,iteration
        rank=new
    raise RuntimeError('PGR PageRank failed to converge; no document may be dropped')


def pgr_select(rank,similarity,source_lengths,native_lengths,budget,capacity,weight):
    if weight not in PGR_GRID:raise ValueError('Unregistered PGR configuration')
    source_lengths=np.asarray(source_lengths,dtype=int)
    native_lengths=np.asarray(native_lengths,dtype=int)
    if len(rank)!=len(source_lengths) or np.any(source_lengths<=0):
        raise ValueError('Invalid sentence lengths')
    importance=rank/rank.max() if len(rank) and rank.max()>0 else np.zeros(len(rank))
    selected=[];used=0
    available=(native_lengths<=capacity)&(source_lengths<=budget)
    while available.any():
        redundant=similarity[:,selected].max(axis=1) if selected else np.zeros(len(rank))
        score=weight*importance-(1-weight)*redundant
        feasible=available&(source_lengths+used<=budget)
        if not feasible.any():break
        score[~feasible]=-np.inf
        i=int(np.argmax(score));selected.append(i);available[i]=False;used+=int(source_lengths[i])
    return {'selected':sorted(selected),'source_tokens':used,'unfilled_tokens':budget-used,
            'native_capacity_skipped':int((native_lengths>capacity).sum()),
            'over_budget_sentence_count':int((source_lengths>budget).sum()),
            'empty_selection':not selected}


def grid_names():
    return {'rcd':[('rcd:'+''.join(map(str,w)),w) for w in RCD_GRID],
            'graphcluster':[(f'graphcluster:{t:g}',t) for t in GRAPH_GRID],
            'pgr_sentence':[(f'pgr:{w:g}',w) for w in PGR_GRID]}
