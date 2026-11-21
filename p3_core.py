"""Gold-independent P3 selectors, scoring and literal-label matching."""
import hashlib
from collections import deque

import numpy as np
from sklearn.cluster import KMeans


def grids(freeze):
    s = freeze['selectors']
    return {
        'mmr': [(f'mmr:{value:g}', {'weight': value}) for value in s['mmr']['lambda_grid']],
        'cluster': [(f'cluster:{name}', {'variant': name}) for name in s['cluster']['grid_in_tie_order']],
        'candidate': [(f'candidate:{q}:{w}', {'q': q, 'weight': w})
                      for q, w in s['candidate_informed']['grid_in_tie_order']],
    }


def random_order(document_id, n, seed):
    identifier = int.from_bytes(hashlib.sha256(document_id.encode('utf-8')).digest()[:8], 'little')
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, identifier])))
    return rng.permutation(n)


def cosine_matrix(vectors):
    norms = np.linalg.norm(vectors, axis=1)
    v = np.divide(vectors, norms[:, None], out=np.zeros_like(vectors), where=norms[:, None] != 0)
    return np.clip(v @ v.T, -1, 1)


def mmr(vectors, k, weight):
    mean = vectors.mean(axis=0)
    den = np.linalg.norm(vectors, axis=1) * np.linalg.norm(mean)
    relevance = np.divide(vectors @ mean, den, out=np.zeros(len(vectors)), where=den != 0)
    similarities = cosine_matrix(vectors)
    selected = []
    for _ in range(k):
        redundancy = similarities[:, selected].max(axis=1) if selected else np.zeros(len(vectors))
        score = weight * relevance - (1 - weight) * redundancy
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    return sorted(selected)


def fit_clusters(vectors, k, spec):
    config = spec['selectors']['cluster']['kmeans']
    c = min(k, len(vectors) // 2)
    model = KMeans(n_clusters=c, n_init=config['n_init'], random_state=config['random_state'],
                   algorithm=config['algorithm'], init=config['init'], max_iter=config['max_iter'],
                   tol=config['tol']).fit(vectors)
    return model.labels_, model.cluster_centers_


def representatives(vectors, labels, centers, k, variant):
    kind, distance = variant.split('_')
    selected = []
    for group in np.unique(labels):
        indices = np.flatnonzero(labels == group)
        members = vectors[indices]
        if kind == 'centroid':
            center = centers[group]
            if distance == 'euclidean':
                costs = np.linalg.norm(members - center, axis=1)
            else:
                den = np.linalg.norm(members, axis=1) * np.linalg.norm(center)
                costs = 1 - np.divide(members @ center, den, out=np.zeros(len(members)), where=den != 0)
        elif distance == 'euclidean':
            costs = np.linalg.norm(members[:, None, :] - members[None, :, :], axis=2).sum(axis=1)
        else:
            costs = (1 - cosine_matrix(members)).sum(axis=1)
        selected.append(int(indices[np.argmin(costs)]))
    fallback = k - len(selected)
    selected += [i for i in range(len(vectors)) if i not in selected][:fallback]
    return sorted(selected), fallback


def candidate_select(similarities, k, q, weight):
    # Columns are in frozen R1 rank order. No label counts or gold enter this function.
    coverage = np.clip((1 + similarities[:, :q]) / 2, 0, 1)
    weights = np.ones(q) if weight == 'uniform' else 1 / np.log2(1 + np.arange(1, q + 1))
    best = np.zeros(q)
    selected = []
    for _ in range(k):
        gain = (np.maximum(coverage, best) - best) @ weights
        gain[selected] = -np.inf
        index = int(np.argmax(gain))
        selected.append(index)
        best = np.maximum(best, coverage[index])
    return sorted(selected)


def predict(scores, concept_ids, selected=None):
    if len(concept_ids) != len(set(concept_ids)) or list(concept_ids) != sorted(concept_ids):
        raise ValueError('Score columns must contain unique lexicographically sorted concept IDs')
    value = scores if scores.ndim == 1 else scores[selected].max(axis=0)
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite reader scores')
    return [str(concept_ids[i]) for i in np.argsort(-value, kind='stable')[:5]]


def token_coverage(windows, selected):
    spans = sorted((windows[i]['start'], windows[i]['end']) for i in selected)
    total = 0
    end = -1
    for start, stop in spans:
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    processed = sum(stop-start for start, stop in spans)
    return {'processed_source_tokens': processed, 'unique_source_tokens': total,
            'overlapping_pair': processed != total}


def duplication(vectors, selected):
    if len(selected) < 2:
        return 0.0
    sim = cosine_matrix(vectors[selected])
    np.fill_diagonal(sim, -np.inf)
    return float((sim.max(axis=1) > .95).mean())


def norm(text):
    return ' '.join(text.casefold().split())


class LiteralMatcher:
    """Aho-Corasick matching with P1's Unicode word boundaries; includes overlapping aliases."""
    def __init__(self, metadata):
        self.next = [{}]
        self.fail = [0]
        self.out = [[]]
        aliases = {}
        for concept, record in metadata.items():
            for text in record['prefLabel'] + record['altLabel']:
                alias = norm(text)
                if alias:
                    aliases.setdefault(alias, set()).add(concept)
        for alias, ids in sorted(aliases.items()):
            state = 0
            for char in alias:
                if char not in self.next[state]:
                    self.next[state][char] = len(self.next)
                    self.next.append({}); self.fail.append(0); self.out.append([])
                state = self.next[state][char]
            self.out[state].append((len(alias), sorted(ids)))
        queue = deque(self.next[0].values())
        while queue:
            parent = queue.popleft()
            for char, child in self.next[parent].items():
                queue.append(child)
                f = self.fail[parent]
                while f and char not in self.next[f]:
                    f = self.fail[f]
                self.fail[child] = self.next[f].get(char, 0)
                self.out[child].extend(self.out[self.fail[child]])

    @staticmethod
    def word(char):
        return char.isalnum() or char == '_'

    def match(self, text):
        text = norm(text)
        state = 0
        found = {}
        for pos, char in enumerate(text):
            while state and char not in self.next[state]:
                state = self.fail[state]
            state = self.next[state].get(char, 0)
            for length, ids in self.out[state]:
                start = pos + 1 - length
                if start and self.word(text[start-1]):
                    continue
                if pos + 1 < len(text) and self.word(text[pos+1]):
                    continue
                for concept in ids:
                    found[concept] = max(found.get(concept, 0), length)
        return found

    def predictions(self, windows):
        matches = [self.match(w['text']) for w in windows]
        result = {}
        for name, limit in [('full',len(windows)), ('lead2',2), ('lead4',4), ('lead8',8)]:
            best = {}
            for index, row in enumerate(matches[:limit]):
                for concept, length in row.items():
                    key = (-length, index, concept)
                    if concept not in best or key < best[concept]:
                        best[concept] = key
            ordered = sorted(best, key=best.get)
            result[name] = {'predictions': ordered[:5], 'matched_concepts': ordered}
        return result
