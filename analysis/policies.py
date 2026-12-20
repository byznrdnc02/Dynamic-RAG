from math import ceil
from random import Random
from statistics import mean, median

METHODS = ('dense','hybrid','hybrid_reranking')

def random_policies(routes, seed):
    ids = sorted(routes)
    rng = Random(seed)
    matched = [routes[key] for key in ids]
    rng.shuffle(matched)
    return ({key:rng.choice(METHODS) for key in ids}, dict(zip(ids,matched)))

def oracle(scores, route, tolerance=1e-9):
    if set(scores) != set(METHODS):
        raise ValueError('Oracle requires all three valid scores')
    from evaluation.common import validate_score
    if not all(validate_score(score,tolerance)['valid'] for score in scores.values()):
        raise ValueError('Invalid oracle score')
    best = max(scores.values())
    winners = [key for key in METHODS if best-scores[key] <= tolerance]
    return {'best':best,'winners':winners,'tie':len(winners)>1,
            'agreement':route in winners,'regret':best-scores[route]}

def latency_summary(values):
    values = sorted(values)
    if not values:
        raise ValueError('Empty latency sample')
    return {'mean':mean(values),'median':median(values),'p95':values[ceil(.95*len(values))-1]}

def pair_by_paper(pairs):
    grouped = {}
    for paper, dynamic, fixed in pairs:
        grouped.setdefault(paper, []).append(dynamic-fixed)
    return {paper:mean(deltas) for paper,deltas in grouped.items()}
