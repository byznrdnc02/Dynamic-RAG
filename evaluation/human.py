from collections import Counter


def agreement(first, second, levels=3):
    """Mappings keyed by blinded item ID. Quadratic weighted kappa for ordinal items."""
    if not first or first.keys()!=second.keys() or levels < 2:
        raise ValueError('Matched nonempty ratings required')
    if any(type(x) is not int or not 0 <= x < levels for x in [*first.values(),*second.values()]):
        raise ValueError('Invalid human score')
    a,b = Counter(first.values()),Counter(second.values())
    n = len(first)
    observed = sum((first[i]-second[i])**2 for i in first)/n
    expected = sum(c*d*(x-y)**2 for x,c in a.items() for y,d in b.items())/(n*n)
    return {'n':n,'raw_agreement':sum(first[i]==second[i] for i in first)/n,
            'weighted_kappa':1-observed/expected if expected else None}
