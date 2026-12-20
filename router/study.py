"""Development-only, label-free sensitivity audit of the frozen rules."""
from collections import Counter
from router.legacy import analyze_query, AdaptiveRouter
from validation.data import read


def classify(features, technical=.14, keyword=.72, drop=None):
    f = features
    terms = 0 if drop == 'technical' else f.technical_term_count
    relational = drop != 'relations'
    reasons = []
    if relational and f.multi_hop_signal and f.keyword_count >= 4 and (terms >= 1 or f.word_count >= 8):
        reasons.append('R1')
    if relational and f.question_type in ('comparison','relationship') and f.keyword_count >= 4:
        reasons.append('R2')
    if relational and f.relation_cue_count and f.keyword_count >= 5 and f.word_count >= 10:
        reasons.append('R3')
    if reasons:
        return 'hybrid_reranking', reasons
    if terms >= 2:
        reasons.append('H1')
    if drop != 'technical' and f.word_count >= 7 and f.technical_term_density >= technical:
        reasons.append('H2')
    if drop != 'density' and f.keyword_density >= keyword:
        reasons.append('H3')
    return ('hybrid', reasons) if reasons else ('dense',['default'])


def study(root, split):
    if split not in ('train','validation'):
        raise PermissionError('Only development data allowed')
    rows = read(root/'datasets'/f'{split}.json')
    allowed = set(read(root/'datasets/split.json')['groups'][split])
    if any(r['split'] != split or r['paper'] not in allowed for r in rows):
        raise ValueError('Contaminated split')
    variants = {'baseline':{},'tech_low':{'technical':.12},'tech_high':{'technical':.16},
                'keyword_low':{'keyword':.68},'keyword_high':{'keyword':.76},
                **{f'without_{key}':{'drop':key} for key in ('technical','relations','density')}}
    features = [analyze_query(row['question']) for row in rows]
    baseline = [AdaptiveRouter().route(row['question']).strategy for row in rows]
    result = {}
    for name, settings in variants.items():
        routes = [classify(f,**settings)[0] for f in features]
        if name == 'baseline' and routes != baseline:
            raise ValueError('rules-v2 parity failure')
        result[name] = {'settings':settings,'counts':dict(Counter(routes)),
                        'changed':sum(a!=b for a,b in zip(routes,baseline,strict=True))}
    return result
