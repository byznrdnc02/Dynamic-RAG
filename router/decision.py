from time import perf_counter
from router.legacy import AdaptiveRouter, ROUTER_RULES
from router.study import classify

def decide(question_id, question):
    start = perf_counter()
    decision = AdaptiveRouter().route(question)
    return {'question_id': question_id, **decision.to_dict(),
            'rules': ROUTER_RULES, 'triggered':classify(decision.features)[1],
            'router_seconds': perf_counter() - start}
