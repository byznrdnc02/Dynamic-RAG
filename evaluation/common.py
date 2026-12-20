from math import isfinite
from time import perf_counter
from generation.common import digest

INPUTS = {
    'faithfulness': ('question','answer','contexts'),
    'answer_relevancy': ('question','answer'),
    'context_recall': ('question','reference','contexts'),
    'groundedness': ('answer','contexts'),
    'answer_relevance': ('question','answer'),
    'context_relevance': ('question','contexts'),
}
CONTEXT_METRICS = {'context_recall','context_relevance'}

def validate_score(value, tolerance=1e-9):
    valid = (type(value) in (int,float) and isfinite(value)
             and -tolerance <= value <= 1+tolerance)
    raw = repr(value) if type(value) is float and not isfinite(value) else value
    return {'raw':raw,'valid':valid}

class Evaluation:
    def __init__(self, callbacks, protocol_id, tolerance=1e-9):
        if set(callbacks) != set(INPUTS):
            raise ValueError('Metric callbacks must implement all six input contracts')
        self.callbacks, self.protocol_id, self.tolerance = callbacks, protocol_id, tolerance
        self.context_cache = {}

    def score(self, metric, sample):
        inputs = {key: sample[key] for key in INPUTS[metric]}
        shared = metric in CONTEXT_METRICS
        key = digest([self.protocol_id, metric, inputs])
        if shared and key in self.context_cache:
            return {**self.context_cache[key], 'cache_hit':True, 'evaluation_seconds':0.0}
        start = perf_counter()
        error = None
        try:
            result = validate_score(self.callbacks[metric](**inputs), self.tolerance)
        except PermissionError:
            raise
        except Exception as exc:
            result = validate_score(None, self.tolerance)
            error = type(exc).__name__
        record = {**result,'metric':metric,'protocol':self.protocol_id,'inputs_sha256':key,
                  'evaluation_seconds':perf_counter()-start,'cache_hit':False,'error':error}
        if shared and record['valid']:
            self.context_cache[key] = record
        return record
