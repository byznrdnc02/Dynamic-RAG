"""Shared prompt and auditable mock transport."""
import hashlib
import json
from datetime import datetime, timezone
from time import perf_counter

SYSTEM = ('Answer using only the supplied paper context. If insufficient, say '
          '"This information is not available in the provided document."')
USER = 'CONTEXT:\n{context}\nQUESTION:\n{question}'

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat()

class MockClient:
    supported = {'temperature','top_p','max_tokens'}

    def complete(self, model, messages, params):
        return {'id': 'mock-' + digest([model,messages,params])[:16], 'model':model,
                'provider':'mock', 'answer':'[MOCK]', 'finish_reason':'stop',
                'usage':{'prompt_tokens':None,'completion_tokens':None,
                         'reasoning_tokens':None,'cost':0}}

def generate(client, model, question, chunks, params, *, request_id=None):
    context = '\n\n'.join(f"[{chunk['chunk_id']}] {chunk['text']}" for chunk in chunks)
    messages = [{'role':'system','content':SYSTEM},
                {'role':'user','content':USER.format(context=context,question=question)}]
    if type(client) is not MockClient:
        from generation.openrouter import Gateway
        if not isinstance(client,Gateway) or not request_id:
            raise ValueError('Gateway requests require a stable identifier')
        return dict(client.call(request_id,model,messages,params),context=context,
                    context_sha256=digest(chunks),template_sha256=digest([SYSTEM,USER]))
    if set(params) - client.supported:
        raise ValueError('Unsupported generation parameters')
    started = utc()
    clock = perf_counter()
    raw, answer, error = None, None, None
    try:
        raw = client.complete(model, messages, params)
        answer = raw['answer'].strip()
        if raw['finish_reason'] != 'stop' or not answer:
            error = 'Incomplete or empty generation'
    except Exception as exc:
        error = type(exc).__name__
    return {'requested_model':model,'returned_model':(raw or {}).get('model'),
            'provider':(raw or {}).get('provider'),'response_id':(raw or {}).get('id'),
            'mock':True,'prompt':messages,'prompt_sha256':digest(messages),
            'template_sha256':digest([SYSTEM,USER]),'context':context,
            'context_sha256':digest(chunks),'parameters':params,'started_utc':started,
            'ended_utc':utc(),'generation_seconds':perf_counter()-clock,
            'finish_reason':(raw or {}).get('finish_reason'),'usage':(raw or {}).get('usage'),
            'response':raw,'answer':answer,'error':error,'attempts':1,'retry_history':[]}
