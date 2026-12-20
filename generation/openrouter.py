"""Explicitly armed live transport and a separate, network-free HTTP test path."""
import json
import math
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import httpx
from dotenv import dotenv_values

from generation.common import digest, utc
from validation.data import read

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / '.env'
CATALOG = read(ROOT / 'configs/endpoints.json')
URL = 'https://openrouter.ai/api/v1/chat/completions'


def openrouter_key():
    """Resolve only the required credential, without changing the process environment."""
    key = os.getenv('OPENROUTER_API_KEY', '').strip()
    if not key:
        values = dotenv_values(ENV_FILE, encoding='utf-8-sig', interpolate=False)
        key = (values.get('OPENROUTER_API_KEY') or '').strip()
    if not key:
        raise RuntimeError('OPENROUTER_API_KEY is missing or blank in the environment and project .env')
    return key


class Gateway:
    def __init__(self, database, budget, *, transport=None, approved=False, wait=time.sleep):
        if not math.isfinite(budget) or budget < 0:
            raise ValueError('Invalid USD budget')
        self.mock = isinstance(transport,httpx.MockTransport)
        if not self.mock and (transport is not None or approved is not True or budget <= 0
                or budget != read(ROOT / 'configs/experiment.json')['max_budget_usd']):
            raise PermissionError('Live use requires explicit approval and positive budget')
        self.key = None if self.mock else openrouter_key()
        self.transport, self.wait = transport, wait
        self.database, self.budget = database, budget
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS requests '
                       '(id TEXT PRIMARY KEY, fingerprint TEXT, reserved REAL, record TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS limits (id INTEGER PRIMARY KEY, mock INTEGER, usd REAL)')
            db.execute('INSERT OR IGNORE INTO limits VALUES (1,?,?)',(self.mock,budget))
            if db.execute('SELECT mock,usd FROM limits WHERE id=1').fetchone() != (self.mock,budget):
                raise ValueError('Ledger mode or budget mismatch')

    def reserve(self, key, fingerprint, amount):
        if not key or not math.isfinite(amount) or amount <= 0:
            raise ValueError('Invalid reservation')
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT fingerprint,record FROM requests WHERE id=?',(key,)).fetchone()
            if row:
                if row[0] != fingerprint:
                    raise ValueError('Request identity conflict')
                if row[1] is None:
                    raise RuntimeError('Pending request requires reconciliation')
                return json.loads(row[1])
            if db.execute('SELECT 1 FROM requests WHERE record IS NULL OR '
                          "json_extract(record,'$.unresolved')=1 LIMIT 1").fetchone():
                raise RuntimeError('Prior request requires reconciliation')
            used = db.execute('SELECT COALESCE(SUM(reserved),0) FROM requests').fetchone()[0]
            if used + amount > self.budget:
                raise PermissionError('Budget exceeded')
            db.execute('INSERT INTO requests VALUES (?,?,?,NULL)',(key,fingerprint,amount))

    def call(self, key, model, messages, params):
        ep = CATALOG[model]
        if set(params)-set(ep['params']) or not {'temperature','top_p','max_tokens'} <= params.keys():
            raise ValueError('Missing or unsupported parameters')
        if params['temperature'] != 0 or params['top_p'] != 1:
            raise ValueError('Unexpected sampling settings')
        if type(params['max_tokens']) is not int or params['max_tokens'] <= 0:
            raise ValueError('Invalid token limit')
        body = dict(model=model,messages=messages,**params,provider={
            'only':[ep['tag']],'allow_fallbacks':False,'require_parameters':True,
            'max_price':{'prompt':ep['input']*1e6,'completion':ep['output']*1e6}})
        ceiling = (len(json.dumps(body).encode())+1024)*ep['input'] + params['max_tokens']*ep['output']
        cached = self.reserve(key,digest(body),ceiling)
        if cached is not None:
            return dict(cached,resumed=True)
        headers = {} if self.mock else {'Authorization':'Bearer '+self.key}
        start,clock = utc(),time.perf_counter()
        attempts = []
        raw, answer, finish, error, usage = None,None,None,None,{}
        charge = ceiling
        unresolved = True
        with httpx.Client(transport=self.transport,timeout=90,trust_env=False) as client:
            for attempt in range(3):
                try:
                    response = client.post(URL,json=body,headers=headers)
                    status = response.status_code
                    attempts.append({'at':utc(),'status':status})
                    if status==429 and attempt<2:
                        self.wait(2**attempt)
                        continue
                    if status!=200:
                        error = f'HTTP {status}'
                        if status in (400,401,403,429):
                            charge = 0
                            unresolved = False
                        break
                    raw = response.json()
                    usage = raw['usage']
                    cost = usage.get('cost')
                    if type(cost) not in (float,int) or not math.isfinite(cost) or cost<0:
                        raise ValueError('Unreconciled cost')
                    charge = cost
                    unresolved = cost > ceiling
                    choice = raw['choices'][0]
                    finish = choice['finish_reason']
                    answer = (choice['message']['content'] or '').strip()
                    # OpenRouter can report Qwen reasoning tokens above the completion count.
                    # Retain both reported counts and leave derived visible tokens undefined.
                    reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
                    completion = usage.get('completion_tokens')
                    counters_valid = (type(reasoning) is int and reasoning >= 0 and
                                      type(completion) is int and completion >= 0)
                    usage = dict(usage, reasoning_tokens=reasoning,
                                 reasoning_exceeds_completion=(reasoning > completion
                                                               if counters_valid else None))
                    if finish!='stop' or not answer:
                        error = 'Incomplete answer'
                    if not raw.get('id') or any(type(usage.get(name)) is not int or usage[name]<0
                                               for name in ('prompt_tokens','completion_tokens')):
                        error = 'Missing request metadata'
                    if raw.get('model')!=model or raw.get('provider')!=ep['provider']:
                        error = 'Endpoint identity mismatch'
                    if cost>ceiling:
                        error = 'Reservation exceeded'
                    break
                except (httpx.HTTPError,ValueError,TypeError,KeyError,IndexError,AttributeError) as exc:
                    error = type(exc).__name__
                    attempts.append({'at':utc(),'error':error})
                    break
        meta = raw if isinstance(raw,dict) else {}
        record = dict(mock=self.mock,requested_model=model,returned_model=meta.get('model'),
                      provider=meta.get('provider'),response_id=meta.get('id'),parameters=params,
                      prompt=messages,prompt_sha256=digest(messages),started_utc=start,ended_utc=utc(),
                      generation_seconds=time.perf_counter()-clock,response=raw,answer=answer,
                      usage=usage,finish_reason=finish,error=error,attempts=attempt+1,unresolved=unresolved,
                      retry_history=attempts,resumed=False)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('UPDATE requests SET reserved=?,record=? WHERE id=?',
                       (charge,json.dumps(record,allow_nan=False),key))
        return record
