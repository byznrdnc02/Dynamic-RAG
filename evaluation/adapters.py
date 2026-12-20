"""Six real metric implementations. The gateway controls all model I/O."""
import asyncio
from importlib.metadata import version
from statistics import mean
from threading import RLock

from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness
from trulens.feedback.llm_provider import LLMProvider
from trulens.core.feedback.feedback import GroundednessConfigs

from evaluation.common import Evaluation, CONTEXT_METRICS
from generation.common import digest


def strict_ragas_schema(schema):
    """Serialize Pydantic's RAGAS response schema for the OpenAI endpoint."""
    definitions = schema.get('$defs', {})

    def normalize(node, references=()):
        if isinstance(node, list):
            return [normalize(item, references) for item in node]
        if not isinstance(node, dict):
            return node
        if '$ref' in node:
            ref = node['$ref']
            name = ref.removeprefix('#/$defs/')
            if ref == name or name not in definitions or name in references:
                raise ValueError('Unsupported RAGAS schema reference')
            return normalize(definitions[name], (*references, name))
        result = {key: normalize(value, references) for key, value in node.items()
                  if key not in ('$defs', 'default')}
        if result.get('type') == 'object':
            result['additionalProperties'] = False
            result['required'] = list(result.get('properties', {}))
        return result

    return normalize(schema)


class MiniLM(BaseRagasEmbedding):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def embed_text(self, text, **kwargs):
        return self.encoder.encode([text],normalize_embeddings=True)[0].tolist()

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


class Judge(InstructorBaseRagasLLM):
    def __init__(self, gateway, cfg):
        self.gateway = gateway
        self.model = cfg['judge']
        self.params = cfg['judge_parameters']
        self.lock = RLock()
        self.calls = {}

    def respond(self, messages, schema=None, *, strict_ragas=False):
        params = dict(self.params)
        if schema:
            wire_schema = schema.model_json_schema()
            response_schema = {'name': schema.__name__, 'schema': wire_schema}
            if strict_ragas:
                response_schema.update(schema=strict_ragas_schema(wire_schema), strict=True)
            params['response_format'] = {'type':'json_schema','json_schema':response_schema}
        with self.lock:
            prompt = digest([self.scope,messages,params])
            index = self.calls.get(prompt,0)
            self.calls[prompt] = index+1
            key = f'judge:{prompt}:{index}'
            self.request_ids.append(key)
            result = self.gateway.call(key,self.model,messages,params)
            if result['error']:
                raise RuntimeError(result['error'])
            return result['answer']

    def generate(self, prompt, response_model, **kwargs):
        answer = self.respond([{'role':'user','content':prompt}],response_model,strict_ragas=True)
        return response_model.model_validate_json(answer)

    async def agenerate(self, prompt, response_model, **kwargs):
        return self.generate(prompt,response_model,**kwargs)


class Direct:
    def run_in_pace(self, func, **kwargs):
        return func(**kwargs)


class Provider(LLMProvider):
    def _create_chat_completion(self,prompt=None,messages=None,response_format=None,**kwargs):
        if kwargs.pop('temperature',0)!=0 or kwargs:
            raise ValueError('Unexpected TruLens parameters')
        return self._judge.respond(messages or [{'role':'user','content':prompt}],response_format)


class Metrics(Evaluation):
    def __init__(self,gateway,encoder,cfg,run_id):
        self.judge = Judge(gateway,cfg)
        self.mock = gateway.mock
        self.run_id = run_id
        provider = Provider.model_construct(model_engine=cfg['judge'],endpoint=Direct())
        object.__setattr__(provider,'_judge',self.judge)
        faith = Faithfulness(llm=self.judge)
        recall = ContextRecall(llm=self.judge)
        relevant = AnswerRelevancy(llm=self.judge,embeddings=MiniLM(encoder),strictness=3)
        ground_cfg = GroundednessConfigs(use_sent_tokenize=False,filter_trivial_statements=False)

        def value(coroutine):
            return float(asyncio.run(coroutine).value)

        def context_relevance(question,contexts):
            return mean(float(provider.context_relevance_with_cot_reasons(
                question=question,context=text,temperature=0)[0]) for text in contexts)

        callbacks = {
            'faithfulness':lambda question,answer,contexts:value(faith.ascore(
                user_input=question,response=answer,retrieved_contexts=contexts)),
            'context_recall':lambda question,reference,contexts:value(recall.ascore(
                user_input=question,reference=reference,retrieved_contexts=contexts)),
            'answer_relevancy':lambda question,answer:value(relevant.ascore(
                user_input=question,response=answer)),
            'groundedness':lambda answer,contexts:float(provider.groundedness_measure_with_cot_reasons(
                source='\n\n'.join(contexts),statement=answer,groundedness_configs=ground_cfg,
                temperature=0)[0]),
            'answer_relevance':lambda question,answer:float(provider.relevance_with_cot_reasons(
                prompt=question,response=answer,temperature=0)[0]),
            'context_relevance':context_relevance}
        protocol = digest([cfg,run_id,self.mock,version('ragas'),version('trulens-feedback'),
                           'ragas_strict_wire_schema_v1'])
        super().__init__(callbacks,protocol,cfg['metric_tolerance'])

    def score(self,metric,sample):
        with self._serial:
            identity = None if metric in CONTEXT_METRICS else sample['record_id']
            self.judge.scope = [self.protocol_id,metric,identity]
            self.judge.calls.clear()
            self.judge.request_ids = []
            result = super().score(metric,sample)
            return dict(result,mock=self.mock,run_id=self.run_id,request_ids=self.judge.request_ids)

    _serial = RLock()
