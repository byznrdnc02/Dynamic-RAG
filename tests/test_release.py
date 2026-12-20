
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.reproduce import METRICS, Pool, ROOT, bootstrap, read_csv
from evaluation.common import Evaluation, INPUTS, validate_score
from generation.common import MockClient
from main import CFG, messages, validate_pdfs
from router.frozen import choose_method, route
from router.legacy import analyze_query
from router.study import classify
from validation.data import read, sha


class StudyTests(unittest.TestCase):
    def test_frozen_sources(self):
        config = read(ROOT / "configs/router.json")
        self.assertEqual(config["name"], "rerank_keywords_6")
        for entry, expected in config["feature_and_rule_sources"].items():
            self.assertEqual(sha(ROOT / entry), expected)

    def test_under_length_rerank_reclassified(self):
        from dataclasses import replace
        settings = read(ROOT / "configs/router.json")["settings"]
        features = analyze_query("A comparison of methods")
        for k in (5, 6):
            instance = replace(features, keyword_count=k, question_type="comparison")
            self.assertEqual(classify(instance)[0], "hybrid_reranking")
            result = choose_method(instance, settings)
            self.assertEqual(result[0] == "hybrid_reranking", k==6)
        self.assertEqual(route("")["method"], "dense")

    def test_pdf_manifest_and_split(self):
        corpus = read(ROOT / "data/corpus_manifest.json")
        self.assertEqual(len(corpus),21)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(len(validate_pdfs(Path(d))["missing"]),21)
        routes = read_csv(ROOT/"results/routes.csv")
        self.assertEqual(len({(r["paper"],r["split"]) for r in routes}),21)

    def test_score_matrix_and_generation(self):
        routes = read_csv(ROOT/"results/routes.csv")
        scores = read_csv(ROOT/"results/scores.csv")
        generation = read_csv(ROOT/"results/generation_metadata.csv")
        keys = {(r["split"],r["question_id"],r["model"],r["method"]):r for r in generation}
        self.assertEqual((len(scores),len(generation),len(keys)),(5670,945,945))
        for row in scores:
            key = tuple(row[field] for field in ("split","question_id","model","method"))
            self.assertEqual(keys[key]["record_id"],row["record_id"])
            self.assertEqual(keys[key]["finish_reason"],"stop")
        splits = {r["split"] for r in scores}
        for split in splits:
            Pool(split,[r for r in routes if r["split"]==split],[r for r in scores if r["split"]==split])
        self.assertEqual(sum(r["state"]=="valid" for r in scores),5664)

    def test_mock_prompt_and_context_cache(self):
        prompt = messages("What is the evidence?",[{"chunk_id":"unit","text":"Fictional evidence."}])
        self.assertEqual(prompt[0]["content"],CFG["system_prompt"])
        self.assertIn("[unit] Fictional evidence.",prompt[1]["content"])
        self.assertEqual(MockClient().complete(CFG["models"][0],prompt,CFG["generation"])["answer"],"[MOCK]")
        evaluator = Evaluation({k:lambda **_: 1.0 for k in INPUTS},"test")
        sample = dict(question="q", answer="a", reference="r", contexts=["c"])
        for metric in METRICS:
            self.assertTrue(evaluator.score(metric,sample)["valid"])
            self.assertEqual(evaluator.score(metric,sample)["cache_hit"],
                             metric in {"context_recall","context_relevance"})
        self.assertFalse(validate_score(float("nan"))["valid"])
        self.assertFalse(validate_score(1.01)["valid"])

    def test_local_experiment_plan(self):
        from experiments.plan import plan
        row = dict(question_id="D::Q1", question="Test question?", paper="BERT")
        self.assertEqual(len(list(plan([row]))), 9)
        with self.assertRaises(ValueError):
            list(plan([row, row]))

    def test_cluster_bootstrap_determinism(self):
        self.assertEqual(bootstrap([0.0,1.0],27,100),bootstrap([0.0,1.0],27,100))
        self.assertEqual(bootstrap([0.5],27,100),(None,None))

    def test_http_mock_and_live_guard(self):
        import httpx
        from generation.openrouter import Gateway
        key = CFG["models"][0]
        params = CFG["generation"]
        called = []
        def mocked(request):
            import json
            body = json.loads(request.content)
            self.assertFalse(body["provider"]["allow_fallbacks"])
            self.assertFalse("Authorization" in request.headers)
            called.append(request.method)
            return httpx.Response(200,json={"id":"test","model":key,"provider":"Google AI Studio",
                "choices":[{"message":{"content":"mock answer"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":2,"completion_tokens":3,"cost":0}})
        with tempfile.TemporaryDirectory() as d, patch("generation.openrouter.openrouter_key",side_effect=AssertionError):
            path = Path(d)/"ledger.sqlite"
            with self.assertRaises(PermissionError):
                Gateway(path, 0)
            client = Gateway(path, .1, transport=httpx.MockTransport(mocked))
            prompt = [{"role":"user","content":"Synthetic request"}]
            self.assertFalse(client.call("unit",key,prompt,params)["error"])
            self.assertTrue(client.call("unit",key,prompt,params)["resumed"])
            self.assertEqual(called,["POST"])


if __name__ == "__main__":
    unittest.main()

