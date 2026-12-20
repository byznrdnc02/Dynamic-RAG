"""Release entry point for the hash-verified research policy."""

from dataclasses import asdict
from pathlib import Path
from router.legacy import analyze_query
from router.study import classify
from validation.data import read

CONFIG = Path(__file__).resolve().parents[1] / "configs/router.json"


def choose_method(f, setting, drop=None):
    selected,reasons=classify(f,technical=setting['technical'],keyword=setting['keyword'],drop=drop)
    if selected=='hybrid_reranking' and (f.keyword_count<setting['rerank_min_keywords'] or
                                        len(reasons)<setting['rerank_min_rules']):
        return classify(f,technical=setting['technical'],keyword=setting['keyword'],drop='relations')
    return selected,reasons


def route(question):
    config = read(CONFIG)
    features = analyze_query(question)
    method, reasons = choose_method(features, config["settings"])
    return {"policy": config["name"], "method": method, "reasons": reasons,
            "features": asdict(features)}
