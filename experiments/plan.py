"""Plan or replay an authorized, local JSONL question set without LLM calls."""

import argparse
import json
import os
from pathlib import Path

from generation.common import MockClient, digest
from main import CFG, ROOT, messages
from router.frozen import route
from validation.data import read, sha

METHODS = ("dense", "hybrid", "hybrid_reranking")


def plan(rows):
    seen = set()
    for row in rows:
        qid = row["question_id"]
        if not qid or not row["question"].strip() or qid in seen:
            raise ValueError("Question IDs must be unique and questions must be nonempty")
        seen.add(qid)
        for method in METHODS:
            for model in CFG["models"]:
                yield dict(question_id=qid, paper=row["paper"], method=method, model=model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retrieve", action="store_true", help="Run real CPU retrieval with cached weights")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        parser.error("Provide at least one authorized local question")
    manifest = read(ROOT/"data/corpus_manifest.json")
    by_id = {row["question_id"]:row for row in rows}
    index = reranker = active_paper = active_question = None
    if args.retrieve:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from retrieval.common import PaperIndex, chunks_for, local_embedder, local_reranker
        config = CFG["retrieval"]
        embedder = local_embedder(config)
        reranker = local_reranker(config)
    cache = {}
    results = []
    for cell in plan(rows):
        row = by_id[cell["question_id"]]
        paper = row["paper"]
        if paper not in manifest:
            raise ValueError(f"Unknown archived paper ID: {paper}")
        if row.get("split") is not None and row["split"] != manifest[paper]["split"]:
            raise ValueError("Local row split differs from the fixed paper split")
        cell.update(dynamic_method=route(row["question"])["method"], status="planned")
        if args.retrieve:
            if paper != active_paper:
                entry = manifest[paper]
                pdf = args.pdf_dir/entry["original_filename"]
                if sha(pdf)!=entry["sha256"]:
                    raise ValueError(f"Incorrect PDF edition: {paper}")
                index = PaperIndex(chunks_for(pdf,paper,config),embedder,config,ROOT/".local/cache")
                active_paper = paper
            if row["question_id"] != active_question:
                cache.clear()
                active_question = row["question_id"]
            key = cell["method"]
            if key not in cache:
                cache[key] = index.retrieve(row["question"],key,reranker)
            chunks, timing = cache[key]
            prompt = messages(row["question"],chunks)
            response = MockClient().complete(cell["model"],prompt,CFG["generation"])
            cell.update(status="mock",context_sha256=digest(chunks),prompt_sha256=digest(prompt),
                        response=response,timing=timing)
        results.append(cell)
    destination = args.output.resolve()
    if not destination.is_relative_to((ROOT/".local").resolve()):
        parser.error("Write local runs under .local")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x",encoding="utf8") as stream:
        for item in results:
            stream.write(json.dumps(item,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
