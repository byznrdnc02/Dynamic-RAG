"""Command-line entry points for routing and local PDF retrieval."""

import argparse
import json
import os
from pathlib import Path

from generation.common import MockClient, digest
from router.frozen import route
from validation.data import read, sha

ROOT = Path(__file__).resolve().parent
CFG = read(ROOT / "configs/experiment.json")


def messages(question, chunks):
    context = "\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in chunks)
    return [{"role":"system","content":CFG["system_prompt"]},
            {"role":"user","content":CFG["user_prompt_template"].format(context=context, question=question)}]


def validate_pdfs(directory):
    manifest = read(ROOT / "data/corpus_manifest.json")
    missing = []
    mismatches = []
    for paper, row in manifest.items():
        path = directory / row["original_filename"]
        if not path.is_file():
            missing.append(paper)
        elif sha(path) != row["sha256"]:
            mismatches.append(paper)
    return {"checked":len(manifest), "missing":missing, "hash_mismatch":mismatches}


def retrieve(question, method, pdf, paper, cache, offline=True):
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from retrieval.common import PaperIndex, chunks_for, local_embedder, local_reranker

    cfg = CFG["retrieval"]
    index = PaperIndex(chunks_for(pdf, paper, cfg), local_embedder(cfg), cfg, cache)
    reranker = local_reranker(cfg) if method=="hybrid_reranking" else None
    return index.retrieve(question, method, reranker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    routing = subs.add_parser("route", help="Select a strategy without models or an API")
    routing.add_argument("question")
    data = subs.add_parser("check-pdfs", help="Verify locally acquired PDF editions")
    data.add_argument("directory", type=Path)
    demo = subs.add_parser("retrieve", help="Retrieve from a single local PDF")
    demo.add_argument("--pdf", type=Path, required=True)
    demo.add_argument("--paper", required=True)
    demo.add_argument("--question", required=True)
    demo.add_argument("--method", choices=("dynamic","dense","hybrid","hybrid_reranking"), default="dynamic")
    demo.add_argument("--cache", type=Path, default=ROOT/".local/cache")
    demo.add_argument("--allow-model-download", action="store_true", help="Allow pinned Hugging Face downloads")
    demo.add_argument("--mock-answer", action="store_true", help="Exercise the research prompt without an API")
    args = parser.parse_args()
    if args.command == "route":
        answer = route(args.question)
    elif args.command == "check-pdfs":
        answer = validate_pdfs(args.directory)
    else:
        decision = route(args.question)
        method = decision["method"] if args.method=="dynamic" else args.method
        chunks, times = retrieve(args.question,method,args.pdf,args.paper,args.cache,
                                 offline=not args.allow_model_download)
        answer = dict(method=method, chunks=[{k:v for k,v in c.items() if k!="text"} for c in chunks],
                      timings=times,context_sha256=digest(chunks))
        if args.mock_answer:
            prompt = messages(args.question,chunks)
            answer["mock"] = MockClient().complete(CFG["models"][0],prompt,CFG["generation"])
            answer["prompt_sha256"] = digest(prompt)
    print(json.dumps(answer,ensure_ascii=False,indent=2))
    if args.command == "check-pdfs" and (answer["missing"] or answer["hash_mismatch"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
