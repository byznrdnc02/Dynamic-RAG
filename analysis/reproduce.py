"""Offline matched comparisons from the sealed, content-free score projection."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
import math
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("dense", "hybrid", "hybrid_reranking")
SHARED = {"context_recall", "context_relevance"}
METRICS = ("faithfulness", "answer_relevancy", "context_recall", "groundedness",
           "answer_relevance", "context_relevance")
DYNAMIC = "rerank_keywords_6"
RULES = "rules-v2"
COMPARISONS = ("always_dense", "always_hybrid", "always_hybrid_reranking", RULES,
               "uniform_random", "matched_random_dynamic", "matched_random_rules_v2")
SPLITS = {"train": (45, 9, 2426), "validation": (15, 3, 810),
          "historical_test": (15, 3, 810), "external_test": (30, 6, 1618)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values, seed, replicates=10000):
    """Percentiles with the same order-statistic indices as the manuscript audit."""
    if len(values) < 2:
        return None, None
    rng = Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(replicates))
    return draws[int(.025 * replicates)], draws[int(.975 * replicates) - 1]


class Pool:
    def __init__(self, split, routes, scores):
        self.split = split
        self.questions = {r["question_id"]: r["paper"] for r in routes}
        self.routes = {DYNAMIC: {r["question_id"]: r["final_route"] for r in routes},
                       RULES: {r["question_id"]: r["rules_v2_route"] for r in routes}}
        self.models = sorted({r["model"] for r in scores})
        self.counts = {name: Counter(choices.values()) for name, choices in self.routes.items()}
        raw = set()
        values = {}
        valid = 0
        for r in scores:
            q, model, method, metric = (r[k] for k in ("question_id", "model", "method", "metric"))
            key = q, model, method, metric
            if key in raw or self.questions[q] != r["paper"]:
                raise ValueError("Duplicate or mismatched score cell")
            raw.add(key)
            if r["state"] == "valid":
                value = float(r["score"])
                if not math.isfinite(value) or not -1e-9 <= value <= 1 + 1e-9:
                    raise ValueError("Invalid raw metric value")
                valid += 1
            elif r["state"] == "invalid" and not r["score"]:
                value = None
            else:
                raise ValueError("Invalid score state")
            unit = (q, None if metric in SHARED else model, method, metric)
            observation = (value, r["observation_id"])
            if values.setdefault(unit, observation) != observation:
                raise ValueError("Inconsistent reused context observation")
        q_total, papers, expected_valid = SPLITS[split]
        if (len(routes), len(self.questions), len(set(self.questions.values())), valid) != (
                q_total, q_total, papers, expected_valid):
            raise ValueError(f"Unexpected split coverage: {split}")
        if len(self.models) != 3 or raw != set(product(self.questions, self.models, METHODS, METRICS)):
            raise ValueError("Incomplete score matrix")
        self.values = {key: row[0] for key, row in values.items()}

    def units(self, metric):
        return product(sorted(self.questions), (None,) if metric in SHARED else self.models)

    def weights(self, name, q):
        if name in self.routes:
            return {self.routes[name][q]: 1.0}
        if name.startswith("always_"):
            return {name.removeprefix("always_"): 1.0}
        if name == "uniform_random":
            return dict.fromkeys(METHODS, 1/3)
        source = DYNAMIC if name == "matched_random_dynamic" else RULES
        return {m: n / len(self.questions) for m, n in self.counts[source].items()}

    def score_for(self, policy, metric, q, model):
        scores = [(self.values[q, model, m, metric], weight)
                  for m, weight in self.weights(policy, q).items()]
        if any(value is None for value, _ in scores):
            return None
        return sum(value * weight for value, weight in scores)


def reproduce(directory, output, replicates=10000):
    routes, scores = (read_csv(directory / f) for f in ("routes.csv", "scores.csv"))
    intervals, paper_rows, oracle = [], [], []
    for split in SPLITS:
        pool = Pool(split, [r for r in routes if r["split"] == split],
                    [s for s in scores if s["split"] == split])
        for metric in METRICS:
            for baseline in COMPARISONS:
                by_paper = defaultdict(list)
                for q, model in pool.units(metric):
                    a = pool.score_for(DYNAMIC, metric, q, model)
                    b = pool.score_for(baseline, metric, q, model)
                    if a is not None and b is not None:
                        by_paper[pool.questions[q]].append(a - b)
                values = [mean(by_paper[p]) for p in sorted(by_paper)]
                lo, hi = bootstrap(values, 20261209, replicates)
                base = dict(split=split, metric=metric, comparison=baseline)
                for paper in sorted(by_paper):
                    v = by_paper[paper]
                    paper_rows.append(dict(**base, paper=paper, n=len(v), mean_delta=mean(v)))
                intervals.append(dict(**base, papers=len(values), n=sum(map(len, by_paper.values())),
                                      mean_delta=mean(values) if values else None, ci95_lower=lo,
                                      ci95_upper=hi, replicates=replicates, seed=20261209,
                                      interpretation="descriptive_few_clusters" if len(values)<10 else "descriptive"))
            regret = []
            ties = unique = unique_hits = 0
            for q, model in pool.units(metric):
                scores_by_method = {m: pool.values[q, model, m, metric] for m in METHODS}
                if None in scores_by_method.values():
                    continue
                best = max(scores_by_method.values())
                tied = [m for m,x in scores_by_method.items() if abs(x-best) <= 1e-9]
                method = pool.routes[DYNAMIC][q]
                regret.append(best - scores_by_method[method])
                ties += len(tied) > 1
                unique += len(tied) == 1
                unique_hits += len(tied) == 1 and method in tied
            oracle.append(dict(split=split, metric=metric, n=len(regret), tied_maximum=ties,
                               unique_maximum=unique, unique_hits=unique_hits,
                               mean_regret=mean(regret) if regret else None))
    for name, rows in (("paper_bootstrap_ci.csv", intervals), ("paired_paper_deltas.csv", paper_rows),
                       ("oracle_recomputed.csv", oracle)):
        write_csv(output / name, rows)
    return intervals


def verify(recomputed, archived, *, keys=("split","metric","comparison")):
    baseline = {tuple(r[k] for k in keys): r for r in read_csv(archived)}
    if len(baseline) != len(recomputed):
        raise ValueError(f"Unexpected archive row count: {archived.name}")
    for row in recomputed:
        key = tuple(row[k] for k in keys)
        ref = baseline.pop(key)
        for k, v in row.items():
            if v is None:
                equal = not ref[k]
            elif type(v) is float:
                equal = math.isclose(v, float(ref[k]), abs_tol=1e-10, rel_tol=0)
            else:
                equal = str(v) == ref[k]
            if not equal:
                raise ValueError(f"Archive discrepancy: {key}, {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-archive", action="store_true")
    args = parser.parse_args()
    directory = ROOT / "results"
    if args.output.resolve().is_relative_to(directory.resolve()):
        parser.error("Choose an output directory outside the sealed results")
    intervals = reproduce(directory, args.output)
    if args.verify_archive:
        verify(intervals, directory / "paper_bootstrap_ci.csv")
        paper = read_csv(args.output / "paired_paper_deltas.csv")
        for row in paper:
            row["mean_delta"] = float(row["mean_delta"])
        verify(paper, directory / "paired_paper_deltas.csv", keys=("split","metric","comparison","paper"))
        print(f"Verified {len(intervals)} bootstrap intervals and {len(paper)} paper rows")


if __name__ == "__main__":
    main()
