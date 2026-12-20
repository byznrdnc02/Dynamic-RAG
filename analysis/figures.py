"""Regenerate the publication-quality forest, Pareto, and latency exhibits."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from analysis.reproduce import ROOT, read_csv

NAMES = {"always_hybrid_reranking":"Always Rerank", "always_hybrid":"Always Hybrid",
         "always_dense":"Always Dense","rerank_keywords_6":"Dynamic RAG",
         "uniform_random":"Uniform Random","matched_random_dynamic":"Matched Random"}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("Write figures outside sealed results")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"svg.fonttype":"none","font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False,"figure.facecolor":"white"})
    results = ROOT / "results"
    rows = {r["comparison"]:r for r in read_csv(results/"paper_bootstrap_ci.csv")
            if r["split"]=="external_test" and r["metric"]=="faithfulness"}
    keys = [k for k in NAMES if k in rows]
    fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
    for i,key in enumerate(keys):
        row = rows[key]
        v, lo, hi = (float(row[k]) for k in ("mean_delta","ci95_lower","ci95_upper"))
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",color="#16877A",capsize=3)
    ax.axvline(0,color="#23395B",linewidth=1)
    ax.axvline(-.02,color="#E58A2B",linestyle="--",label="Descriptive loss tolerance")
    ax.set(yticks=range(len(keys)),yticklabels=[NAMES[k] for k in keys],
           xlabel="Faithfulness difference (Dynamic RAG minus control)",
           title="Held-out external evaluation · paper-cluster 95% bootstrap intervals")
    ax.invert_yaxis()
    ax.legend(loc="lower right",frameon=False)
    fig.savefig(args.output/"faithfulness_forest.svg",metadata={"Date":None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,4),layout="constrained")
    for row in read_csv(results/"pareto_fronts.csv"):
        if (row["split"],row["metric"],row["time_statistic"]) != ("external_test","faithfulness","local_seconds"):
            continue
        key = row["policy"]
        if key not in NAMES:
            continue
        xy = float(row["local_seconds"]),float(row["quality"])
        ax.scatter(*xy,color="#16877A" if key=="rerank_keywords_6" else "#23395B")
        offsets = {"always_dense":(6,-14),"always_hybrid":(6,8),"uniform_random":(6,8),
                   "matched_random_dynamic":(12,-15),"always_hybrid_reranking":(-92,7)}
        ax.annotate(NAMES[key],xy,xytext=offsets.get(key,(6,8)),textcoords="offset points",fontsize=9)
    ax.set(xlabel="Mean local computation (s)",ylabel="Faithfulness",title="Held-out external evaluation")
    fig.savefig(args.output/"quality_local_pareto.svg",metadata={"Date":None})
    plt.close(fig)

    series = defaultdict(list)
    for r in read_csv(results/"live_latency_scores.csv"):
        if r["split"]=="external_test" and r["wall_valid"].lower()=="true":
            series[r["cohort"],r["method"]].append(float(r["wall_seconds"]))
    fig, axes = plt.subplots(1,len({cohort for cohort,_ in series}),figsize=(8,4),layout="constrained",squeeze=False)
    for ax,cohort in zip(axes[0], sorted({c for c,_ in series}),strict=True):
        entries = sorted((m,values) for (c,m),values in series.items() if c==cohort)
        ax.bar(range(len(entries)),[mean(v) for _,v in entries],color="#23395B")
        ax.set(xticks=range(len(entries)),xticklabels=[m.replace("_"," ") for m,_ in entries],
               ylabel="Mean valid wall time (s)",title=cohort.replace("_"," "))
    fig.suptitle("Separate live timing windows · descriptive comparison")
    fig.savefig(args.output/"live_latency.svg",metadata={"Date":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
