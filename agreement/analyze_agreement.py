"""Compare model evidence selections on paired packets and profile-stratified permutations."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def interval(values, rng):
    samples = [values[rng.integers(len(values), size=(1000, len(values)))].mean(axis=1)
               for _ in range(10)]
    return np.quantile(np.concatenate(samples), [0.025, 0.975]).tolist()


def holm(values):
    adjusted = [0.0] * len(values)
    previous = 0.0
    for order, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        previous = max(previous, min(1.0, values[index] * (len(values) - order)))
        adjusted[index] = previous
    return adjusted


def compare(left, right, strata, seed):
    rng = np.random.default_rng(seed)
    intersection = (left & right).sum(axis=1)
    jaccard = intersection / (6 - intersection)
    exact = intersection == 3
    bins = [np.flatnonzero(strata == group) for group in sorted(set(strata))]
    trials = 100_000
    sums = 0
    extreme = 0
    for _ in range(trials // 1000):
        shuffled = np.broadcast_to(right, (1000, *right.shape)).copy()
        for idx in bins:
            shuffled[:, idx] = right[idx[np.argsort(rng.random((1000, len(idx))), axis=1)]]
        counts = (left == shuffled).all(axis=2).sum(axis=1)
        sums += int(counts.sum())
        extreme += int((counts >= exact.sum()).sum())
    chance = sums / (trials * len(left))
    return dict(n=len(left), exact_count=int(exact.sum()), exact_rate=float(exact.mean()),
                exact_ci95=interval(exact, rng), mean_jaccard=float(jaccard.mean()),
                jaccard_ci95=interval(jaccard, rng), chance_exact=chance,
                chance_corrected_exact=float((exact.mean() - chance) / (1 - chance)),
                permutations=trials, p_upper=(extreme + 1) / (trials + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "templates", "metrics", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    archive = {r["researcher_id"]: r["evidence_packet"] for r in read(args.inputs)}
    selections = {}
    for row in read(args.templates):
        researcher, model = row["researcher"], row["model"]
        target = selections.setdefault(model, {})
        if researcher in target:
            raise ValueError("Duplicate model–packet template.")
        item = row["matched_selection"]
        if item is None:
            continue
        selected = {c["indicator"] for c in item["evidence_claims"]}
        ranks = [e["indicator"] in selected for e in archive[researcher]["evidence"]]
        if len(ranks) != 5 or sum(ranks) != 3:
            raise ValueError("Expected three identifiable indicators in a five-indicator packet.")
        target[researcher] = ranks
    if len(archive) != 236 or sorted(map(len, selections.values())) != [235, 236, 236]:
        raise ValueError("Unexpected input or matched template counts.")

    import csv
    with args.metrics.open(newline="", encoding="utf-8") as f:
        metrics = list(csv.DictReader(f))
    excluded = {case for case, packet in archive.items() if not packet["prediction_agreement"]}
    if len(excluded) != 9 or len(metrics) != 708:
        raise ValueError("Unexpected sensitivity cohort or metrics count.")
    output = {}
    for cohort in ("full", "profile_agreement_only"):
        comparisons = []
        for i, (m1, m2) in enumerate(itertools.combinations(sorted(selections), 2)):
            cases = set(selections[m1]) & set(selections[m2])
            cases = sorted(cases if cohort == "full" else cases - excluded)
            record = compare(np.array([selections[m1][c] for c in cases]),
                             np.array([selections[m2][c] for c in cases]),
                             np.array([archive[c]["predicted_profile"] for c in cases]),
                             427096 + i)
            comparisons.append(dict(model_a=m1, model_b=m2, **record))
        for row, adjusted in zip(comparisons, holm([r["p_upper"] for r in comparisons])):
            row["p_holm"] = adjusted
        coverage = {}
        for model in sorted(selections):
            rows = [r for r in metrics if r["model"] == model
                    and (cohort == "full" or r["researcher"] not in excluded)]
            opposing = [r for r in rows if r["opposing_available"] == "True"]
            coverage[model] = dict(
                n=len(rows), verifier_pass=sum(r["verifier_pass"] == "True" for r in rows),
                selected_coverage=float(np.mean([float(r["selected_coverage"]) for r in rows if r["selected_coverage"]])),
                accurate_coverage=float(np.mean([float(r["accurate_structured_coverage"]) for r in rows if r["accurate_structured_coverage"]])),
                top_three_coverage=float(np.mean([float(r["top_three_coverage"]) for r in rows if r["top_three_coverage"]])),
                opposing_available=len(opposing),
                selected_opposing=sum(r["selected_opposing"] == "True" for r in opposing),
                top_three_opposing=sum(r["top_three_opposing"] == "True" for r in opposing),
            )
        output[cohort] = dict(comparisons=comparisons, coverage=coverage)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
