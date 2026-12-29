"""Recompute the pilot-profile exclusion checks from the archived case records."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with (ROOT / path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


pilot = set((ROOT / "final_review/pilot_profiles.txt").read_text().split())
first_pass = read_csv("rq1/rq1_packet_metrics.csv")
retained = [row for row in first_pass if row["researcher"] not in pilot]
eligible = [row for row in retained if row["opposing_available"] == "True"]
models = sorted({row["model"] for row in retained})
first_pass_summary = {}
for model in models:
    rows = [row for row in retained if row["model"] == model]
    first_pass_summary[model] = {
        "responses": len(rows),
        "checker_passes": sum(row["verifier_pass"] == "True" for row in rows),
        "opposing_evidence": sum(
            row["selected_opposing"] == "True" for row in eligible if row["model"] == model
        ),
        "mean_attribution_coverage_percent": 100 * mean(float(row["selected_coverage"]) for row in rows),
    }
with (ROOT / "rq2/rq2_results.jsonl").open(encoding="utf-8") as stream:
    checker = [json.loads(line) for line in stream if line.strip()]
checker_retained = [row for row in checker if row["researcher"] not in pilot]
checker_counts = Counter(row["group"] for row in checker_retained)
checker_outcomes = Counter(
    row["group"] for row in checker_retained
    if (row["accepted"] if row["group"] == "valid" else
        not row["accepted"] if row["group"] == "probe" else
        set(row["failed_rules"]) == set(row["faults"]))
)
repair = read_csv("repair_analysis/rq3_case_metrics.csv")
repair_retained = [row for row in repair if row["researcher"] not in pilot]
removed_repairs = {row["case"] for row in repair if row["researcher"] in pilot}
report = {
    "first_pass": {
        "packets": len({row["researcher"] for row in retained}),
        "eligible_packets": len({row["researcher"] for row in eligible}),
        "top_three_opposing_evidence": len({
            row["researcher"] for row in eligible if row["top_three_opposing"] == "True"
        }),
        "by_model": first_pass_summary,
    },
    "checker": {
        "pilot_profiles": len({row["researcher"] for row in checker} & pilot),
        "cases_by_group": dict(checker_counts),
        "accepted_controls": checker_outcomes["valid"],
        "exact_single_fault_diagnoses": checker_outcomes["single"],
        "exact_combined_fault_diagnoses": checker_outcomes["combined"],
        "flagged_probes": checker_outcomes["probe"],
    },
    "repair": {
        "excluded_inputs": len(removed_repairs),
        "retained_inputs": len({row["case"] for row in repair_retained}),
        "composite_success_by_arm": dict(Counter(
            row["arm"] for row in repair_retained if row["success"] == "True"
        )),
    },
}
print(json.dumps(report, indent=2))
