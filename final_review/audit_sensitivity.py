"""Offline audit of the template contract and target-indicator repair retention."""
import argparse
import json
import runpy
import sqlite3
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path, help="Workspace containing rq1, rq3, standalone, and upload folders.")
args = parser.parse_args()
root = args.root
runner = runpy.run_path(str(root / "standalone/run_journal_standalone.py"))
compare = runpy.run_path(str(root / "repair_analysis/analyze_repair.py"))["compare"]


def lines(path):
    return [json.loads(line) for line in (root / path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


packets = {r["researcher_id"]: r["evidence_packet"] for r in lines("upload/inputs.jsonl")}
template_counts = Counter()
seen = set()
for row in lines("rq1/rq1_templates.jsonl"):
    researcher = row["researcher"]
    packet = packets[researcher]
    for key in ("top_three", "matched_selection"):
        if row[key] is None or (key == "top_three" and researcher in seen):
            continue
        verdict = runner["verify_attempt"](json.dumps(row[key]), researcher, packet["predicted_profile"], packet)
        template_counts[f"{key}_{'pass' if verdict['overall_passed'] else 'fail'}"] += 1
    seen.add(researcher)

cases = {r["case_id"]: r for r in lines("rq3/repair_cases.jsonl")}
localized = {"numerical_values", "support_opposition", "claim_indicator_linkage"}
strict = {}
removed = Counter()
with sqlite3.connect((root / "upload/repair.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db:
    rows = db.execute("SELECT case_id, arm, record FROM calls WHERE state='recorded'").fetchall()
for cid, arm, raw in rows:
    case = cases[cid]
    if case["kind"] != "injected":
        continue
    score = json.loads(raw)["score"]
    passed = score["success"]
    if passed and case["fault_rules"][0] in localized:
        target = case["clean_reference"]["evidence_claims"][-1]["indicator"].casefold()
        canonical = [
            item["indicator"] for item in packets[case["researcher"]]["evidence"]
            if target in {str(item.get("indicator")).casefold(), str(item.get("definition_name")).casefold()}
            or (item["indicator"] == "Author/paper" and target == "authors/paper")
        ]
        if len(canonical) != 1:
            raise ValueError(f"Cannot resolve target indicator for {cid}")
        passed = canonical[0] in score["accurate_after"]
        if not passed:
            removed[arm] += 1
    strict[cid, arm] = passed

arms = ("regeneration", "generic_revision", "rule_specific_revision")
assert len(rows) == 300 and len(strict) == 291
result = {
    "template_verifier_counts": dict(template_counts),
    "strict_success_out_of_97": {arm: sum(ok for (_, a), ok in strict.items() if a == arm) for arm in arms},
    "previous_success_excluded_by_target_retention": dict(removed),
    "strict_paired_specific_vs_generic": compare([
        (strict[cid, "rule_specific_revision"], strict[cid, "generic_revision"])
        for cid in sorted(c for c, row in cases.items() if row["kind"] == "injected")
    ]),
}
print(json.dumps(result, indent=2))
