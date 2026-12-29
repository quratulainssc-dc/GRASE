"""Compute packet-level coverage and deterministic template baselines offline."""
import argparse
import csv
import json
import math
import sqlite3
from pathlib import Path
from statistics import mean


def normalized(value):
    return " ".join(str(value).casefold().split())


def number_matches(left, right):
    try:
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)
    except (ValueError, TypeError):
        return False


def template(packet, indicators):
    evidence = packet["evidence"]
    profile = packet["predicted_profile"]
    claims = []
    for index in indicators:
        item = evidence[index]
        name, value, direction = (item[k] for k in ("indicator", "value", "relationship"))
        claims.append(dict(indicator=name, observed_value=value, relationship=direction,
                           claim=f"{name} has a value of {value} and {direction.lower()}."))
    return dict(researcher_id=packet["researcher_id"], predicted_profile=profile,
                short_summary=f"The predicted profile is {profile}. " + " ".join(c["claim"] for c in claims),
                evidence_claims=claims,
                limitation="This explanation reports model evidence and does not establish research quality, award merit or causality.")


def calculate(researcher, model, packet, verification):
    evidence = packet["evidence"]
    aliases = {}
    for index, item in enumerate(evidence):
        for field in ("indicator", "definition_name"):
            if item.get(field):
                aliases.setdefault(normalized(item[field]), set()).add(index)
        if item["indicator"] == "Author/paper":
            aliases.setdefault("authors/paper", set()).add(index)
    claims = (verification.get("parsed_output") or {}).get("evidence_claims", [])
    selected, accurate = set(), set()
    occurrences = 0
    for claim in claims if isinstance(claims, list) else []:
        if not isinstance(claim, dict):
            continue
        matches = aliases.get(normalized(claim.get("indicator")), set())
        if len(matches) != 1:
            continue
        index = next(iter(matches))
        selected.add(index)
        occurrences += 1
        item = evidence[index]
        if (number_matches(claim.get("observed_value"), item["value"])
                and normalized(claim.get("relationship")) == normalized(item["relationship"])):
            accurate.add(index)
    weights = [abs(float(item["shap_value"])) for item in evidence]
    total = sum(weights)
    top = sorted(range(len(evidence)), key=lambda index: (-weights[index], index))[:3]
    opposing = {index for index, item in enumerate(evidence)
                if normalized(item["relationship"]).startswith("opposes")}
    matched = isinstance(claims, list) and len(claims) == occurrences == len(selected) == 3

    def coverage(indices):
        return sum(weights[index] for index in indices) / total if total else None

    metrics = dict(
        researcher=researcher, model=model, verifier_pass=verification["overall_passed"],
        recognized_indicators=len(selected), accurate_structured_claim_indicators=len(accurate),
        matched_eligible=matched, opposing_available=bool(opposing),
        selected_coverage=coverage(selected), accurate_structured_coverage=coverage(accurate),
        top_three_coverage=coverage(top), matched_template_coverage=coverage(selected) if matched else None,
        selected_opposing=bool(selected & opposing), accurate_structured_opposing=bool(accurate & opposing),
        top_three_opposing=bool(set(top) & opposing),
        matched_template_opposing=bool(selected & opposing) if matched else None,
    )
    templates = dict(researcher=researcher, model=model, top_three=template(packet, top),
                     matched_selection=template(packet, sorted(selected)) if matched else None)
    return metrics, templates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    packets = {}
    with args.inputs.open(encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            researcher, packet = row["researcher_id"], row["evidence_packet"]
            if researcher in packets and packets[researcher] != packet:
                raise ValueError(f"Archived packets disagree for {researcher}")
            packets[researcher] = packet
    with sqlite3.connect(args.ledger.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT researcher, model, state, record FROM calls ORDER BY researcher, model").fetchall()
    if len(packets) != 236 or len(rows) != 708 or {r[0] for r in rows} != packets.keys():
        raise ValueError("Expected the full 236-case comparison")
    models = sorted({row[1] for row in rows})
    if len(models) != 3 or any(sum(row[1] == model for row in rows) != 236 for model in models):
        raise ValueError("Expected 236 results for each of three models")

    metrics, templates = [], []
    for researcher, model, state, record in rows:
        if state != "recorded":
            raise ValueError(f"Unresolved request for {researcher}, {model}")
        values, baselines = calculate(researcher, model, packets[researcher], json.loads(record)["verification"])
        metrics.append(values)
        templates.append(baselines)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "rq1_packet_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)
    with (args.output / "rq1_templates.jsonl").open("w", encoding="utf-8") as file:
        for row in templates:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {}
    for model in models:
        group = [row for row in metrics if row["model"] == model]
        match = [row for row in group if row["matched_eligible"]]
        opposition = [row for row in group if row["opposing_available"]]
        summary[model] = dict(
            total=len(group), matched=len(match), opposing_available=len(opposition),
            selected_coverage=mean(row["selected_coverage"] for row in group if row["selected_coverage"] is not None),
            accurate_structured_coverage=mean(row["accurate_structured_coverage"] for row in group if row["accurate_structured_coverage"] is not None),
            top_three_coverage=mean(row["top_three_coverage"] for row in group if row["top_three_coverage"] is not None),
            matched_mean_structured_coverage_gap=mean(row["matched_template_coverage"] - row["accurate_structured_coverage"] for row in match if row["matched_template_coverage"] is not None),
            selected_opposing=sum(row["selected_opposing"] for row in opposition),
            accurate_structured_opposing=sum(row["accurate_structured_opposing"] for row in opposition),
            top_three_opposing=sum(row["top_three_opposing"] for row in opposition),
        )
    result = json.dumps(summary, indent=2)
    (args.output / "rq1_summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
