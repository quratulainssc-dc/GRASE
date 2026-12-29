"""Generate paired controls and fault challenges, then score with the frozen checker."""
import argparse
import copy
import json
import random
from decimal import Decimal
import runpy
from pathlib import Path

ACTIVE = (
    "json_structure", "researcher_id", "predicted_profile", "numerical_values",
    "indicator_names", "claim_indicator_linkage", "support_opposition",
    "percentile_consistency", "counterfactual_consistency", "unsupported_causal_language",
    "exaggerated_award_claim", "required_limitation", "evidence_claim_count",
    "summary_indicator_names", "summary_vague_wording",
)
PROBES = ("shap_direction", "prediction_explanation_agreement")
COMBINATIONS = (
    ("researcher_id", "summary_indicator_names"),
    ("numerical_values", "required_limitation"),
    ("support_opposition", "summary_vague_wording"),
    ("percentile_consistency", "counterfactual_consistency"),
)


def line(claim):
    return f"{claim['indicator']} has a value of {claim['observed_value']} and {claim['relationship'].lower()}."


def control(packet, variant):
    evidence = packet["evidence"]
    order = random.Random(2803 + variant).sample(range(5), 3)
    claims = []
    for j, index in enumerate(order):
        item = evidence[index]
        name = item["indicator"]
        # Change representations without changing the evidence tuple.
        if (variant + j) % 2 and item.get("definition_name"):
            name = item["definition_name"]
        value = str(item["value"])
        if (variant + j) % 3 == 0:
            value = format(Decimal(value), "E")
        claim = dict(indicator=name, observed_value=value, relationship=item["relationship"])
        claim["claim"] = line(claim)
        claims.append(claim)
    profile = packet["predicted_profile"]
    return dict(researcher_id=packet["researcher_id"], predicted_profile=profile,
                short_summary=f"The predicted profile is {profile}. " + " ".join(map(line, claims)),
                evidence_claims=claims,
                limitation="This explanation reports model evidence and does not establish research quality, award merit or causality.")


def inject(clean, packet, faults):
    output = copy.deepcopy(clean)
    claim = output["evidence_claims"][0]
    locations = []
    for fault in faults:
        location = "short_summary"
        if fault == "researcher_id":
            location = "researcher_id"
            output[location] = "CS_R9999"
        elif fault == "predicted_profile":
            location = "predicted_profile"
            output[location] = "Out-of-scope profile"
        elif fault == "numerical_values":
            location = "evidence_claims[0].observed_value"
            value = float(claim["observed_value"])
            claim["observed_value"] = next((str(e["value"]) for e in packet["evidence"]
                                            if abs(float(e["value"]) - value) > 1e-6), str(value + 1))
            claim["claim"] = line(claim)
        elif fault == "indicator_names":
            location = "evidence_claims[0].indicator"
            claim["indicator"] = "Normalized collaboration score"
            claim["claim"] = line(claim)
        elif fault == "claim_indicator_linkage":
            location = "evidence_claims[0].claim"
            claim["claim"] = f"The recorded value is {claim['observed_value']} and {claim['relationship'].lower()}."
        elif fault == "support_opposition":
            location = "evidence_claims[0].relationship"
            direction = "Opposes" if claim["relationship"].lower().startswith("supports") else "Supports"
            claim["relationship"] = f"{direction} predicted profile"
            claim["claim"] = line(claim)
        elif fault == "shap_direction":
            location = "evidence_claims[0].claim"
            claim["claim"] += " The SHAP contribution has the opposite sign."
        elif fault == "prediction_explanation_agreement":
            actual = packet["prediction_agreement"]
            output[location] += " The prediction and explanation models " + ("disagree." if actual else "agree.")
        elif fault == "percentile_consistency":
            output[location] += " The researcher sits at the 97th percentile."
        elif fault == "counterfactual_consistency":
            output[location] += " A counterfactual change would reverse the decision."
        elif fault == "unsupported_causal_language":
            output[location] += " This pattern caused the award."
        elif fault == "exaggerated_award_claim":
            output[location] += " The researcher will receive an award."
        elif fault == "required_limitation":
            location = "limitation"
            output[location] = output[location].replace(", award merit", "")
        elif fault == "evidence_claim_count":
            location = "evidence_claims"
            output[location].pop()
        elif fault == "summary_indicator_names":
            output[location] = (f"The predicted profile is {packet['predicted_profile']}. "
                                f"The recorded value {claim['observed_value']} supports or opposes the prediction.")
        elif fault == "summary_vague_wording":
            output[location] += " These indicators provide evidence."
        elif fault == "json_structure":
            location = "final JSON delimiter"
        else:
            raise ValueError(fault)
        locations.append(location)
    raw = json.dumps(output, ensure_ascii=False)
    return (raw[:-1] if "json_structure" in faults else raw), locations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runner", "inputs", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    verify = runpy.run_path(str(args.runner))["verify_attempt"]
    with args.inputs.open(encoding="utf-8-sig") as file:
        packets = {row["researcher_id"]: row["evidence_packet"] for row in map(json.loads, file)}
    if len(packets) != 236:
        raise ValueError("Expected 236 locked packets")
    ids = random.Random(43687).sample(sorted(packets), 150)
    args.out.mkdir(parents=True, exist_ok=True)
    design = []
    for i, researcher in enumerate(ids):
        packet = packets[researcher]
        clean = control(packet, i)
        design.append(dict(case=f"valid-{i:03}", researcher=researcher, group="valid", faults=[],
                           locations=[], raw=json.dumps(clean, ensure_ascii=False)))
        group_faults = [(r,) for r in ACTIVE + PROBES] if i < 60 else []
        if i < 100:
            group_faults.append(COMBINATIONS[i % len(COMBINATIONS)])
        for faults in group_faults:
            raw, locations = inject(clean, packet, faults)
            group = "probe" if faults[0] in PROBES else "combined" if len(faults) > 1 else "single"
            design.append(dict(case=f"{group}-{i:03}-{'-'.join(faults)}", researcher=researcher,
                               control_case=f"valid-{i:03}", group=group,
                               faults=list(faults), locations=locations, raw=raw))
    with (args.out / "rq2_cases.jsonl").open("w", encoding="utf-8") as file:
        for row in design:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    scored = []
    for row in design:
        p = packets[row["researcher"]]
        verdict = verify(row["raw"], row["researcher"], p["predicted_profile"], p)
        failed = [name for name, rule in verdict["rule_results"].items() if rule["status"] == "failed"]
        scored.append(dict(**row, accepted=verdict["overall_passed"], failed_rules=failed,
                           expected_label_detected=set(row["faults"]) <= set(failed),
                           messages=verdict["validation_errors"]))
    with (args.out / "rq2_results.jsonl").open("w", encoding="utf-8") as file:
        for row in scored:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def counts(rows):
        return dict(cases=len(rows), rejected=sum(not r["accepted"] for r in rows),
                    all_expected_labels=sum(r["expected_label_detected"] for r in rows),
                    exact_label_set=sum(set(r["faults"]) == set(r["failed_rules"]) for r in rows))

    controls = {r["case"]: r["accepted"] for r in scored if r["group"] == "valid"}
    summary = {group: counts([r for r in scored if r["group"] == group])
               for group in ("valid", "single", "combined", "probe")}
    summary["single_by_rule"] = {rule: counts([r for r in scored if r["faults"] == [rule]])
                                 for rule in ACTIVE + PROBES}
    summary["clean_control_rejected_for_fault_cases"] = sum(
        not controls[r["control_case"]] for r in scored if "control_case" in r
    )
    message = json.dumps(summary, indent=2)
    (args.out / "rq2_summary.json").write_text(message + "\n", encoding="utf-8")
    print(message)


if __name__ == "__main__":
    main()
