"""Validate the completed ledger and summarize the paired repair comparison."""
import argparse
import csv
import json
import random
import runpy
import sqlite3
from collections import Counter
from math import comb
from pathlib import Path
from statistics import mean

ARMS = ("regeneration", "generic_revision", "rule_specific_revision")
OUTCOMES = ("target_corrected", "no_new_error", "all_accurate_evidence_retained", "success", "verifier_pass")


def compare(pairs):
    deltas = [int(specific) - int(generic) for specific, generic in pairs]
    rng = random.Random(1903)
    n = len(deltas)
    # Percentile interval, resampling the complete matched case.
    boots = sorted(100 * mean(rng.choices(deltas, k=n)) for _ in range(10000))
    wins, losses = deltas.count(1), deltas.count(-1)
    discordant = wins + losses
    p = min(1, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)
    result = dict(cases=n, difference_pp=100 * mean(deltas), specific_only=wins, generic_only=losses)
    if n > 3:
        result.update(ci95_pp=[boots[249], boots[9749]], exact_mcnemar_p=p, bootstrap_replicates=10000)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "ledger", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    runner = runpy.run_path(str(args.bundle / "run_journal_repair.py"))
    cases, plan, packets, verify = runner["load_bundle"](args.bundle)
    schedule = {(p["case_id"], p["arm"]): p for p in plan}
    with sqlite3.connect(args.ledger.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Ledger failed integrity check.")
        rows = db.execute("SELECT case_id, arm, state, record FROM calls ORDER BY case_id, arm").fetchall()
        delivery_retries = db.execute("SELECT count(*) FROM events WHERE status=429").fetchone()[0]
    if len(rows) != 300 or {(c, a) for c, a, _, _ in rows} != schedule.keys():
        raise ValueError("Ledger differs from the frozen 300-call schedule.")
    data, tokens, finish = [], Counter(), Counter()
    for case_id, arm, state, stored in rows:
        case = cases[case_id]
        row = schedule[case_id, arm]
        doc = json.loads(stored)
        result = doc["api_response"]
        if (state != "recorded" or doc["prompt_sha256"] != row["prompt_sha256"]
                or result["model"] != row["model"] or result["provider"].casefold() != row["provider"]):
            raise ValueError(f"Unexpected protocol metadata for {case_id}, {arm}.")
        choice = result["choices"][0]
        raw = choice["message"].get("content")
        outcome = runner["score"](case, packets[case["researcher"]], raw, verify)
        if json.loads(json.dumps(outcome)) != doc["score"]:
            raise ValueError(f"Score replay mismatch for {case_id}, {arm}.")
        usage = result["usage"]
        tokens.update({k: usage[k] for k in ("prompt_tokens", "completion_tokens")})
        finish[choice["finish_reason"]] += 1
        data.append(dict(case=case_id, researcher=case["researcher"], source_model=case["generator"],
                         kind=case["kind"], fault="|".join(case["fault_rules"]), arm=arm,
                         finish_reason=choice["finish_reason"], cost_usd=usage["cost"],
                         **{metric: outcome[metric] for metric in OUTCOMES}))
    summary = dict(records=len(data), finish_reasons=finish,
                   repair_cost_usd=sum(row["cost_usd"] for row in data),
                   delivery_429_events=delivery_retries, tokens=tokens, groups={})
    for kind in ("natural", "injected", "all"):
        selected = [row for row in data if kind == "all" or row["kind"] == kind]
        by_pair = {(r["case"], r["arm"]): r for r in selected}
        case_ids = sorted({r["case"] for r in selected})
        summary["groups"][kind] = {
            "n_per_arm": len(case_ids),
            "arms": {arm: {metric: sum(r[metric] for r in selected if r["arm"] == arm)
                           for metric in OUTCOMES} for arm in ARMS},
            "specific_minus_generic_success": compare([
                (by_pair[c, "rule_specific_revision"]["success"], by_pair[c, "generic_revision"]["success"])
                for c in case_ids]),
        }
    summary["injected_by_fault"] = {
        fault: {arm: dict(cases=len(rows), successes=sum(r["success"] for r in rows))
                for arm in ARMS if (rows := [r for r in data if r["kind"] == "injected"
                                            and r["fault"] == fault and r["arm"] == arm])}
        for fault in sorted({r["fault"] for r in data if r["kind"] == "injected"})
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "rq3_case_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    rendered = json.dumps(summary, indent=2)
    (args.output / "rq3_summary.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
