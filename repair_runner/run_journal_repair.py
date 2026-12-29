"""Run and score the frozen three-arm GRASE-FIRM repair experiment."""
import argparse
import getpass
import hashlib
import json
import math
import os
import re
import runpy
import sqlite3
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
VAGUE = (
    "various scientometric indicators", "various indicators", "several indicators",
    "these indicators provide evidence", "combined influence of the presented indicators",
    "combined influence of the presented scientometric indicators",
    "based on the available indicators", "based on its scientometric indicators",
    "the indicators support the classification",
)
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?(?![\w.])", re.I)


def norm(value):
    return " ".join(str(value).casefold().split())


def includes(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


def same_number(value, actual):
    try:
        return math.isclose(float(value), float(actual), rel_tol=1e-9, abs_tol=1e-12)
    except (ValueError, TypeError, OverflowError):
        return False


def packet_score(raw, packet):
    """Score structured fields and explicit claim text against the source packet."""
    source = {e["indicator"]: e for e in packet["evidence"]}
    aliases = {}
    for name, item in source.items():
        for alias in (name, item.get("definition_name")):
            if alias:
                aliases.setdefault(norm(alias), set()).add(name)
        if name == "Author/paper":
            aliases.setdefault("authors/paper", set()).add(name)
    errors, accurate = set(), set()
    if not isinstance(raw, str) or not raw.strip():
        return {("json_structure", "")}, set()
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        output = json.loads(text)
    except ValueError:
        return {("json_structure", "")}, set()
    required = ("researcher_id", "predicted_profile", "short_summary", "evidence_claims", "limitation")
    if not isinstance(output, dict) or any(key not in output for key in required):
        return {("json_structure", "")}, set()
    for field in ("researcher_id", "predicted_profile"):
        if output[field] != packet[field]:
            errors.add((field, ""))
    summary = norm(output["short_summary"])
    if any(includes(summary, phrase) for phrase in VAGUE):
        errors.add(("summary_vague_wording", ""))
    limitation = norm(output["limitation"])
    for concept in ("model evidence", "research quality", "award merit", "causality"):
        if not includes(limitation, concept):
            errors.add(("required_limitation", concept))
    if "percentile" in summary or "counterfactual" in summary:
        errors.add(("out_of_scope_summary", ""))
    claims = output["evidence_claims"]
    if not isinstance(claims, list) or len(claims) != 3:
        errors.add(("evidence_claim_count", ""))
    seen = set()
    for claim in claims if isinstance(claims, list) else ():
        if not isinstance(claim, dict):
            errors.add(("json_structure", ""))
            continue
        identifier = norm(claim.get("indicator", ""))
        choices = aliases.get(identifier, set())
        if len(choices) != 1:
            errors.add(("indicator_names", identifier))
            continue
        name = next(iter(choices))
        if name in seen:
            errors.add(("evidence_claim_count", name))
        seen.add(name)
        item = source[name]
        body = norm(claim.get("claim", ""))
        alias_match = any(includes(body, alias) for alias, names in aliases.items() if names == {name})
        direction = norm(item["relationship"])
        support = direction.startswith("supports")
        opposition = direction.startswith("opposes")
        # Inspect explicit direction terms and flag contradictory direction in the same claim.
        support_text = bool(re.search(r"\bsupport(?:s|ing|ed)?\b", body))
        opposite_text = bool(re.search(r"\boppos(?:e|es|ing|ed)\b", body))
        direction_ok = (
            norm(claim.get("relationship", "")) == direction
            and (not support or (support_text and not opposite_text))
            and (not opposition or (opposite_text and not support_text))
        )
        value_ok = same_number(claim.get("observed_value"), item["value"])
        # Accept equivalent values and explicitly written values rounded to at least two decimals.
        names_in_body = [alias for alias, names in aliases.items() if names == {name}]
        numeric_body = body
        for alias in sorted(names_in_body, key=len, reverse=True):
            numeric_body = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", " ", numeric_body)
        value = float(item["value"])
        written = NUMBER.findall(numeric_body)
        text_value_ok = any(same_number(token, value) or (
            "." in token and "e" not in token and len(token.split(".")[-1]) >= 2
            and same_number(token, round(value, len(token.split(".")[-1])))
        ) for token in written)
        if not value_ok or not text_value_ok:
            errors.add(("numerical_values", name))
        if not direction_ok:
            errors.add(("support_opposition", name))
        if not alias_match:
            errors.add(("claim_indicator_linkage", name))
        if value_ok and text_value_ok and direction_ok and alias_match:
            accurate.add(name)
    return errors, accurate


def score(case, packet, raw, verify):
    before, retained = packet_score(case["failed_response"], packet)
    after, accurate = packet_score(raw, packet)
    initial = verify(case["failed_response"], case["researcher"], packet["predicted_profile"], packet)
    final = verify(raw or "", case["researcher"], packet["predicted_profile"], packet)
    initial_rules = {key for key, row in initial["rule_results"].items() if row["status"] == "failed"}
    final_rules = {key for key, row in final["rule_results"].items() if row["status"] == "failed"}
    target = set(case["fault_rules"])
    # A target that cannot be located by the independent scorer remains unscorable.
    measurable = target <= {kind for kind, _ in before}
    fixed = measurable and not (target & {kind for kind, _ in after})
    new_errors = after - before
    retained_all = retained <= accurate
    no_new = not new_errors and not (final_rules - initial_rules)
    return dict(target_measurable=measurable, target_corrected=fixed,
                no_new_error=no_new, all_accurate_evidence_retained=retained_all,
                success=fixed and no_new and retained_all,
                packet_errors_before=sorted(before), packet_errors_after=sorted(after),
                verifier_pass=final["overall_passed"], verifier_failed_rules=sorted(final_rules),
                accurate_before=sorted(retained), accurate_after=sorted(accurate))


def load_bundle(root):
    manifest = json.loads((root / "repair_manifest.json").read_text(encoding="utf-8"))
    files = {name: root / name for name in ("repair_cases.jsonl", "repair_plan.jsonl",
                                           "run_journal_standalone.py", "inputs.jsonl")}
    for name, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["hashes"][name]:
            raise SystemExit(f"Frozen file changed: {name}")
    def lines(name):
        return [json.loads(line) for line in files[name].read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    cases = {row["case_id"]: row for row in lines("repair_cases.jsonl")}
    plan = lines("repair_plan.jsonl")
    packets = {row["researcher_id"]: row["evidence_packet"] for row in lines("inputs.jsonl")}
    verify = runpy.run_path(str(files["run_journal_standalone.py"]))["verify_attempt"]
    if len(cases) != 100 or len(plan) != 300 or len({(p["case_id"], p["arm"]) for p in plan}) != 300:
        raise SystemExit("Unexpected repair case or prompt count.")
    return cases, plan, packets, verify


def call_api(key, row):
    payload = {
        "model": row["model"], "temperature": row["temperature"], "max_tokens": row["max_tokens"],
        "provider": {"only": [row["provider"]], "allow_fallbacks": False},
        "messages": [{"role": "user", "content": row["prompt"]}],
    }
    req = Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                           "User-Agent": "GRASE-FIRM-Journal-Repair/1.0"})
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def run(root, cases, plan, packets, verify, limit, key):
    out = root / "journal_repair"
    out.mkdir(exist_ok=True)
    with sqlite3.connect(out / "repair.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS calls (case_id TEXT, arm TEXT, state TEXT, record TEXT, PRIMARY KEY(case_id, arm))")
        db.execute("CREATE TABLE IF NOT EXISTS events (case_id TEXT, arm TEXT, status INTEGER, recorded_utc TEXT DEFAULT CURRENT_TIMESTAMP)")
        pending = db.execute("SELECT case_id, arm, state, record FROM calls WHERE state != 'recorded'").fetchall()
        lookup = {(p["case_id"], p["arm"]): p for p in plan}
        def save(pair, state, record):
            with db:
                db.execute("UPDATE calls SET state=?,record=? WHERE case_id=? AND arm=?",
                           (state, json.dumps(record, ensure_ascii=False), *pair))
        def score_saved(pair, record):
            result = record["api_response"]
            row = lookup[pair]
            if str(result.get("provider", "")).casefold() != row["provider"] or result.get("model") != row["model"] or result.get("error"):
                raise SystemExit(f"Unexpected API response for {pair}. Saved for inspection.")
            choices = result.get("choices") or []
            raw = choices[0].get("message", {}).get("content") if choices else None
            case = cases[pair[0]]
            scored = score(case, packets[case["researcher"]], raw, verify)
            record["score"] = scored
            save(pair, "recorded", record)
            print(pair[0], pair[1], "SUCCESS" if scored["success"] else "NO REPAIR", flush=True)
        for case_id, arm, state, data in pending:
            record = json.loads(data)
            if state == "received":
                score_saved((case_id, arm), record)
            else:
                raise SystemExit(f"Unresolved {state} request for {case_id} {arm}. Saved responses are intact.")
        existing = {(a, b) for a, b in db.execute("SELECT case_id, arm FROM calls")}
        for row in [p for p in plan if (p["case_id"], p["arm"]) not in existing][:limit]:
            pair = (row["case_id"], row["arm"])
            record = {"prompt_sha256": row["prompt_sha256"]}
            for attempt in range(5):
                with db:
                    db.execute("INSERT INTO calls VALUES (?,?,'in_flight',?)", (*pair, json.dumps(record)))
                try:
                    result = call_api(key, row)
                except HTTPError as error:
                    if error.code != 429:
                        record["http_status"] = error.code
                        save(pair, "http_error", record)
                        raise SystemExit(f"HTTP {error.code} for {pair}. Saved for inspection.") from None
                    with db:
                        db.execute("INSERT INTO events(case_id,arm,status) VALUES (?,?,429)", pair)
                        db.execute("DELETE FROM calls WHERE case_id=? AND arm=? AND state='in_flight'", pair)
                    if attempt == 4:
                        raise SystemExit("Repeated HTTP 429. Completed repairs are saved.") from None
                    hint = error.headers.get("Retry-After", "") if error.headers else ""
                    delay = max(30 * 2 ** attempt, int(hint) if hint.isdigit() else 0)
                    print(f"HTTP 429. Waiting {delay} seconds for {pair}.", flush=True)
                    time.sleep(delay)
                    continue
                except (URLError, OSError, ValueError) as error:
                    record["error_type"] = type(error).__name__
                    save(pair, "uncertain", record)
                    raise SystemExit(f"Uncertain request for {pair}. Saved for inspection.") from None
                record["api_response"] = result
                save(pair, "received", record)
                score_saved(pair, record)
                break
        count = db.execute("SELECT count(*) FROM calls WHERE state='recorded'").fetchone()[0]
        print(f"Recorded {count}/300 repairs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.max_calls <= 300:
        parser.error("--max-calls must be 1 to 300.")
    cases, plan, packets, verify = load_bundle(ROOT)
    tests = Counter()
    for case in cases.values():
        packet = packets[case["researcher"]]
        raw = case["failed_response"]
        self_score = score(case, packet, raw, verify)
        if not self_score["target_measurable"] or self_score["target_corrected"] or self_score["success"]:
            raise SystemExit(f"Independent scoring preflight failed for {case['case_id']}.")
        tests[case["kind"]] += 1
    print(f"Scoring preflight passed: {tests['natural']} natural + {tests['injected']} injected cases, 300 prompts.", flush=True)
    if not args.live:
        print("Offline only. No API calls made.")
        return
    key = (os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter key: ")).strip()
    if not re.fullmatch(r"sk-or-v1-[a-fA-F0-9]+", key):
        raise SystemExit("A valid-format OpenRouter secret was not supplied.")
    run(ROOT, cases, plan, packets, verify, args.max_calls, key)


if __name__ == "__main__":
    main()
