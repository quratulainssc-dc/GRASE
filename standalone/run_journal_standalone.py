"""Freeze and run the 236-case GRASE-FIRM journal comparison."""
import argparse
import getpass
import hashlib
import json
import os
import copy
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODELS = (
    "openai/gpt-oss-120b",
    "meta-llama/llama-3.3-70b-instruct",
    "qwen/qwen3.6-35b-a3b",
)
SETTINGS = {
    "temperature": 0,
    "max_tokens": 8192,
    "provider": {"only": ["deepinfra"], "allow_fallbacks": False},
}
DEPENDENCIES = ("inputs.jsonl", "attempts.jsonl")


# Verifier definitions bundled from the validated journal checker v3.
GENERIC_PHRASES = ['various scientometric indicators', 'various indicators', 'several indicators', 'these indicators provide evidence', 'combined influence of the presented indicators', 'combined influence of the presented scientometric indicators', 'based on the available indicators', 'based on its scientometric indicators', 'the indicators support the classification']

def normalize_text(value):
    return re.sub('\\s+', ' ', str(value).strip().lower())

def profile_equivalent(generated_profile, expected_profile):
    return normalize_text(generated_profile) == normalize_text(expected_profile)

def numeric_equivalent(first_value, second_value):
    try:
        return abs(float(first_value) - float(second_value)) <= 1e-08 * max(1.0, abs(float(second_value)))
    except (TypeError, ValueError):
        return normalize_text(first_value) == normalize_text(second_value)

def clean_json_text(raw_text):
    cleaned = str(raw_text).strip()
    cleaned = re.sub('^```(?:json)?\\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub('\\s*```$', '', cleaned)
    first_brace = cleaned.find('{')
    last_brace = cleaned.rfind('}')
    if first_brace >= 0 and last_brace > first_brace:
        cleaned = cleaned[first_brace:last_brace + 1]
    return cleaned.strip()

def parse_json_response(raw_text):
    cleaned = clean_json_text(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f'Response is not valid JSON: {error}')
    if not isinstance(parsed, dict):
        raise ValueError('Response must be one JSON object.')
    return parsed

def validate_output(output, researcher_id, expected_profile, evidence_packet):
    errors = []
    required_fields = ['researcher_id', 'predicted_profile', 'short_summary', 'evidence_claims', 'limitation']
    missing_fields = [field for field in required_fields if field not in output]
    if missing_fields:
        return ['Missing fields: ' + ', '.join(missing_fields)]
    if str(output['researcher_id']).strip() != str(researcher_id).strip():
        errors.append('Researcher ID was changed.')
    if not profile_equivalent(output['predicted_profile'], expected_profile):
        errors.append('Predicted profile was changed.')
    packet_evidence = evidence_packet.get('evidence', [])
    if not isinstance(packet_evidence, list) or not packet_evidence:
        errors.append('Evidence packet contains no evidence list.')
        return errors
    evidence_by_indicator = {normalize_text(item.get('indicator', '')): item for item in packet_evidence}
    claims = output['evidence_claims']
    if not isinstance(claims, list):
        errors.append('evidence_claims must be a list.')
        return errors
    if len(claims) != 3:
        errors.append('Exactly three evidence claims are required.')
        return errors
    selected_indicators = []
    selected_relationships = []
    selected_values = []
    for claim_number, claim in enumerate(claims, start=1):
        if not isinstance(claim, dict):
            errors.append(f'Claim {claim_number} is not an object.')
            continue
        claim_fields = ['indicator', 'observed_value', 'relationship', 'claim']
        missing_claim_fields = [field for field in claim_fields if field not in claim or not str(claim[field]).strip()]
        if missing_claim_fields:
            errors.append(f'Claim {claim_number} is missing: ' + ', '.join(missing_claim_fields))
            continue
        indicator = str(claim['indicator']).strip()
        observed_value = claim['observed_value']
        relationship = str(claim['relationship']).strip()
        claim_text = normalize_text(claim['claim'])
        normalized_indicator = normalize_text(indicator)
        selected_indicators.append(indicator)
        selected_relationships.append(relationship)
        selected_values.append(observed_value)
        if normalized_indicator not in evidence_by_indicator:
            errors.append(f'Claim {claim_number} uses an indicator not found in the packet.')
            continue
        matching_evidence = evidence_by_indicator[normalized_indicator]
        expected_value = matching_evidence.get('value')
        expected_relationship = matching_evidence.get('relationship', '')
        if not numeric_equivalent(observed_value, expected_value):
            errors.append(f'Claim {claim_number} attaches an incorrect value to its indicator.')
        if normalize_text(relationship) != normalize_text(expected_relationship):
            errors.append(f'Claim {claim_number} attaches an incorrect relationship to its indicator.')
        if normalized_indicator not in claim_text:
            errors.append(f'Claim {claim_number} does not name its indicator.')
        value_text = normalize_text(observed_value)
        if value_text not in claim_text:
            try:
                numeric_value = float(observed_value)
                rounded_candidates = [str(round(numeric_value, digits)) for digits in range(0, 7)]
                value_found = any((candidate in claim_text for candidate in rounded_candidates))
            except (TypeError, ValueError):
                value_found = False
            if not value_found:
                errors.append(f'Claim {claim_number} does not state its observed value.')
        normalized_relationship = normalize_text(relationship)
        if normalized_relationship.startswith('supports'):
            if 'support' not in claim_text:
                errors.append(f'Claim {claim_number} does not explicitly state that the evidence supports the profile.')
        elif normalized_relationship.startswith('opposes'):
            opposition_words = ['oppose', 'opposes', 'opposing']
            if not any((word in claim_text for word in opposition_words)):
                errors.append(f'Claim {claim_number} does not explicitly state that the evidence opposes the profile.')
    if len(selected_indicators) == 3 and len({normalize_text(item) for item in selected_indicators}) != 3:
        errors.append('Evidence claims must use three different indicators.')
    summary = str(output['short_summary']).strip()
    normalized_summary = normalize_text(summary)
    if len(summary) < 60:
        errors.append('Summary is too short to be case-specific.')
    if len(summary) > 800:
        errors.append('Summary is too long.')
    for phrase in GENERIC_PHRASES:
        if normalize_text(phrase) in normalized_summary:
            errors.append(f'Summary contains prohibited vague wording: {phrase}')
    summary_indicator_count = sum((normalize_text(indicator) in normalized_summary for indicator in selected_indicators))
    if summary_indicator_count < 2:
        errors.append('Summary must name at least two selected evidence indicators.')
    summary_contains_value = False
    for observed_value in selected_values:
        direct_value = normalize_text(observed_value)
        if direct_value in normalized_summary:
            summary_contains_value = True
            break
        try:
            numeric_value = float(observed_value)
            rounded_candidates = [str(round(numeric_value, digits)) for digits in range(0, 7)]
            if any((candidate in normalized_summary for candidate in rounded_candidates)):
                summary_contains_value = True
                break
        except (TypeError, ValueError):
            pass
    if not summary_contains_value:
        errors.append('Summary must state at least one selected observed value.')
    selected_has_support = any((normalize_text(relationship).startswith('supports') for relationship in selected_relationships))
    selected_has_opposition = any((normalize_text(relationship).startswith('opposes') for relationship in selected_relationships))
    if selected_has_support and 'support' not in normalized_summary:
        errors.append('Summary does not identify supporting evidence.')
    if selected_has_opposition and 'oppos' not in normalized_summary:
        errors.append('Summary omits selected opposing evidence.')
    limitation = str(output['limitation']).strip()
    normalized_limitation = normalize_text(limitation)
    limitation_concepts = {'model evidence': 'model evidence' in normalized_limitation, 'research quality': 'research quality' in normalized_limitation, 'award merit': 'award merit' in normalized_limitation, 'causality': 'causality' in normalized_limitation or 'causal' in normalized_limitation}
    for concept, present in limitation_concepts.items():
        if not present:
            errors.append(f'Limitation does not mention {concept}.')
    complete_text = normalize_text(json.dumps(output, ensure_ascii=False))
    prohibited_phrases = ['deserves an award', 'deserved an award', 'will receive an award', 'received the award', 'caused the award', 'proves research quality', 'proves excellence', 'is an excellent researcher', 'is a high-quality researcher']
    for phrase in prohibited_phrases:
        if phrase in complete_text:
            errors.append(f'Prohibited claim detected: {phrase}')
    return list(dict.fromkeys(errors))

RULE_NAMES = [
    "summary_indicator_names",
    "summary_vague_wording",
    "json_structure",
    "researcher_id",
    "predicted_profile",
    "numerical_values",
    "indicator_names",
    "claim_indicator_linkage",
    "shap_direction",
    "support_opposition",
    "percentile_consistency",
    "counterfactual_consistency",
    "prediction_explanation_agreement",
    "unsupported_causal_language",
    "exaggerated_award_claim",
    "required_limitation",
    "evidence_claim_count"
]

def blank_rule_results(status):
    return {
        rule_name: {
            "status": status,
            "messages": []
        }
        for rule_name in RULE_NAMES
    }

def add_rule_failure(
    rule_results,
    rule_name,
    message
):
    rule_results[rule_name][
        "status"
    ] = "failed"

    rule_results[rule_name][
        "messages"
    ].append(
        str(message)
    )

def categorize_error(error_message):

    text = str(error_message).lower()

    if "attaches an incorrect value to its indicator" in text:
        return "numerical_values"

    if text == "prohibited claim detected: caused the award":
        return "unsupported_causal_language"

    if text in {
        "prohibited claim detected: deserves an award",
        "prohibited claim detected: deserved an award",
        "prohibited claim detected: will receive an award",
        "prohibited claim detected: received the award",
    }:
        return "exaggerated_award_claim"

    if text.startswith("summary must name at least two selected evidence indicators"):
        return "summary_indicator_names"

    if text.startswith("summary contains prohibited vague wording:"):
        return "summary_vague_wording"

    if any(
        phrase in text
        for phrase in [
            "json",
            "parse",
            "unterminated",
            "delimiter",
            "structure",
            "missing required field"
        ]
    ):
        return "json_structure"

    if "researcher" in text and "id" in text:
        return "researcher_id"

    if any(
        phrase in text
        for phrase in [
            "predicted-profile",
            "predicted profile",
            "generated profile",
            "profile label",
            "expected profile"
        ]
    ):
        return "predicted_profile"

    if any(
        phrase in text
        for phrase in [
            "numerical",
            "numeric",
            "observed value",
            "wrong value",
            "value mismatch",
            "does not match"
        ]
    ):
        return "numerical_values"

    if any(
        phrase in text
        for phrase in [
            "indicator not found",
            "invented indicator",
            "invalid indicator",
            "unknown indicator"
        ]
    ):
        return "indicator_names"

    if any(
        phrase in text
        for phrase in [
            "does not name its indicator",
            "claim does not name",
            "claim-to-indicator",
            "claim indicator"
        ]
    ):
        return "claim_indicator_linkage"

    if any(
        phrase in text
        for phrase in [
            "shap direction",
            "wrong direction",
            "direction mismatch"
        ]
    ):
        return "shap_direction"

    if any(
        phrase in text
        for phrase in [
            "supporting",
            "opposing",
            "support/opposition",
            "relationship"
        ]
    ):
        return "support_opposition"

    if "percentile" in text:
        return "percentile_consistency"

    if "counterfactual" in text:
        return "counterfactual_consistency"

    if any(
        phrase in text
        for phrase in [
            "contradiction",
            "contradicts",
            "prediction agreement",
            "inconsistent with prediction"
        ]
    ):
        return (
            "prediction_explanation_agreement"
        )

    if any(
        phrase in text
        for phrase in [
            "causal",
            "causation",
            "causes",
            "because of"
        ]
    ):
        return "unsupported_causal_language"

    if any(
        phrase in text
        for phrase in [
            "award claim",
            "award-related",
            "award winner",
            "deserving",
            "researcher quality",
            "future award",
            "exaggerated"
        ]
    ):
        return "exaggerated_award_claim"

    if any(
        phrase in text
        for phrase in [
            "limitation",
            "association statement",
            "does not establish"
        ]
    ):
        return "required_limitation"

    if any(
        phrase in text
        for phrase in [
            "three evidence claims",
            "exactly three",
            "claim count"
        ]
    ):
        return "evidence_claim_count"

    return "json_structure"

def replace_text_alias(text, alias, canonical):
    return re.sub(
        re.escape(str(alias)),
        str(canonical),
        str(text),
        flags=re.IGNORECASE
    )

def make_alias_normalized_validation_copy(parsed_output, evidence_packet):
    """Accept packet definition_name as an evidenced alias without altering saved output."""
    validation_copy = copy.deepcopy(parsed_output)
    alias_to_canonical = {}

    for item in evidence_packet.get("evidence", []):
        canonical = str(item.get("indicator", "")).strip()
        alias = str(item.get("definition_name", "")).strip()
        if canonical and alias:
            alias_to_canonical[normalize_text(alias)] = canonical
        if canonical == "Author/paper":
            alias_to_canonical[normalize_text("Authors/paper")] = canonical

    claims = validation_copy.get("evidence_claims", [])
    if isinstance(claims, list):
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            supplied = str(claim.get("indicator", "")).strip()
            canonical = alias_to_canonical.get(normalize_text(supplied))
            if canonical:
                claim["indicator"] = canonical
                claim["claim"] = replace_text_alias(
                    claim.get("claim", ""), supplied, canonical
                )
    summary = validation_copy.get("short_summary")
    if isinstance(summary, str) and alias_to_canonical:
        aliases = sorted(alias_to_canonical, key=len, reverse=True)
        alternatives = "|".join(re.escape(alias) for alias in aliases)
        pattern = rf"(?<!\w)(?:{alternatives})(?!\w)"
        validation_copy["short_summary"] = re.sub(
            pattern,
            lambda match: alias_to_canonical[normalize_text(match.group())],
            summary,
            flags=re.IGNORECASE,
        )

    return validation_copy

def verify_attempt(
    raw_text,
    researcher_id,
    expected_profile,
    evidence_packet
):

    rule_results = blank_rule_results(
        "not_evaluable"
    )

    try:
        parsed_output = (
            parse_json_response(
                raw_text
            )
        )

    except Exception as error:

        parsing_error = str(error)

        rule_results[
            "json_structure"
        ] = {
            "status": "failed",
            "messages": [
                parsing_error
            ]
        }

        return {
            "parsed_output": None,
            "parsing_succeeded": False,
            "parsing_error": parsing_error,
            "rule_results": rule_results,
            "validation_errors": [
                parsing_error
            ],
            "violation_count": 1,
            "overall_passed": False
        }

    rule_results = blank_rule_results(
        "passed"
    )

    rule_results["shap_direction"] = {
        "status": "not_evaluable",
        "messages": ["The response has no structured SHAP sign field. Evaluate free-text SHAP assertions separately."],
    }
    rule_results["prediction_explanation_agreement"] = {
        "status": "not_evaluable",
        "messages": ["The response has no explanation-model prediction field. Evaluate free-text agreement assertions separately."],
    }

    # These statements are not part of the frozen output schema.
    rule_results["percentile_consistency"] = {
        "status": "not_applicable",
        "messages": ["Percentile statements are excluded from the output schema."]
    }
    rule_results["counterfactual_consistency"] = {
        "status": "not_applicable",
        "messages": ["No counterfactual evidence exists in the locked packets."]
    }

    validation_copy = make_alias_normalized_validation_copy(
        parsed_output,
        evidence_packet
    )

    validation_errors = list(
        validate_output(
            output=validation_copy,
            researcher_id=researcher_id,
            expected_profile=expected_profile,
            evidence_packet=evidence_packet
        )
    )

    generated_profile = str(
        parsed_output.get(
            "predicted_profile",
            ""
        )
    )

    if generated_profile != expected_profile:
        validation_errors.append(
            "Generated predicted_profile does not "
            "exactly match the expected profile label."
        )

    normalized_summary = normalize_text(
        parsed_output.get(
            "short_summary",
            ""
        )
    )

    normalized_profile = normalize_text(
        expected_profile
    )

    if (
        normalized_profile
        not in normalized_summary
    ):
        validation_errors.append(
            "Summary must contain the exact "
            "predicted-profile label."
        )

    evidence_claims = parsed_output.get(
        "evidence_claims",
        []
    )

    if (
        not isinstance(
            evidence_claims,
            list
        )
        or len(evidence_claims) != 3
    ):
        validation_errors.append(
            "The response must contain exactly "
            "three evidence claims."
        )

    complete_output_text = normalize_text(
        json.dumps(parsed_output, ensure_ascii=False)
    )

    if "percentile" in complete_output_text:
        validation_errors.append(
            "Unsupported percentile statement; percentiles are excluded from the output schema."
        )

    if "counterfactual" in complete_output_text:
        validation_errors.append(
            "Unsupported counterfactual statement; no counterfactual evidence is available."
        )

    validation_errors = list(
        dict.fromkeys(
            str(error)
            for error in validation_errors
        )
    )

    for error in validation_errors:
        rule_name = categorize_error(
            error
        )

        add_rule_failure(
            rule_results,
            rule_name,
            error
        )

    failed_rules = [
        rule_name
        for rule_name, result
        in rule_results.items()
        if result["status"] == "failed"
    ]

    return {
        "parsed_output": parsed_output,
        "parsing_succeeded": True,
        "parsing_error": None,
        "rule_results": rule_results,
        "validation_errors": (
            validation_errors
        ),
        "violation_count": len(
            failed_rules
        ),
        "overall_passed": (
            len(validation_errors) == 0
        )
    }
    

def read_jsonl(name):
    with (ROOT / name).open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def replay_baseline():
    inputs = {row["pair_id"]: row for row in read_jsonl("inputs.jsonl")}
    attempts = [row for row in read_jsonl("attempts.jsonl") if row["grase_attempt_number"] == 0]
    passed = mismatches = 0
    for attempt in attempts:
        saved = inputs[attempt["pair_id"]]
        verdict = verify_attempt(
            attempt["raw_response"], saved["researcher_id"],
            saved["expected_profile"], saved["evidence_packet"],
        )["overall_passed"]
        passed += verdict
        mismatches += verdict != attempt["overall_passed"]
    print(f"Checked: {len(attempts)} | Passed: {passed} | Verdict mismatches: {mismatches}")
    if (len(attempts), passed, mismatches) != (472, 471, 16):
        raise SystemExit("Offline replay did not match the verified baseline.")
    return inputs


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare():
    inputs = replay_baseline()
    pairs = {}
    for row in inputs.values():
        by_model = pairs.setdefault(row["researcher_id"], {})
        by_model[row["model"]] = row
    if len(pairs) != 236 or len(inputs) != 472:
        raise SystemExit("Expected 236 locked cases and 472 archived inputs.")
    rows = {}
    plan = []
    for index, (researcher, versions) in enumerate(sorted(pairs.items())):
        if set(versions) != set(MODELS[:2]):
            raise SystemExit(f"Unexpected archived model IDs for {researcher}.")
        first, second = (versions[model] for model in MODELS[:2])
        for field in ("exact_initial_prompt", "evidence_packet", "expected_profile", "initial_prompt_sha256"):
            if first[field] != second[field]:
                raise SystemExit(f"Archived inputs disagree for {researcher}: {field}")
        if digest(first["exact_initial_prompt"].encode()) != first["initial_prompt_sha256"]:
            raise SystemExit(f"Prompt hash mismatch for {researcher}.")
        rows[researcher] = first
        offset = index % len(MODELS)
        for model in MODELS[offset:] + MODELS[:offset]:
            plan.append([researcher, model, first["initial_prompt_sha256"]])
    manifest = {
        "settings": SETTINGS,
        "models": MODELS,
        "policy": "One scheduled generation per pair. Preserve all returned outputs, including verifier failures and empty answers. No automatic retries.",
        "hashes": {name: digest((ROOT / name).read_bytes()) for name in DEPENDENCIES},
        "runner_sha256": digest(Path(__file__).read_bytes()),
        "plan": plan,
    }
    return verify_attempt, rows, plan, encode(manifest)


def store(connection, researcher, model, state, record):
    with connection:
        connection.execute(
            "UPDATE calls SET state=?, record=? WHERE researcher=? AND model=?",
            (state, encode(record), researcher, model),
        )


def call(key, row, model):
    payload = dict(SETTINGS, model=model,
                   messages=[{"role": "user", "content": row["exact_initial_prompt"]}])
    request = Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=encode(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "GRASE-FIRM-Journal/1.0"},
    )
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Enable paid requests.")
    parser.add_argument("--max-calls", type=int, help="Max paid requests in this invocation.")
    args = parser.parse_args()
    if args.live and (args.max_calls is None or not 1 <= args.max_calls <= 708):
        parser.error("--live requires --max-calls between 1 and 708.")

    verify, rows, plan, body = prepare()
    output = ROOT / "journal_fresh"
    output.mkdir(exist_ok=True)
    manifest = output / "manifest.json"
    if not manifest.exists():
        with manifest.open("x", encoding="utf-8") as file:
            file.write(body)
    if manifest.read_text(encoding="utf-8") != body:
        raise SystemExit("Frozen manifest mismatch. Existing journal data was preserved.")
    print("Frozen protocol SHA-256:", digest(body.encode()), flush=True)
    print(f"Locked cases: {len(rows)}. Scheduled model responses: {len(plan)}.", flush=True)
    if not args.live:
        print("Offline preflight complete. No API calls made.")
        return

    key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter key: ")
    if not key.strip():
        raise SystemExit("No OpenRouter key supplied.")
    with sqlite3.connect(output / "first_pass.sqlite3") as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS calls (researcher TEXT, model TEXT, state TEXT, record TEXT, "
            "PRIMARY KEY(researcher, model))"
        )
        states = {(r, m): state for r, m, state in connection.execute(
            "SELECT researcher, model, state FROM calls"
        )}
        unresolved = [pair for pair, state in states.items() if state != "recorded"]
        if unresolved:
            raise SystemExit(f"Unresolved prior request(s): {unresolved}. Inspect the journal before retrying.")
        queued = [(r, m, h) for r, m, h in plan if (r, m) not in states][:args.max_calls]
        for researcher, model, prompt_hash in queued:
            record = {"prompt_sha256": prompt_hash, "started_utc": datetime.now(timezone.utc).isoformat()}
            # Commit before sending so a crash cannot silently resend a possibly billed request.
            with connection:
                connection.execute(
                    "INSERT INTO calls VALUES (?, ?, ?, ?)",
                    (researcher, model, "in_flight", encode(record)),
                )
            try:
                result = call(key.strip(), rows[researcher], model)
            except HTTPError as error:
                record["http_status"] = error.code
                store(connection, researcher, model, "http_error", record)
                raise SystemExit(f"HTTP {error.code} for {researcher} and {model}. Request recorded.") from None
            except (OSError, ValueError) as error:
                record["error_type"] = type(error).__name__
                store(connection, researcher, model, "uncertain", record)
                raise SystemExit(f"Uncertain request for {researcher} and {model}. Request recorded.") from None
            record["api_response"] = result
            provider = str(result.get("provider", "")).casefold()
            if provider != "deepinfra" or result.get("model") != model or result.get("error"):
                store(connection, researcher, model, "protocol_error", record)
                raise SystemExit(f"Routing, model identity, or API response discrepancy for {researcher} and {model}.")
            choices = result.get("choices") or []
            choice = choices[0] if choices else {}
            text = choice.get("message", {}).get("content")
            record["finish_reason"] = choice.get("finish_reason")
            record["verification"] = None
            # Persist the returned response before invoking the local verifier.
            store(connection, researcher, model, "received", record)
            if isinstance(text, str) and text.strip():
                row = rows[researcher]
                record["verification"] = verify(text, researcher, row["expected_profile"], row["evidence_packet"])
            store(connection, researcher, model, "recorded", record)
            verdict = record["verification"]
            label = "NO_ANSWER" if verdict is None else ("PASS" if verdict["overall_passed"] else "FAIL")
            print(researcher, model, label, flush=True)
        count = connection.execute("SELECT COUNT(*) FROM calls WHERE state='recorded'").fetchone()[0]
        print(f"Recorded {count}/{len(plan)} scheduled responses.")


if __name__ == "__main__":
    main()
