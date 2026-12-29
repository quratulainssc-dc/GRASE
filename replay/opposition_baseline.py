"""Render and verify the largest-magnitude selection subject to opposition inclusion."""
import json
import runpy
from pathlib import Path
from statistics import mean

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = args.root
template = runpy.run_path(str(root / "rq1/analyze_templates.py"))["template"]
check = runpy.run_path(str(root / "standalone/run_journal_standalone.py"))["verify_attempt"]
packets = {}
for line in (root / "upload/inputs.jsonl").read_text().splitlines():
    row = json.loads(line)
    packet = row["evidence_packet"]
    key = row["researcher_id"]
    if key in packets and packets[key] != packet:
        raise ValueError(f"Conflicting packet {key}")
    packets[key] = packet
assert len(packets) == 236
rows = []
for key, packet in sorted(packets.items()):
    evidence = packet["evidence"]
    weights = [abs(float(item["shap_value"])) for item in evidence]
    order = sorted(range(len(evidence)), key=lambda i: (-weights[i], i))
    opposing = [i for i in order if evidence[i]["relationship"].lower().startswith("opposes")]
    selected = order[:3]
    if opposing and not set(selected).intersection(opposing):
        selected[-1] = opposing[0]
    response = template(packet, selected)
    result = check(json.dumps(response, ensure_ascii=False), key, packet["predicted_profile"], packet)
    rows.append({
        "researcher": key, "eligible": bool(opposing),
        "opposing_selected": bool(set(selected).intersection(opposing)),
        "coverage": sum(weights[i] for i in selected) / sum(weights),
        "checker_pass": result["overall_passed"], "response": response,
    })
args.output.mkdir(parents=True, exist_ok=True)
(args.output / "opposition_baseline.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
summary = {
    "packets": len(rows), "eligible": sum(row["eligible"] for row in rows),
    "opposing_selected": sum(row["opposing_selected"] for row in rows),
    "checker_pass": sum(row["checker_pass"] for row in rows),
    "coverage": mean(row["coverage"] for row in rows),
}
(args.output / "opposition_baseline_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
