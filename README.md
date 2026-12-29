# GRASE reproducibility

The two SQLite ledgers contain the archived model responses. 
Python 3.12, NumPy and openpyxl are sufficient for these analyses. Run the commands from the repository root. The shell examples use Bash.

`python -m pip install -r requirements.txt`

```sh
python rq1/analyze_templates.py upload/inputs.jsonl upload/first_pass.sqlite3 work/rq1
python agreement/analyze_agreement.py upload/inputs.jsonl work/rq1/rq1_templates.jsonl work/rq1/rq1_packet_metrics.csv work/agreement.json
python rq2/validate_faults.py standalone/run_journal_standalone.py upload/inputs.jsonl work/rq2
mkdir -p work/repair
cp repair_runner/run_journal_repair.py rq3/repair_cases.jsonl rq3/repair_plan.jsonl rq3/repair_manifest.json standalone/run_journal_standalone.py upload/inputs.jsonl work/repair/
python repair_analysis/analyze_repair.py work/repair upload/repair.sqlite3 work/rq3
python final_review/audit_sensitivity.py .
python final_review/pilot_overlap.py
python replay/opposition_baseline.py . work/opposition
python replay/check_probability.py
python replay/table_b2.py
```

The archived generation prompt is in the `exact_initial_prompt` field of
`upload/inputs.jsonl`. The repair plan records the three actual prompts per case.
The Step 3 and Step 4 workbooks record development and locked-test classifier
results. The Step 5B workbook contains the numerical fidelity audit. The
logistic reconstruction uses the saved sum of the 64 SHAP values for each packet.

Table B.2 is reproduced from the 168 eligible packets in the archived RQ1 packet-level output. The script applies exact two-sided McNemar tests and Holm correction across all six comparisons. See `replay/table_b2.csv` for the full-precision results.

The scripts replay saved model outputs. The classifier workbooks supply archived results and the inputs for the fidelity check.

## Source and archived records

- [Original source workbook](https://github.com/ghulammustafacomsat/computerscience/blob/1834a69d8716ba733e11f4c563c3d5de81d23f17/Complete%20Dataset%20file.xlsx), pinned to the version used. The repository contains the study's coded evidence packets and analysis records.
- `classifier/` contains the fitted model files, configuration records, and development and locked-test results. The replay commands above use the saved evaluation data and do not retrain the classifier.
- `rq2/` contains the fault cases and checker verdicts. `final_review/pilot_profiles.txt` and `final_review/pilot_overlap.json` document the pilot exclusions.
- `replay/Figure_3_Model_Replay.json` records the probability reconstruction errors from the saved explanation model. The supplementary `check_probability.py` check estimates a common base value from the archived outputs and therefore has a slightly different maximum.

