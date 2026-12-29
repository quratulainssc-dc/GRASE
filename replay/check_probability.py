"""Check the logistic reconstruction against the archived probabilities."""
from pathlib import Path
import csv
from math import exp, log
from statistics import median
import openpyxl

rows = csv.DictReader(Path("replay/raw_shap_sums.csv").open())
sums = {row["researcher_id"]: float(row["shap_sum"]) for row in rows}
workbook = openpyxl.load_workbook("upload/FIRM_GRASE_step05B_explanation_fidelity.xlsx", read_only=True, data_only=True)
rows = list(workbook["All_Comparisons"].values)[1:]
pairs = [(sums[row[0]], row[3]) for row in rows]
assert len(pairs) == len(sums) == 236
offset = median(log(p / (1 - p)) - total for total, p in pairs)
predicted = [1 / (1 + exp(-(offset + total))) for total, _ in pairs]
error = max(abs(q - p) for q, (_, p) in zip(predicted, pairs))
agreement = sum((q >= .505) == (p >= .505) for q, (_, p) in zip(predicted, pairs))
assert error < 3e-7 and agreement == 236
print({"shared_offset": offset, "maximum_probability_error": error, "matching_threshold_decisions": agreement})
