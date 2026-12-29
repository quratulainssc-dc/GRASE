"""Recompute v10 Table B.2 from paired researcher-level outcomes."""
import csv
import math
from fractions import Fraction
from pathlib import Path

models = {"openai/gpt-oss-120b": "GPT-OSS",
          "meta-llama/llama-3.3-70b-instruct": "Llama",
          "qwen/qwen3.6-35b-a3b": "Qwen"}
packets = {}
with (Path(__file__).resolve().parents[1] / "rq1/rq1_packet_metrics.csv").open(newline="") as stream:
    for row in csv.DictReader(stream):
        if row["opposing_available"] == "True":
            packet = packets.setdefault(row["researcher"], {})
            template = row["top_three_opposing"] == "True"
            assert packet.setdefault("Top-three", template) == template
            model = models[row["model"]]
            assert model not in packet
            packet[model] = row["selected_opposing"] == "True"

assert len(packets) == 168
assert all(len(packet) == 4 for packet in packets.values())
pairs = [(model, "Top-three") for model in models.values()]
pairs += [("Qwen", "GPT-OSS"), ("Qwen", "Llama"), ("GPT-OSS", "Llama")]
discordance = []
raw = []
for first, second in pairs:
    only_first = sum(p[first] and not p[second] for p in packets.values())
    only_second = sum(p[second] and not p[first] for p in packets.values())
    discordance.append((only_first, only_second))
    total = only_first + only_second
    lower_tail = sum(math.comb(total, k) for k in range(min(only_first, only_second) + 1))
    raw.append(min(Fraction(1), Fraction(2 * lower_tail, 2**total)))

adjusted = [Fraction(0)] * len(raw)
running = Fraction(0)
for rank, index in enumerate(sorted(range(len(raw)), key=raw.__getitem__)):
    running = max(running, min(Fraction(1), (len(raw) - rank) * raw[index]))
    adjusted[index] = running

print("comparison,only_first,only_second,holm_adjusted_p")
for (first, second), (a, b), p in zip(pairs, discordance, adjusted):
    print(f"{first} vs {second},{a},{b},{float(p):.15g}")
