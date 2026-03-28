import json
import csv

INPUT_FILE = r".\final_output.jsonl"
OUTPUT_CSV = r".\stable_v1\final_output.csv"

FIELDS = [
    "country",
    "year",
    "period_type",
    "period_number",
    "trade_flow",
    "trade_flow_desc",
    "metric_type",
    "value",
    "estimation_type",
    "dataset_label",
    "raw_input",
]

rows = []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in FIELDS})

print(f"CSV 导出完成: {OUTPUT_CSV}")
