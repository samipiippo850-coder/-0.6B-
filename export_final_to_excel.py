import json
from openpyxl import Workbook

INPUT_FILE = r".\final_output.jsonl"
OUTPUT_XLSX = r".\stable_v1\final_output.xlsx"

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

wb = Workbook()
ws = wb.active
ws.title = "final_output"

ws.append(FIELDS)

for row in rows:
    ws.append([row.get(k, "") for k in FIELDS])

wb.save(OUTPUT_XLSX)
print(f"Excel 导出完成: {OUTPUT_XLSX}")
