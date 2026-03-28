import json
import sys
import re


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def clean_raw_input(text):
    if not isinstance(text, str):
        return text
    text = text.replace("\ufeff", "")
    text = text.replace("锘縞", "")
    return text.strip()


def to_number_if_possible(v):
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        s = v.strip()
        try:
            if "." in s:
                return float(s)
            return int(s)
        except Exception:
            return v
    return v


def infer_metric_type(row):
    metric_type = row.get("metric_type")
    if isinstance(metric_type, str) and metric_type.strip():
        return metric_type.strip()

    raw_input = clean_raw_input(row.get("raw_input", ""))
    m = re.search(r"value_type_desc=([^;]+)", raw_input)
    if m:
        return m.group(1).strip()

    return None


def infer_estimation_type(row):
    estimation_type = row.get("estimation_type")
    if isinstance(estimation_type, str) and estimation_type.strip():
        return estimation_type.strip()

    raw_input = clean_raw_input(row.get("raw_input", ""))
    m = re.search(r"estimation_type_desc=([^;]+)", raw_input)
    if m:
        return m.group(1).strip()

    return None


def infer_value(row):
    value = row.get("value")
    if value is not None:
        return to_number_if_possible(value)

    raw_input = clean_raw_input(row.get("raw_input", ""))
    m = re.search(r"value=([^;]+)", raw_input)
    if m:
        return to_number_if_possible(m.group(1).strip())

    return None


def infer_dataset_label(row):
    period_type = row.get("period_type")
    metric_type = infer_metric_type(row)

    if isinstance(period_type, str):
        period_type = period_type.strip()

    if period_type == "A" and metric_type == "Value":
        return "total_trade_value_annual"
    if period_type == "A" and metric_type == "Conversion Factor":
        return "conversion_factor_annual"
    if period_type == "Q" and metric_type == "Conversion Factor":
        return "conversion_factor_quarterly"

    return "unknown"


def main():
    if len(sys.argv) < 3:
        print(r"用法: python .\merge_results.py .\extraction_output.jsonl .\final_output.jsonl")
        sys.exit(1)

    ext_file = sys.argv[1]
    out_file = sys.argv[2]

    ext_rows = read_jsonl(ext_file)

    with open(out_file, "w", encoding="utf-8", newline="\n") as out:
        for ext_row in ext_rows:
            merged = {}

            for key in [
                "country",
                "year",
                "period_type",
                "period_number",
                "trade_flow",
                "trade_flow_desc",
                "metric_type",
                "value",
                "estimation_type",
            ]:
                if key in ext_row:
                    merged[key] = ext_row[key]

            if "metric_type" not in merged:
                inferred_metric_type = infer_metric_type(ext_row)
                if inferred_metric_type:
                    merged["metric_type"] = inferred_metric_type

            if "estimation_type" not in merged:
                inferred_estimation_type = infer_estimation_type(ext_row)
                if inferred_estimation_type:
                    merged["estimation_type"] = inferred_estimation_type

            if "value" not in merged:
                inferred_value = infer_value(ext_row)
                if inferred_value is not None:
                    merged["value"] = inferred_value

            merged["dataset_label"] = infer_dataset_label(ext_row)

            raw_input = ext_row.get("raw_input")
            if raw_input is not None:
                merged["raw_input"] = clean_raw_input(raw_input)

            out.write(json.dumps(merged, ensure_ascii=False) + "\n")

    print(f"合并完成，输出文件: {out_file}")


if __name__ == "__main__":
    main()
