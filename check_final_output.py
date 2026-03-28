import json

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                rows.append((i, json.loads(line)))
    return rows

def main():
    path = r".\final_output.jsonl"
    rows = read_jsonl(path)

    bad = []

    allowed_dataset = {
        "total_trade_value_annual",
        "conversion_factor_annual",
        "conversion_factor_quarterly",
    }
    allowed_trade_flow = {"M", "X", "CA"}
    allowed_trade_flow_desc = {"Imports", "Exports", "Insurance-Freight Cost"}
    allowed_metric = {"Value", "Conversion Factor"}
    allowed_period = {"A", "Q"}
    allowed_est = {"Actual", "Estimate", "Calculate"}

    for line_no, row in rows:
        issues = []

        for key in ["country", "year", "period_type", "period_number", "trade_flow", "trade_flow_desc", "metric_type", "value", "estimation_type", "dataset_label"]:
            if key not in row:
                issues.append(f"缺少字段: {key}")

        if "trade_flow" in row and row["trade_flow"] not in allowed_trade_flow:
            issues.append(f"trade_flow异常: {row['trade_flow']}")

        if "trade_flow_desc" in row and row["trade_flow_desc"] not in allowed_trade_flow_desc:
            issues.append(f"trade_flow_desc异常: {row['trade_flow_desc']}")

        if "metric_type" in row and row["metric_type"] not in allowed_metric:
            issues.append(f"metric_type异常: {row['metric_type']}")

        if "period_type" in row and row["period_type"] not in allowed_period:
            issues.append(f"period_type异常: {row['period_type']}")

        if "estimation_type" in row and row["estimation_type"] not in allowed_est:
            issues.append(f"estimation_type异常: {row['estimation_type']}")

        if "dataset_label" in row and row["dataset_label"] not in allowed_dataset:
            issues.append(f"dataset_label异常: {row['dataset_label']}")

        if "year" in row and not isinstance(row["year"], int):
            issues.append(f"year不是整数: {row['year']}")

        if "period_number" in row and not isinstance(row["period_number"], int):
            issues.append(f"period_number不是整数: {row['period_number']}")

        if "value" in row and not isinstance(row["value"], (int, float)):
            issues.append(f"value不是数值: {row['value']}")

        if issues:
            bad.append({
                "line": line_no,
                "issues": issues,
                "row": row
            })

    if not bad:
        print("未发现异常模式。")
        return

    print(f"发现 {len(bad)} 条异常记录：")
    for item in bad:
        print("=" * 80)
        print(f"行号: {item['line']}")
        for issue in item["issues"]:
            print(f"- {issue}")
        print("记录:")
        print(json.dumps(item["row"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
