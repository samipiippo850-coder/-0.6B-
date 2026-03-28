import json
import re
import sys
from typing import Any, Dict


ALLOWED_KEYS = [
    "country",
    "year",
    "period_type",
    "period_number",
    "trade_flow",
    "trade_flow_desc",
    "metric_type",
    "value",
    "estimation_type",
]


def try_parse_json(text: str) -> Dict[str, Any]:
    text = text.strip()

    # 去掉 markdown 代码块
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # 只截取最外层 JSON
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return json.loads(text)


def to_number_if_possible(v: Any) -> Any:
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


def clean_record(obj: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}

    # 先复制简单字段
    for key in ["country", "year", "period_type", "period_number"]:
        if key in obj:
            cleaned[key] = to_number_if_possible(obj[key])

    # 处理 trade_flow
    trade_flow = obj.get("trade_flow")
    trade_flow_desc = obj.get("trade_flow_desc")

    if isinstance(trade_flow, dict):
        # 常见错误：{"code":"CA","description":"Insurance-Freight Cost"}
        code = trade_flow.get("code")
        desc = trade_flow.get("description") or trade_flow.get("desc")
        if code is not None:
            cleaned["trade_flow"] = str(code)
        if desc is not None:
            cleaned["trade_flow_desc"] = str(desc)
    else:
        if trade_flow is not None:
            cleaned["trade_flow"] = str(trade_flow)
        if trade_flow_desc is not None:
            cleaned["trade_flow_desc"] = str(trade_flow_desc)

    # 如果 trade_flow_desc 缺失，尝试根据 trade_flow 补
    if "trade_flow" in cleaned and "trade_flow_desc" not in cleaned:
        mapping = {
            "M": "Imports",
            "X": "Exports",
            "CA": "Insurance-Freight Cost",
        }
        cleaned["trade_flow_desc"] = mapping.get(cleaned["trade_flow"], cleaned["trade_flow"])

    # metric_type
    if "metric_type" in obj:
        cleaned["metric_type"] = obj["metric_type"]
    elif "value_type_desc" in obj:
        cleaned["metric_type"] = obj["value_type_desc"]
    elif "value_type" in obj:
        cleaned["metric_type"] = obj["value_type"]

    # 处理 value / estimation_type
    value = obj.get("value")

    if isinstance(value, dict):
        # 常见错误：
        # "value": {"type":"Value","code":"0.139596","estimation_type":"Actual"}
        v_type = value.get("type")
        v_code = value.get("code")
        v_est = value.get("estimation_type")

        if "metric_type" not in cleaned and v_type is not None:
            cleaned["metric_type"] = v_type

        if v_code is not None:
            cleaned["value"] = to_number_if_possible(v_code)

        if "estimation_type" not in cleaned and v_est is not None:
            cleaned["estimation_type"] = v_est
    else:
        if value is not None:
            cleaned["value"] = to_number_if_possible(value)

    if "estimation_type" in obj:
        cleaned["estimation_type"] = obj["estimation_type"]
    elif "estimation_type_desc" in obj:
        cleaned["estimation_type"] = obj["estimation_type_desc"]

    # 最终只保留允许的键
    final = {}
    for k in ALLOWED_KEYS:
        if k in cleaned:
            final[k] = cleaned[k]

    return final


def main() -> None:
    if len(sys.argv) > 1:
        raw = sys.argv[1]
    else:
        raw = sys.stdin.read()

    if not raw.strip():
        print("请传入模型输出文本。")
        sys.exit(1)

    try:
        parsed = try_parse_json(raw)
    except Exception as e:
        print(f"无法解析 JSON: {e}")
        sys.exit(1)

    cleaned = clean_record(parsed)
    print(json.dumps(cleaned, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
