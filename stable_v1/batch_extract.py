import json
import re
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"
EXT_ADAPTER_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_extract_lora"


def parse_json_text(text: str):
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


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


def clean_text_line(text: str) -> str:
    if not isinstance(text, str):
        return text
    text = text.replace("\ufeff", "")
    text = text.replace("锘縞", "")
    return text.strip()


def clean_extraction(obj):
    cleaned = {}

    for key in ["country", "year", "period_type", "period_number"]:
        if key in obj:
            cleaned[key] = to_number_if_possible(obj[key])

    trade_flow = obj.get("trade_flow")
    trade_flow_desc = obj.get("trade_flow_desc")

    if isinstance(trade_flow, dict):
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

    if "trade_flow" in cleaned and "trade_flow_desc" not in cleaned:
        mapping = {
            "M": "Imports",
            "X": "Exports",
            "CA": "Insurance-Freight Cost",
        }
        cleaned["trade_flow_desc"] = mapping.get(cleaned["trade_flow"], cleaned["trade_flow"])

    if "metric_type" in obj:
        cleaned["metric_type"] = obj["metric_type"]
    elif "value_type_desc" in obj:
        cleaned["metric_type"] = obj["value_type_desc"]

    value = obj.get("value")
    if isinstance(value, dict):
        v_type = value.get("type")
        v_code = value.get("code")
        v_est = value.get("estimation_type")

        if "metric_type" not in cleaned and v_type is not None:
            cleaned["metric_type"] = v_type
        if v_code is not None:
            cleaned["value"] = to_number_if_possible(v_code)
        if v_est is not None:
            cleaned["estimation_type"] = v_est
    else:
        if value is not None:
            cleaned["value"] = to_number_if_possible(value)

    if "estimation_type" in obj:
        cleaned["estimation_type"] = obj["estimation_type"]
    elif "estimation_type_desc" in obj:
        cleaned["estimation_type"] = obj["estimation_type_desc"]

    ordered = {}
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
        if key in cleaned:
            ordered[key] = cleaned[key]
    return ordered


def generate(tokenizer, model, system_prompt, user_prompt, max_new_tokens=220):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False
    )
    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):],
        skip_special_tokens=True
    )
    return response.strip()


def read_input_records(path: str):
    records = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = clean_text_line(raw_line)
            if line:
                records.append(line)
    return records


def main():
    if len(sys.argv) < 3:
        print(r"用法: python .\batch_extract.py .\batch_input.txt .\extraction_output.jsonl")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, EXT_ADAPTER_PATH)

    system_prompt = (
        "你是一个国际贸易结构化抽取助手。请严格输出JSON。"
        "所有字段必须平铺，不能出现嵌套对象。"
        "trade_flow 必须输出代码值，trade_flow_desc 必须输出描述值。"
        "只能使用以下键：country, year, period_type, period_number, trade_flow, trade_flow_desc, metric_type, value, estimation_type。"
    )

    records = read_input_records(input_file)

    with open(output_file, "w", encoding="utf-8", newline="\n") as out:
        for i, record in enumerate(records, 1):
            print(f"抽取处理中: {i}/{len(records)}")
            user_prompt = f"从这条国际贸易记录中抽取结构化字段。\n输入: {record}"
            result = {
                "raw_input": record
            }
            try:
                raw = generate(tokenizer, model, system_prompt, user_prompt)
                parsed = parse_json_text(raw)
                cleaned = clean_extraction(parsed)
                result.update(cleaned)
                result["_raw_extraction"] = raw
            except Exception as e:
                result["_extraction_error"] = str(e)

            out.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"抽取完成，输出文件: {output_file}")


if __name__ == "__main__":
    main()
