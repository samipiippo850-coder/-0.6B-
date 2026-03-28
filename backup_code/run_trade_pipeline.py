import json
import re
from typing import Any, Dict

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"
CLS_ADAPTER_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_cls_lora"
EXT_ADAPTER_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_extract_lora"


def parse_json_text(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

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


def clean_extraction(obj: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}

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
    elif "value_type" in obj:
        cleaned["metric_type"] = obj["value_type"]

    value = obj.get("value")
    if isinstance(value, dict):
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

    allowed_keys = [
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

    final = {}
    for k in allowed_keys:
        if k in cleaned:
            final[k] = cleaned[k]
    return final


def generate(tokenizer, model, system_prompt: str, user_prompt: str, max_new_tokens: int = 200) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):],
        skip_special_tokens=True,
    )
    return response.strip()


def main() -> None:
    print("正在加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
    )

    print("正在加载分类模型...")
    base_model_cls = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
        device_map="auto",
    )
    cls_model = PeftModel.from_pretrained(base_model_cls, CLS_ADAPTER_PATH)

    print("正在加载抽取模型...")
    base_model_ext = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
        device_map="auto",
    )
    ext_model = PeftModel.from_pretrained(base_model_ext, EXT_ADAPTER_PATH)

    record = input("请输入贸易记录：\n").strip()
    if not record:
        print("输入不能为空。")
        return

    cls_system = (
        "你是一个国际贸易记录分类助手。"
        "你只能从以下三个标签中选择一个："
        "total_trade_value_annual、conversion_factor_annual、conversion_factor_quarterly。"
        "请严格输出JSON，只输出 dataset_label，不要添加解释。"
    )
    cls_user = f"判断这条国际贸易记录属于哪种数据类型。\n输入: {record}"

    ext_system = (
        "你是一个国际贸易结构化抽取助手。请严格输出JSON。"
        "所有字段必须平铺，不能出现嵌套对象。"
        "trade_flow 必须输出代码值，trade_flow_desc 必须输出描述值。"
        "只能使用以下键：country, year, period_type, period_number, trade_flow, trade_flow_desc, metric_type, value, estimation_type。"
    )
    ext_user = f"从这条国际贸易记录中抽取结构化字段。\n输入: {record}"

    print("\n正在进行分类...")
    raw_cls = generate(tokenizer, cls_model, cls_system, cls_user, max_new_tokens=80)
    print("分类原始输出：")
    print(raw_cls)

    print("\n正在进行抽取...")
    raw_ext = generate(tokenizer, ext_model, ext_system, ext_user, max_new_tokens=220)
    print("抽取原始输出：")
    print(raw_ext)

    final_result: Dict[str, Any] = {}

    try:
        cls_obj = parse_json_text(raw_cls)
        if "dataset_label" in cls_obj:
            final_result["dataset_label"] = cls_obj["dataset_label"]
    except Exception as e:
        print(f"\n分类结果解析失败：{e}")

    try:
        ext_obj = parse_json_text(raw_ext)
        cleaned_ext = clean_extraction(ext_obj)
        final_result.update(cleaned_ext)
    except Exception as e:
        print(f"\n抽取结果解析失败：{e}")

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
        "dataset_label",
    ]:
        if key in final_result:
            ordered[key] = final_result[key]

    print("\n最终合并结果：")
    print(json.dumps(ordered, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
