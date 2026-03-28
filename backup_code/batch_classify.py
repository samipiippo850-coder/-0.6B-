import json
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"
CLS_ADAPTER_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_cls_lora"

def parse_json_text(text: str):
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end+1]
    return json.loads(text)

def generate(tokenizer, model, system_prompt, user_prompt, max_new_tokens=80):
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

def main():
    if len(sys.argv) < 3:
        print(r"用法: python .\batch_classify.py .\batch_input.txt .\classification_output.jsonl")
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
    model = PeftModel.from_pretrained(base_model, CLS_ADAPTER_PATH)

    system_prompt = (
        "你是一个国际贸易记录分类助手。"
        "你只能从以下三个标签中选择一个："
        "total_trade_value_annual、conversion_factor_annual、conversion_factor_quarterly。"
        "请严格输出JSON，只输出 dataset_label，不要添加解释。"
    )

    with open(input_file, "r", encoding="utf-8") as f:
        records = [line.strip() for line in f if line.strip()]

    with open(output_file, "w", encoding="utf-8", newline="\n") as out:
        for i, record in enumerate(records, 1):
            print(f"分类处理中: {i}/{len(records)}")
            user_prompt = f"判断这条国际贸易记录属于哪种数据类型。\n输入: {record}"
            result = {
                "raw_input": record
            }
            try:
                raw = generate(tokenizer, model, system_prompt, user_prompt)
                parsed = parse_json_text(raw)
                result["dataset_label"] = parsed.get("dataset_label")
                result["_raw_classification"] = raw
            except Exception as e:
                result["_classification_error"] = str(e)

            out.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"分类完成，输出文件: {output_file}")

if __name__ == "__main__":
    main()
