import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"
CLS_ADAPTER_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_cls_lora"
EXT_ADAPTER_PATH = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_extract_lora"
EVAL_FILE = r".\eval_trade_cases.jsonl"

def load_base():
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
        device_map="auto"
    )
    return tokenizer, model

def generate(tokenizer, model, system_prompt, user_prompt, max_new_tokens=220):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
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

print("加载基础模型...")
tokenizer, base_model = load_base()

print("加载分类 adapter...")
cls_model = PeftModel.from_pretrained(base_model, CLS_ADAPTER_PATH)

print("重新加载基础模型用于抽取 adapter...")
tokenizer2, base_model2 = load_base()
print("加载抽取 adapter...")
ext_model = PeftModel.from_pretrained(base_model2, EXT_ADAPTER_PATH)

with open(EVAL_FILE, "r", encoding="utf-8") as f:
    cases = [json.loads(line) for line in f if line.strip()]

for i, case in enumerate(cases, 1):
    task = case["task"]
    inp = case["input"]
    expected = case["expected"]

    print("\n" + "=" * 80)
    print(f"样本 {i} | 任务: {task}")
    print("输入:")
    print(inp)
    print("期望:")
    print(expected)

    if task == "classification":
        user_prompt = f"读取这条国际贸易记录并输出固定标签分类结果。\n输入: {inp}"
        system_prompt = "你是一个国际贸易数据分类助手。请严格输出JSON，不要添加解释。"
        base_out = generate(tokenizer, base_model, system_prompt, user_prompt, 180)
        lora_out = generate(tokenizer, cls_model, system_prompt, user_prompt, 180)
        print("\n[原始模型输出]")
        print(base_out)
        print("\n[分类 LoRA 输出]")
        print(lora_out)

    elif task == "extraction":
        user_prompt = f"从这条国际贸易记录中抽取结构化字段。\n输入: {inp}"
        system_prompt = "你是一个国际贸易结构化抽取助手。请严格输出JSON，不要添加解释。"
        base_out = generate(tokenizer2, base_model2, system_prompt, user_prompt, 220)
        lora_out = generate(tokenizer2, ext_model, system_prompt, user_prompt, 220)
        print("\n[原始模型输出]")
        print(base_out)
        print("\n[抽取 LoRA 输出]")
        print(lora_out)
