from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_path = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"
adapter_path = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_cls_lora"

print("正在加载 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True
)

print("正在加载 base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True,
    device_map="auto"
)

print("正在加载轻量版分类 LoRA adapter...")
model = PeftModel.from_pretrained(base_model, adapter_path)

test_cases = [
    """判断这条国际贸易记录属于哪种数据类型。
输入: country=China; year=2024; period_type=A; period_number=0; trade_flow=M; trade_flow_desc=Imports; value_type_desc=Value; value=2594873.12; estimation_type_desc=Actual""",
    """判断这条国际贸易记录属于哪种数据类型。
输入: country=India; year=2021; period_type=A; period_number=0; trade_flow=M; trade_flow_desc=Imports; value_type_desc=Conversion Factor; value=0.2234; estimation_type_desc=Actual""",
    """判断这条国际贸易记录属于哪种数据类型。
输入: country=Brazil; year=2023; period_type=Q; period_number=2; trade_flow=X; trade_flow_desc=Exports; value_type_desc=Conversion Factor; value=0.8451; estimation_type_desc=Actual""",
    """判断这条国际贸易记录属于哪种数据类型。
输入: country=France; year=2022; period_type=A; period_number=0; trade_flow=CA; trade_flow_desc=Insurance-Freight Cost; value_type_desc=Value; value=18320.77; estimation_type_desc=Estimate"""
]

for i, user_prompt in enumerate(test_cases, 1):
    print(f"\n===== 测试样本 {i} =====")
    messages = [
        {"role": "system", "content": "你是一个国际贸易记录分类助手，你只能从以下三个标签中选择一个：total_trade_value_annual、conversion_factor_annual、conversion_factor_quarterly。请严格输出JSON，只输出 dataset_label，不要添加解释。"},
        {"role": "user", "content": user_prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer([text], return_tensors="pt").to(base_model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False
    )

    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):],
        skip_special_tokens=True
    )

    print("模型回答：")
    print(response)
