from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_path = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"
adapter_path = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\saves\qwen_trade_extract_lora"

tokenizer = AutoTokenizer.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    trust_remote_code=True,
    local_files_only=True,
    device_map="auto"
)

model = PeftModel.from_pretrained(base_model, adapter_path)

test_cases = [
    """从这条国际贸易记录中抽取结构化字段。
输入: country=China; year=2024; period_type=Q; period_number=3; trade_flow=M; trade_flow_desc=Imports; value_type_desc=Conversion Factor; value=0.139596; estimation_type_desc=Actual""",
    """从这条国际贸易记录中抽取结构化字段。
输入: country=Lithuania; year=2016; period_type=A; period_number=0; trade_flow=X; trade_flow_desc=Exports; value_type_desc=Value; value=25009.444740; estimation_type_desc=Actual""",
    """从这条国际贸易记录中抽取结构化字段。
输入: country=France; year=2022; period_type=A; period_number=0; trade_flow=CA; trade_flow_desc=Insurance-Freight Cost; value_type_desc=Value; value=18320.77; estimation_type_desc=Estimate"""
]

for i, user_prompt in enumerate(test_cases, 1):
    print(f"\n===== 测试样本 {i} =====")
    messages = [
        {
            "role": "system",
            "content": "你是一个国际贸易结构化抽取助手。请严格输出JSON。所有字段必须平铺，不能出现嵌套对象。trade_flow 必须输出代码值，trade_flow_desc 必须输出描述值。只能使用以下键：country, year, period_type, period_number, trade_flow, trade_flow_desc, metric_type, value, estimation_type。"
        },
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
        max_new_tokens=200,
        do_sample=False
    )

    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):],
        skip_special_tokens=True
    )

    print("模型回答：")
    print(response)
