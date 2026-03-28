from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"

print("正在加载 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True
)

print("正在加载 model...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True,
    device_map="auto"
)

print("开始对话测试...")

messages = [
    {"role": "system", "content": "你是一个国际贸易研究助手。"},
    {"role": "user", "content": "请用中文解释什么是FOB。"}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer([text], return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    do_sample=True,
    temperature=0.7
)

response = tokenizer.decode(
    outputs[0][len(inputs.input_ids[0]):],
    skip_special_tokens=True
)

print("模型回答：")
print(response)
