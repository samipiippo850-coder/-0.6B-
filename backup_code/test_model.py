from transformers import AutoTokenizer, AutoModelForCausalLM
import os

model_path = r"C:\Users\13155\Desktop\LlamaFactory-main\LlamaFactory-main\models\Qwen\Qwen2___5-0___5B-Instruct"

print("路径存在吗：", os.path.exists(model_path), flush=True)
print("这是目录吗：", os.path.isdir(model_path), flush=True)
print("目录内容：", os.listdir(model_path), flush=True)

print("正在加载 tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True
)

print("正在加载 model...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    local_files_only=True,
    device_map="auto"
)

print("模型加载成功。", flush=True)
