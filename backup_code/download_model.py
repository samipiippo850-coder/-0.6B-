from modelscope import snapshot_download
import os
import traceback

print("当前工作目录：", os.getcwd())
print("开始下载模型...")

try:
    model_dir = snapshot_download(
        "Qwen/Qwen2.5-0.5B-Instruct",
        cache_dir="./models"
    )
    print("模型已下载到：", model_dir)
except Exception as e:
    print("下载失败：", e)
    traceback.print_exc()