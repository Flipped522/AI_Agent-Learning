import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path.cwd() / ".env"
if not env_path.is_file():
    raise FileNotFoundError(f"当前目录没有 .env：{env_path}")
load_dotenv(env_path, override=False)

api_key = os.getenv("OPENAI_API_KEY")
model_name = os.getenv("OPENAI_MODEL")
print("密钥已配置：", bool(api_key))
print("模型标识：", model_name)
if not api_key or not model_name:
    raise ValueError("请先填写 API Key 和模型标识")