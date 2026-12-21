import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(".env")
model = init_chat_model(
    model=os.environ["OPENAI_MODEL"],
    model_provider="openai",
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    timeout=60,
    max_retries=2,
)
print(model.invoke("给刚学完 Python 列表的学习者安排一道字典入门练习。").text)