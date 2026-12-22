import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# ---------- Step 1: 用 Pydantic 定义你想要的输出结构 ----------
# 这里的 Field 里的 description 是给 LLM 看的"字段含义说明"
class MovieReview(BaseModel):
    title: str = Field(description="电影标题")
    director: str = Field(description="导演姓名")
    year: int = Field(description="上映年份")
    rating: float = Field(description="评分，0.0~10.0之间的浮点数")
    genres: list[str] = Field(description="类型标签列表，如 ['科幻', '冒险']")
    one_sentence_summary: str = Field(description="一句话剧情概括，不超过50字")

# ---------- Step 2: 创建 LLM 并绑定结构化输出 ----------
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)

# 关键一步：with_structured_output 返回一个新的"能结构化输出的 LLM"
# DeepSeek 等兼容接口需要用函数调用模式；OpenAI 官方接口也支持这种写法
structured_llm = llm.with_structured_output(schema=MovieReview, method="function_calling")

# ---------- Step 3: 调用——直接拿到 Pydantic 对象！----------
# 传自然语言就行，不需要写任何"请输出JSON"的 Prompt！
result = structured_llm.invoke("请评价电影《星际穿越》(Interstellar)")

# 返回的是 MovieReview 对象，直接 .字段名 访问
print(f"返回类型: {type(result)}")               # <class 'MovieReview'>
print(f"片名: {result.title}")                   # 星际穿越
print(f"导演: {result.director}")                # 克里斯托弗·诺兰
print(f"年份: {result.year}")                    # 2014
print(f"评分: {result.rating}/10")               # 9.0
print(f"标签: {', '.join(result.genres)}")       # 科幻, 冒险, 剧情
print(f"简介: {result.one_sentence_summary}")