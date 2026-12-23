import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

# ---------- Step 1: 定义带校验规则的输出结构 ----------
class MovieReview(BaseModel):
    """电影评论——这个 docstring 也会被放进格式说明里"""
    title: str = Field(description="电影标题")
    rating: int = Field(description="评分，1~10之间的整数", ge=1, le=10)
    summary: str = Field(description="一句话剧情概括")
    recommended: bool = Field(description="是否推荐观看")

    @field_validator("rating")
    @classmethod
    def rating_must_be_reasonable(cls, v):
        """自定义规则：评分必须在 1~10 范围内"""
        if not 1 <= v <= 10:
            raise ValueError("评分必须在 1~10 之间")
        return v

# ---------- Step 2: 创建解析器并构建 Prompt ----------
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)

parser = PydanticOutputParser(pydantic_object=MovieReview)

# 注意：parser.get_format_instructions() 会自动生成格式说明
# 把它放进 System Prompt 里，告诉模型"请按这个格式输出"
messages = [
    SystemMessage(content=parser.get_format_instructions()),
    HumanMessage(content="请评价电影《肖申克的救赎》")
]

# ---------- Step 3: 调用 LLM 并解析 ----------
response = llm.invoke(messages)      # 先获取模型回复
result = parser.invoke(response)     # 再解析 + Pydantic 校验

print(f"返回类型: {type(result)}")                  # <class 'MovieReview'>
print(f"片名: {result.title}")
print(f"评分: {result.rating}/10")
print(f"简介: {result.summary}")
print(f"推荐: {'是' if result.recommended else '否'}")
# 如果评分不在 1~10 范围，Pydantic 会直接抛异常，保证数据质量