# 练习 1（基础）：定义一个 MealPlan 模型：

# meal_name: str（餐食名称）

# calories: int = Field(ge=100, le=1200)（卡路里必须在 100~1200 之间）

# protein_grams: float = Field(gt=0)

# 用 @field_validator("meal_name") 写一条自定义校验规则：禁止包含“炸鸡”或“奶茶”，如果包含就抛出 ValueError("不健康的减脂餐")。
# 使用 PydanticOutputParser 解析模型针对“给我推荐一份减脂晚餐”的回复。
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

load_dotenv(Path(__file__).resolve().parent / ".env")
class MealPlan(BaseModel):
    """这是一个健身饮食计划的格式说明"""
    meal_name : str = Field(description="餐食名称")
    calories: int = Field(description="卡路里", ge=100, le=1200)
    protein_grams: float = Field(description="蛋白质摄入量，单位为g", gt=0)

    @field_validator("meal_name")
    @classmethod
    def meal_must_be_reasonable(cls, v):
        """自定义规则：餐食必须合理，不能摄入过多油炸食品"""
        if "炸鸡" in v or "奶茶" in v:
            raise ValueError("不健康的减脂餐")
        return v

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)

parser = PydanticOutputParser(pydantic_object=MealPlan)

messages = [
    SystemMessage(content=parser.get_format_instructions()),
    HumanMessage(content="给我推荐一份减脂晚餐")
]
response = llm.invoke(messages)  
result = parser.invoke(response) 

print(f"返回类型: {type(result)}")                  
print(f"餐食名称: {result.meal_name}")
print(f"卡路里: {result.calories}")
print(f"蛋白质含量: {result.protein_grams}")