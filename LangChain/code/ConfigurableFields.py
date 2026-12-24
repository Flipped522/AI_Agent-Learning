import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import ConfigurableField
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")
#configurable_fields 运行时动态指定参数，同一个链，多种行为。

# temperature 声明为"可配置字段"
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    ).configurable_fields(
    temperature=ConfigurableField(
        id="temperature",
        name="LLM Temperature",
        description="控制输出创造力 (0=精确保守, 1=天马行空)",
    )
)
prompt = ChatPromptTemplate.from_template("写一首关于{topic}的短诗。")
chain = prompt | llm | StrOutputParser()

# 同一个链，不同的 temperature，输出风格完全不同
print("=== temperature=0.1（保守精确）===")
print(chain.invoke(
    {"topic": "春天"},
    config={"configurable": {"temperature": 0.1}}   # ← 运行时指定
))

print("\n=== temperature=0.9（创意奔放）===")
print(chain.invoke(
    {"topic": "春天"},
    config={"configurable": {"temperature": 0.9}}   # ← 运行时指定
))