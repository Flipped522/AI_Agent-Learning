from langchain_core.runnables import RunnableLambda
#包管理器，把普通函数变成Runnable
# ---------- 三个普通 Python 函数 ----------
def to_uppercase(text: str) -> str:
    """第一步：转大写"""
    return text.upper()

def add_emoji(text: str) -> str:
    """第二步：加装饰"""
    return f"🎉 {text} 🎉"

def add_prefix(text: str) -> str:
    """第三步：加前缀"""
    return f"【结果】{text}"

def add_char(text:str) -> str:
    "第四步，加感叹号"
    return f"{text} !"

# ---------- 包装成 Runnable，用 | 串起来 ----------
chain = (
    RunnableLambda(to_uppercase)      # ← 普通函数被包装成了 Runnable
    | RunnableLambda(add_emoji)
    | RunnableLambda(add_prefix)
    | RunnableLambda(add_char)
)

result = chain.batch(["hello langchain", "hello world"])
print(result)
# 输出：【结果】🎉 HELLO LANGCHAIN 🎉