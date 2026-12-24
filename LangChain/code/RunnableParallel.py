from langchain_core.runnables import RunnableLambda, RunnableParallel
#记住：有数据依赖就串行（`|`），没有数据依赖就并行
# ============================================================
# 四个分支，同一个输入，同时执行，结果合并
# ============================================================
parallel_chain = RunnableParallel({
    "char_count": RunnableLambda(lambda text: len(text)),           # 分支1: 算字符数
    "uppercase":  RunnableLambda(lambda text: text.upper()),       # 分支2: 转大写
    "reversed":   RunnableLambda(lambda text: text[::-1]),         # 分支3: 反转
    "word_count": RunnableLambda(lambda text: len(text.split())),  # 分支4: 统计词数
})

result = parallel_chain.invoke("Hello World LangChain")
print(result)
# 输出:
#  {'char_count': 21, 'uppercase': 'HELLO WORLD LANGCHAIN', 'reversed': 'niahCgnaL dlroW olleH', 'word_count': 3}