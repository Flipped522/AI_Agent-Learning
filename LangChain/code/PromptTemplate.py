from langchain_core.prompts import PromptTemplate

# ============================================================
# 方式一：from_template() 类方法 —— 最推荐，自动识别变量
# ============================================================
# 你只需写模板字符串，LangChain 会自动识别花括号 {} 里的变量名
prompt = PromptTemplate.from_template(
    "请用{style}风格，写一篇关于{topic}的短文，字数不超过{words}字。"
)

# .invoke() 方法接收一个字典：key 是变量名，value 是你要填的值
result = prompt.invoke({"style": "幽默", "topic": "程序员的一天", "words": "100"})
print(result)
# 输出结果：text='请用幽默风格，写一篇关于程序员的一天的短文，字数不超过100字。'
# 注意：result 的类型是 PromptValue，不是一个普通 str
# 它内部包含了一个 .text 属性可以取到字符串

# ============================================================
# 方式二：构造函数 + 显式声明 input_variables
# ============================================================
# 如果你想让代码更"自描述"（其他开发者一眼就知道有哪些变量），用这种方式
prompt2 = PromptTemplate(
    template="将以下文本翻译成{target_lang}：\n{text}",
    input_variables=["target_lang", "text"]  # 显式告诉别人模板有哪些变量
)
result2 = prompt2.invoke({"target_lang": "英文", "text": "今天天气真好"})
print(result2)
# 输出结果：text='将以下文本翻译成英文：\n今天天气真好'