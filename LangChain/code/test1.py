# 练习 1：PromptTemplate（字符串模板）—— Linux 命令解释器
# 场景任务：
# 用 PromptTemplate.from_template() 创建一个单轮模板，包含 {command} 和 {level}（如 "初学者" 或 "运维工程师"）两个变量，要求模型解释该 Linux 命令的作用及常用参数。
# 调用 .invoke() 传入 command="docker volume inspect html" 和 level="初学者"，打印生成的 PromptValue 和 .to_string() 纯文本。
# 进阶要求（选做）：改用构造函数 PromptTemplate(template=..., input_variables=...) 写出同样效果。
# 考察点：PromptTemplate 生成纯文本字符串的场景及两种创建方式。
from langchain_core.prompts import PromptTemplate

prompt1 = PromptTemplate.from_template(
    "你是一个{level},请解释Linux中{command}命令的作用及常用参数。"
)

result1 = prompt1.invoke({"level" : "初学者" , "command" : "ls"})
print(result1)

prompt2 = PromptTemplate(
    template="你是一个{level},请解释Linux中{command}命令的作用及常见参数",
    input_variables=["level", "command"]
)

result2 = prompt2.invoke({"level" : "运维工程师", "command" : "pwd"})
print(result2)
