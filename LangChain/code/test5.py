# 场景任务：用 FewShotPromptTemplate 让大模型根据报错日志只输出 "P0-紧急"、"P1-重要" 或 "P2-一般"：
# 准备 3 条 examples 示例（包含 log 和 level 两个字段）：
# "数据库连接池耗尽，所有写请求超时" → "P0-紧急"
# "导出报表接口响应耗时超过 5 秒" → "P1-重要"
# "用户头像加载失败，已降级显示默认图标" → "P2-一般"
# 用 PromptTemplate 定义单条示例模板 example_prompt（例如 "日志：{log}\n级别：{level}"）。
# 用 FewShotPromptTemplate 组装 prefix（引导语）、examples、example_prompt、suffix（实际问题 "日志：{input_log}\n级别："）和 input_variables=["input_log"]。
# 调用 .invoke({"input_log": "Redis 主从切换失败，缓存全量穿透"})，打印最终拼接出来的完整 Prompt。
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

examples = [
    {"log" : "数据库连接池耗尽，所有写请求超时", "level" : "P0-紧急"},
    {"log" : "导出报表接口响应耗时超过 5 秒", "level" : "P1-重要"},
    {"log" : "用户头像加载失败，已降级显示默认图标", "level" : "P2-一般"}
]

example_formatter = PromptTemplate(
    template="日志:{log}\n级别:{level}",
    input_variables=["log", "level"]
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_formatter,
    prefix="以下是一些常见的事故例子：",
    suffix="日志：{input_log}\n级别：",
    input_variables=["input_log"]
)

full_prompt = few_shot_prompt.invoke({"input_log" : "Redis 主从切换失败，缓存全量穿透"})
print(full_prompt.to_string())