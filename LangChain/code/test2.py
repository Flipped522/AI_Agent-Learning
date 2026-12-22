# partial() 与 partial_variables —— 技术文档/周报助手
# 场景任务：假设你在写一个日常工作汇报润色模板：
# "你是{team}的文档助手，请将以下笔记润色为{format}格式，语气保持{tone}，内容：\n{raw_notes}"
# 定义时绑定：用 partial_variables 把团队约定的常量 format="Markdown" 直接锁死在模板定义处。
# 运行时派生：假设 team 是程序运行时从配置/环境变量里读出来的（可用 os.getenv("TEAM_NAME", "研发一组") 模拟），用 .partial() 派生出两个版本：
# daily_report_prompt（tone="简洁客观"）
# paper_note_prompt（tone="学术严谨"）
# 分别调用两个新模板，只需传入 raw_notes="今天修复了接口超时问题，并补充了单元测试。"，对比输出结果。
# 考察点：区分 partial_variables（定义时绑常量）与 .partial()（运行时绑环境值、派生多版本模板）。
from langchain_core.prompts import PromptTemplate

prompt1 = PromptTemplate(
    template="你是{team}的文档助手，请将以下笔记润色为{format}格式，语气保持{tone}，内容：\n{raw_notes}"
)

explainer = prompt1.partial(team="研发一组", format="Markdown")
daily_report_prompt1 = explainer.partial(tone="简洁客观")
paper_note_prompt1 = explainer.partial(tone="学术严谨")
print(daily_report_prompt1.invoke({"raw_notes" : "今天修复了接口超时问题，并补充了单元测试。"}))
print(paper_note_prompt1.invoke({"raw_notes" : "今天修复了接口超时问题，并补充了单元测试。"}))

prompt2 = PromptTemplate(
    template="你是{team}的文档助手，请将以下笔记润色为{format}格式，语气保持{tone}，内容：\n{raw_notes}",
    input_variables=["raw_notes"],
    partial_variables={"team" : "研发二组", "format" : "Markdown"}
)
daily_report_prompt2 = prompt2.partial(tone="简洁客观")
paper_note_prompt2 = prompt2.partial(tone="学术严谨")
print(daily_report_prompt2.invoke({"raw_notes" : "今天修复了接口超时问题，并补充了单元测试。"}))
print(paper_note_prompt2.invoke({"raw_notes" : "今天修复了接口超时问题，并补充了单元测试。"}))


